"""Recover long-tail instances from class-agnostic masks, without using any GT.

The measured failure chain on this pipeline is: a small object is usually absorbed
by a much larger instance (29% of the low-support ground-truth objects are >=80%
inside a host whose median size is 15,690 Gaussians against their own 813), the
contrastive features cannot separate an object from its absorbing host, and the old
detector only ever proposes 32 classes so an object outside them never gets its own
hypothesis.

This tool builds the recovery path that the evidence supports:

1. **candidates** -- SAM's automatic mask generator proposes every object-like region
   per frame; each mask is lifted to Gaussians with the pipeline's own contributor
   renderer (``render_mask_members.py``);
2. **seed filter** -- keep lifted sets that look like one compact object: bounded
   support and extent, high 3-D connectivity, and not a re-discovery of an existing
   instance. No GT is consulted anywhere;
3. **growth** -- expand the seed over the Gaussian graph by feature continuity,
   bounded by a radius. ``m0`` keeps the seed, ``m1`` grows with a fixed radius,
   ``m2`` grows with half the predicted class's typical diagonal;
4. **add-only merge** -- new instances may only claim Gaussians the baseline left as
   background, and are dropped when they mostly overlap an existing instance, so the
   baseline partition is never rewritten.

    python tools/auto_tail_recovery.py --scene scene0389_00 --mode m1 \
        --candidates outputs/amg3d_nomerge/scene0389_00.json \
        --baseline outputs/full/a0/scene0389_00/output.json --output outputs/recovery/m1/scene0389_00
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from category_priors.class_posterior import ALIAS, load_fusion_priors  # noqa: E402


def components_ratio(points: np.ndarray, voxel: float = 0.02) -> float:
    """Share of the points in the largest 6-connected voxel component."""
    if len(points) == 0:
        return 0.0
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    cells = np.floor(points / voxel).astype(np.int64)
    unique, inverse = np.unique(cells, axis=0, return_inverse=True)
    inverse = np.asarray(inverse).reshape(-1)
    lut = {tuple(cell): position for position, cell in enumerate(unique)}
    rows, cols = [], []
    for position, cell in enumerate(unique):
        for axis in range(3):
            neighbour = list(cell)
            neighbour[axis] += 1
            other = lut.get(tuple(neighbour))
            if other is not None:
                rows.append(position)
                cols.append(other)
    graph = coo_matrix((np.ones(len(rows)), (rows, cols)),
                       shape=(len(unique), len(unique)))
    _, label = connected_components(graph, directed=False)
    counts = np.bincount(label)
    return float(counts.max() / max(len(unique), 1))


def grow(xyz: np.ndarray, features: np.ndarray, seed: np.ndarray, radius: float,
         threshold: float, tree, step: float = 0.05) -> np.ndarray:
    """Breadth-first expansion by feature continuity, capped by a radius."""
    centre = xyz[seed].mean(axis=0)
    prototype = features[seed].mean(axis=0)
    prototype = prototype / max(np.linalg.norm(prototype), 1e-8)
    selected = set(int(value) for value in seed)
    frontier = list(seed)
    while frontier:
        batch = np.asarray(frontier[:1500])
        frontier = frontier[1500:]
        if not len(batch):
            break
        neighbours = tree.query_ball_point(xyz[batch], r=step)
        candidates = np.unique(np.concatenate([np.asarray(v) for v in neighbours]))
        candidates = candidates[~np.isin(candidates, list(selected))]
        if not len(candidates):
            continue
        candidates = candidates[np.linalg.norm(xyz[candidates] - centre, axis=1) <= radius]
        if not len(candidates):
            continue
        accepted = candidates[(features[candidates] @ prototype) >= threshold]
        if len(accepted):
            selected.update(int(value) for value in accepted)
            frontier.extend(accepted.tolist())
    return np.asarray(sorted(selected))


def class_radius(semantic: np.ndarray, members: np.ndarray, label_features: np.ndarray,
                 priors) -> float:
    """Half the typical diagonal of the seed's most likely class."""
    if priors is None or label_features is None:
        return 0.3
    prototype = semantic[members].mean(axis=0)
    prototype = prototype / max(np.linalg.norm(prototype), 1e-8)
    candidates = priors.candidates
    index = {name: position for position, name in enumerate(candidates)}
    best, best_score = None, -np.inf
    table = label_features / np.maximum(np.linalg.norm(label_features, axis=1, keepdims=True), 1e-8)
    similarity = table @ prototype
    for position, name in enumerate(candidates):
        if name not in index:
            continue
        score = float(similarity[priors.semantic_columns[position]])
        if score > best_score:
            best, best_score = position, score
    if best is None:
        return 0.3
    diagonal = float(np.linalg.norm(np.exp(priors.mean[priors.prior_columns[best]])))
    return max(0.08, min(1.0, 0.5 * diagonal))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--mode", choices=("m0", "m1", "m2"), required=True)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--saga-root", type=Path,
                        default=Path("/mnt/data/3dgs-research/project/cloud-root/autodl-tmp/saga/data/scannet-saga"))
    parser.add_argument("--priors", type=Path,
                        default=Path("configs/baseline/metric-priors-train-v2.json"))
    parser.add_argument("--label-features", type=Path,
                        default=Path("/mnt/data/3dgs-research/project/work/scale/label_features.npy"))
    parser.add_argument("--min-support", type=int, default=40)
    parser.add_argument("--max-support", type=int, default=4000)
    parser.add_argument("--max-extent", type=float, default=1.2)
    parser.add_argument("--min-connectivity", type=float, default=0.8)
    parser.add_argument("--overlap-drop", type=float, default=0.5)
    parser.add_argument("--fixed-radius", type=float, default=0.2)
    parser.add_argument("--feature-threshold", type=float, default=0.85)
    parser.add_argument("--min-new-points", type=int, default=30)
    parser.add_argument("--class-source", choices=("semantic", "fused", "geometry"),
                        default="semantic",
                        help="geometry uses the size/shape prior plus class frequency only; "
                             "the recovered blobs are compact, where that beats the smoothed "
                             "semantic channel")
    parser.add_argument("--allow-split", action="store_true",
                        help="let a seed take points away from an existing instance")
    parser.add_argument("--host-factor", type=float, default=4.0,
                        help="the host must be at least this many times larger than the seed")
    parser.add_argument("--host-connectivity", type=float, default=0.9,
                        help="the host must keep this share of its largest component after a split")
    parser.add_argument("--max-splits", type=int, default=20)
    parser.add_argument("--selector-scores", type=Path, default=None,
                        help="per-candidate scores from tools/seed_selector.py; seeds are ranked by them")
    parser.add_argument("--top-seeds", type=int, default=0,
                        help="keep only the N best-ranked seeds (0 = no limit)")
    args = parser.parse_args()

    from scipy.spatial import cKDTree

    from category_priors.evaluator import load_ply_xyz
    from tools.scale_adaptive_cluster import (FEATURE_PREFIX, SEMANTIC_PREFIX,
                                              assign_classes, read_ply_features)

    root = args.saga_root / args.scene
    xyz = load_ply_xyz(root / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply")
    features = read_ply_features(root / "saga/contrastive_feature_point_cloud.ply", FEATURE_PREFIX)
    features = features / np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-8)
    semantic = read_ply_features(root / "saga/contrastive_feature_point_cloud.ply", SEMANTIC_PREFIX)
    semantic = semantic / np.maximum(np.linalg.norm(semantic, axis=1, keepdims=True), 1e-8)
    label_features = np.load(args.label_features) if args.label_features.is_file() else None
    priors = load_fusion_priors(args.priors) if (args.mode == "m2" or args.class_source != "semantic") else None

    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    labels = np.asarray(baseline["point_labels"], dtype=np.int64)
    instances = {int(key): value for key, value in baseline["instances"].items()}
    existing = {key: np.flatnonzero(labels == key) for key in instances}
    points_free = labels < 0

    payload = json.loads(args.candidates.read_text(encoding="utf-8"))
    tree = cKDTree(xyz)

    selector = None
    if args.selector_scores is not None and args.selector_scores.is_file():
        selector = np.load(args.selector_scores)
    seeds = []
    for candidate_index, candidate in enumerate(payload["candidates"]):
        members = np.asarray(candidate["members"], dtype=np.int64)
        if len(members) < args.min_support or len(members) > args.max_support:
            continue
        pts = xyz[members]
        extent = float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)))
        if extent > args.max_extent:
            continue
        if components_ratio(pts) < args.min_connectivity:
            continue
        duplicate = False
        # An absorbed object necessarily overlaps its host, so when splitting is
        # allowed overlap cannot be treated as "already discovered".
        for value in ({} if args.allow_split else existing).values():
            if not len(value):
                continue
            shared = len(np.intersect1d(members, value))
            if shared / max(len(np.union1d(members, value)), 1) > args.overlap_drop:
                duplicate = True
                break
        if duplicate:
            continue
        quality = float(selector[candidate_index]) if selector is not None and candidate_index < len(selector) else -1.0
        if selector is not None and quality < 0:
            quality = -0.5 - 1e-6 * len(members)   # keep unscreened candidates last
        seeds.append((quality, len(members), members))
    if selector is not None:
        seeds.sort(key=lambda item: -item[0])
        if args.top_seeds:
            seeds = seeds[: args.top_seeds]
    else:
        seeds.sort(key=lambda item: -item[1])
    kept: list[np.ndarray] = []
    for *_, members in seeds:
        # When splitting is allowed a small seed often sits inside a big one; dropping
        # it as a duplicate would discard exactly the absorbed objects we are after.
        if not args.allow_split and any(
                len(np.intersect1d(members, other)) / max(len(members), 1) > args.overlap_drop
                for other in kept):
            continue
        kept.append(members)

    new_instances = {}
    next_id = max(instances, default=-1) + 1
    splits = 0
    claimed: list[np.ndarray] = []
    for members in kept:
        if args.mode == "m0":
            final = members
        else:
            radius = args.fixed_radius if args.mode == "m1" else \
                class_radius(semantic, members, label_features, priors)
            final = grow(xyz, features, members, radius, args.feature_threshold, tree)
        final = final[~np.isin(final, np.concatenate(claimed) if claimed else np.zeros(0, np.int64))]
        free = final[points_free[final]]
        stolen = []
        if args.allow_split and splits < args.max_splits:
            # the seed grew into a host: carve the grown region out if the host stays intact
            taken = final[~points_free[final]]
            if len(taken) >= args.min_new_points:
                host_ids, host_counts = np.unique(labels[taken], return_counts=True)
                order = np.argsort(-host_counts)
                for position in order:
                    host_id = int(host_ids[position])
                    if host_id < 0:
                        continue
                    region = taken[labels[taken] == host_id]
                    host_members = existing[host_id]
                    if len(host_members) < args.host_factor * max(len(region), 1):
                        continue
                    remainder = np.setdiff1d(host_members, region)
                    if len(remainder) < 100:
                        continue
                    if components_ratio(xyz[remainder]) < args.host_connectivity:
                        continue
                    if components_ratio(xyz[region]) < args.min_connectivity:
                        continue
                    stolen.append(region)
                    splits += 1
                    break
        final = np.concatenate([free] + stolen) if stolen else free
        if len(final) < args.min_new_points:
            continue
        claimed.append(final)
        if args.class_source == "geometry" and priors is not None:
            # the size/shape prior is defined on whole objects and these blobs are compact,
            # which is exactly the regime where it beats the smoothed semantic channel
            from category_priors.class_posterior import gaussian_logpdf

            points = xyz[final]
            centred = points - points.mean(axis=0)
            _, _, vt = np.linalg.svd(centred, full_matrices=False)
            projected = centred @ vt.T
            dims = np.sort(projected.max(axis=0) - projected.min(axis=0))[::-1]
            geometry = gaussian_logpdf(np.log(np.maximum(dims, 1e-4)),
                                       priors.mean, priors.covariance)[priors.prior_columns]
            scores = geometry + priors.frequency
            best = int(np.argmax(scores))
            shifted = np.exp(scores - scores.max())
            class_name = priors.candidates[best]
            confidence = float(shifted[best] / max(shifted.sum(), 1e-12))
        else:
            class_name, confidence = assign_classes(
                semantic, label_features, final, xyz=xyz,
                fusion=priors if args.class_source == "fused" else None)
        new_instances[next_id] = {"members": final, "class": class_name,
                                  "score": round(float(confidence), 4)}
        next_id += 1

    out_labels = labels.copy()
    # a split takes points away from a host, so clear every claimed region first
    for record in new_instances.values():
        out_labels[record["members"]] = -1
    out_instances = {str(key): value for key, value in instances.items()}
    for new_id, record in new_instances.items():
        members = record.pop("members")
        out_labels[members] = new_id
        pts = xyz[members]
        low, high = pts.min(axis=0), pts.max(axis=0)
        corners = []
        for corner_x in (low[0], high[0]):
            for corner_y in (low[1], high[1]):
                for corner_z in (low[2], high[2]):
                    corners.extend([float(corner_x), float(corner_y), float(corner_z)])
        out_instances[str(new_id)] = {"bbox": corners, "class": record["class"],
                                      "score": record["score"]}
    # drop baseline instances that a split emptied out
    survivors = {}
    for key, value in out_instances.items():
        instance_id = int(key)
        if instance_id in instances and not np.any(out_labels == instance_id):
            continue
        survivors[key] = value
    out_instances = survivors

    payload_out = dict(baseline)
    payload_out["point_labels"] = out_labels.tolist()
    payload_out["instances"] = out_instances
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "output.json").write_text(json.dumps(payload_out), encoding="utf-8")
    print(json.dumps({"scene": args.scene, "mode": args.mode,
                      "seeds": len(kept), "added": len(new_instances), "splits": splits,
                      "baseline": len(instances)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
