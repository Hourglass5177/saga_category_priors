"""Release a swallowed object out of the instance that holds it.

Provenance first: the host attribution shows a target's gaussians sit mostly inside one predicted
instance (median 56-65%), not in the noise pool. So the question is no longer "how do I find it in
the background" but "which part of this host is a separate object".

For one host instance this builds candidate subsets from its own members, then accepts them under
three priors that differ *only* in the prior -- the class evidence is identical for all three:

    A  generic      support and a minimum extent, no category
    B  whole-object the extent fits the class's complete size
    C  fragment     the extent fits P(piece size | class, share of support)

Damage is measured explicitly: of the gaussians taken away, how many did not belong to the target.

    python tools/host_release.py --scene scene0353_02 --gt 35 --host 43 \
        --predictions ../outputs/all70 --output ../outputs/release_book.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from category_priors.evaluator import load_ground_truth_npz, load_ply_xyz  # noqa: E402
from category_priors.taxonomy import load_taxonomy  # noqa: E402
from tools.noise_rescue import prior_name  # noqa: E402
from tools.seed_proposer import pca_extents  # noqa: E402
from tools.target_eval import _vertex_instance_classes  # noqa: E402

DEFAULT_ROOT = Path(
    "/mnt/data/3dgs-research/project/cloud-root/autodl-tmp/saga/data/scannet-saga"
)
POINT_CLOUD = "output_models/point_cloud/iteration_30000/scene_point_cloud.ply"


def point_normals(points: np.ndarray, k: int = 16) -> np.ndarray:
    """Surface normal per gaussian from its own neighbourhood, so a wall and a cup differ."""
    from scipy.spatial import cKDTree

    tree = cKDTree(points)
    _, idx = tree.query(points, k=min(k, len(points)), workers=-1)
    normals = np.zeros_like(points)
    for row in range(len(points)):
        patch = points[idx[row]]
        patch = patch - patch.mean(axis=0)
        values, vectors = np.linalg.eigh(patch.T @ patch)
        normals[row] = vectors[:, 0]
    return normals


def surface_variation(points: np.ndarray, k: int = 24) -> np.ndarray:
    """How far each point is from being locally flat: high on a cup, low on a table top.

    This does not cut the host apart -- the host is one connected surface at 3 cm -- it selects
    the points that protrude, which is the only way to isolate something without disconnecting it.
    """
    from scipy.spatial import cKDTree

    tree = cKDTree(points)
    _, idx = tree.query(points, k=min(k, len(points)), workers=-1)
    variation = np.zeros(len(points))
    for row in range(len(points)):
        patch = points[idx[row]]
        patch = patch - patch.mean(axis=0)
        values = np.linalg.eigvalsh(patch.T @ patch)
        total = float(values.sum())
        variation[row] = float(values[0] / total) if total > 1e-12 else 0.0
    return variation


def components(points: np.ndarray, radius: float, min_points: int,
               normals: np.ndarray | None = None, max_angle: float = 30.0) -> list[np.ndarray]:
    """Connected components of the host's members at one radius, in local indices."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    pairs = cKDTree(points).query_pairs(radius, output_type="ndarray")
    if normals is not None and len(pairs):
        # cut edges that cross an orientation break: this is what separates a cup from the table
        # it sits on, which plain distance never does
        agree = np.abs(np.einsum("ij,ij->i", normals[pairs[:, 0]], normals[pairs[:, 1]]))
        pairs = pairs[agree >= np.cos(np.deg2rad(max_angle))]
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])),
                       shape=(len(points), len(points)))
    count, labels = connected_components(graph, directed=False)
    groups = []
    for value in range(count):
        members = np.flatnonzero(labels == value)
        if len(members) >= min_points:
            groups.append(members)
    return groups


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--gt", type=int, required=True, help="the swallowed target")
    parser.add_argument("--host", type=int, required=True, help="instance that holds it")
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--features", default="saga_amg/contrastive_feature_point_cloud.ply")
    parser.add_argument("--priors", type=Path,
                        default=ROOT / "configs/baseline/metric-priors-train-v2.json")
    parser.add_argument("--fragment-model", type=Path, default=None)
    parser.add_argument("--gt-dir", type=Path,
                        default=Path("/mnt/data/3dgs-research/project/work/scale/outputs/gt"))
    parser.add_argument("--xyz-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--label-features", type=Path,
                        default=Path("/mnt/data/3dgs-research/project/work/scale/label_features.npy"))
    parser.add_argument("--radii", nargs="+", type=float, default=[0.03, 0.05, 0.08])
    parser.add_argument("--min-points", type=int, default=80)
    parser.add_argument("--budget", type=int, default=3)
    parser.add_argument("--boundary", choices=("cc", "normal", "curvature"), default="cc")
    parser.add_argument("--curvature-factor", type=float, default=1.5)
    parser.add_argument("--normal-angle", type=float, default=30.0)
    parser.add_argument("--anchor-class", default=None,
                        help="class taken from the noise-pool seed; the host is unnameable on its own")
    parser.add_argument("--scores", type=Path, default=None,
                        help="clip_name --mode candidate output for a probe of these blocks")
    parser.add_argument("--dump-candidates", type=Path, default=None,
                        help="write candidates as a predictions dir, so clip_name can name them")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from scipy.spatial import cKDTree

    from category_priors.class_posterior import load_fusion_priors
    from tools.class_scale_cluster import prior_scales
    from tools.scale_adaptive_cluster import (SEMANTIC_PREFIX, normalize_rows,
                                              read_ply_features)

    classes = [str(name) for name in load_taxonomy().canonical_classes]
    scales = {prior_name(k): v for k, v in prior_scales(args.priors).items()}
    priors = load_fusion_priors(args.priors)
    table = (normalize_rows(np.load(args.label_features))
             if args.label_features.is_file() else None)

    payload = json.loads((args.predictions / args.scene / "output.json").read_text())
    labels = np.asarray(payload["point_labels"], dtype=np.int64)
    xyz = load_ply_xyz(args.xyz_root / args.scene / POINT_CLOUD)
    coords, ground = load_ground_truth_npz(args.gt_dir / f"{args.scene}.npz", args.scene)
    distance, nearest = cKDTree(coords).query(xyz, k=1, distance_upper_bound=0.05, workers=-1)
    mapped = np.isfinite(distance)
    truth = np.full(len(xyz), -1, dtype=np.int64)
    truth[mapped] = ground.instance[np.where(mapped, nearest, 0)[mapped]]
    gt_classes = _vertex_instance_classes(ground.semantic, ground.instance, classes)
    target_members = np.flatnonzero(truth == args.gt)
    host_members = np.flatnonzero(labels == args.host)
    if not len(host_members) or not len(target_members):
        print(json.dumps({"error": "empty host or target"}))
        return 1

    feature_path = args.xyz_root / args.scene / args.features
    if not feature_path.is_file():
        # the 45 added scenes only carry the older feature file
        feature_path = args.xyz_root / args.scene / "saga/contrastive_feature_point_cloud.ply"
    semantic = normalize_rows(read_ply_features(feature_path, SEMANTIC_PREFIX))
    fragment = (json.loads(args.fragment_model.read_text(encoding="utf-8"))
                if args.fragment_model is not None and args.fragment_model.is_file() else None)

    fallback_scale = float(np.median(list(scales.values()))) if scales else 0.5
    raw = []
    for radius in args.radii:
        if args.boundary == "curvature":
            variation = surface_variation(xyz[host_members])
            threshold = float(np.median(variation)) * args.curvature_factor
            seeds = np.flatnonzero(variation >= threshold)
            if len(seeds) < args.min_points:
                seeds = np.argsort(-variation)[: max(args.min_points * 4, 200)]
            subset = host_members[seeds]
        host_normals = (point_normals(xyz[host_members]) if args.boundary == "normal" else None)
        pool = subset if args.boundary == "curvature" else host_members
        for group in components(xyz[pool], radius, args.min_points,
                                host_normals, args.normal_angle):
            members = pool[group]
            points = xyz[members]
            extent = float(np.max(points.max(axis=0) - points.min(axis=0)))
            if extent > 10.0:            # a scale in metres; anything larger is a unit bug
                raise SystemExit(f"尺度异常 {extent}")
            proto = semantic[members].mean(axis=0)
            proto /= max(np.linalg.norm(proto), 1e-8)
            pick = int(np.argmax(table @ proto)) if table is not None else 0
            pick = min(pick, len(classes) - 1)      # the table can be longer than the vocabulary
            raw.append({"radius": radius, "members": members,
                        "support": int(len(members)), "extent": round(extent, 4),
                        "class": classes[pick] if table is not None else None})

    if args.anchor_class:
        # a fragment inside a host has no appearance of its own; the seed left in the noise pool
        # does, so its class is the only reliable category evidence here
        for candidate in raw:
            candidate["class"] = args.anchor_class
            candidate["anchored"] = True

    # the semantic head mislabels host interior blocks, so names may come from the rendered
    # multi-view CLIP scores instead (clip_name --mode candidate on a probe of these blocks)
    if args.scores is not None and args.scores.is_file():
        scored = json.loads(args.scores.read_text(encoding="utf-8")).get(args.scene, {})
        for index, candidate in enumerate(raw):
            entry = scored.get(str(index))
            if not entry:
                continue
            best = int(np.argmax(entry["scores"]))
            candidate["class"] = str(entry["classes"][best])
            candidate["clip_mass"] = round(float(entry["scores"][best]), 4)

    # a component the size of the host itself cannot be a released object
    dropped_giant = 0
    sized = []
    for candidate in raw:
        name = prior_name(str(candidate["class"] or "").lower())
        cap = scales.get(name, fallback_scale)
        if candidate["extent"] > 1.5 * cap:
            dropped_giant += 1
            continue
        sized.append(candidate)

    # mutually exclusive partition: one gaussian belongs to one candidate only. Without this the
    # probe labels overwrite each other and almost every candidate vanishes before naming.
    claimed = np.zeros(len(xyz), dtype=bool)
    candidates, dropped_overlap = [], 0
    # smallest first: the host is one huge connected mass at larger radii, and taking it first
    # would leave nothing for the fragments we actually want to release
    for candidate in sorted(sized, key=lambda c: c["support"]):
        free = candidate["members"][~claimed[candidate["members"]]]
        if len(free) < max(args.min_points, 30):
            dropped_overlap += 1
            continue
        claimed[free] = True
        points = xyz[free]
        candidates.append({**candidate, "members": free, "support": int(len(free)),
                           "extent": round(float(np.max(points.max(axis=0)
                                                        - points.min(axis=0))), 4)})
    for index in range(len(candidates)):
        for other in range(index + 1, len(candidates)):
            assert not np.intersect1d(candidates[index]["members"],
                                      candidates[other]["members"]).size, "候选未互斥"

    if args.dump_candidates is not None:
        # write these candidates as instances so clip_name can name them in its usual way
        labels = np.full(len(xyz), -1, dtype=np.int64)
        instances = {}
        for index, candidate in enumerate(candidates):
            labels[candidate["members"]] = index
            instances[str(index)] = {"class": candidate["class"] or "",
                                     "rescue_blob": index}
        assert len(set(labels[labels >= 0].tolist())) == len(candidates), "探针实例被覆盖"
        target = args.dump_candidates / args.scene
        target.mkdir(parents=True, exist_ok=True)
        (target / "output.json").write_text(json.dumps(
            {"point_labels": labels.tolist(), "instances": instances}), encoding="utf-8")
        print(json.dumps({"dumped_candidates": len(candidates), "to": str(target),
                          "dropped_giant": dropped_giant,
                          "dropped_overlap": dropped_overlap}))
        return 0

    def _overlap(left: np.ndarray, right: np.ndarray) -> float:
        """IoU of two candidate member sets, computed on the gaussian index sets themselves."""
        a, b = set(left.tolist()), set(right.tolist())
        shared = len(a & b)
        return shared / max(len(a) + len(b) - shared, 1)

    def rank(candidate: dict, arm: str) -> float:
        """Score, not a boolean: ranking is what lets the priors differ before the budget cuts."""
        name = prior_name(str(candidate["class"] or "").lower())
        scale = scales.get(name)
        if arm == "A" or scale is None:
            return float(np.log(max(candidate["support"], 1)))
        if arm == "B":
            ratio = candidate["extent"] / scale
            return -abs(float(np.log(max(ratio, 1e-6))))
        if fragment is not None:
            entry = fragment["classes"].get(name)
            if entry:
                share = min(1.0, max(0.25, candidate["support"] / max(entry["n_support"], 1)))
                buckets = entry["v"]
                pick = min(buckets, key=lambda k: abs(float(k) - share))
                mu = buckets[pick]["mu"]
                sigma = max(buckets[pick]["sigma"], 1e-3)
                distance = abs(float(np.log(max(candidate["extent"], 1e-6)))
                               - (float(np.log(scale)) + mu))
                return -distance / sigma
        return -abs(float(np.log(max(candidate["extent"] / scale, 1e-6))))

    def trim(candidate: dict, arm: str) -> np.ndarray:
        """Let the class scale decide where the released part ends.

        A connected component grows until the host runs out of neighbours, which drags host
        material along. Keeping only the members inside the class radius around the component
        centre cuts that tail off, so the prior shapes the boundary instead of only the ranking.
        """
        members = candidate["members"]
        points = xyz[members]
        name = prior_name(str(candidate["class"] or "").lower())
        scale = scales.get(name)
        if scale is None or arm == "A":
            return members
        centre = np.median(points, axis=0)
        distance = np.linalg.norm(points - centre, axis=1)
        keep = distance <= 1.0 * scale
        if keep.sum() < max(30, 0.3 * len(members)):
            return members
        return members[keep]

    def accept(candidate: dict, arm: str) -> bool:
        name = prior_name(str(candidate["class"] or "").lower())
        scale = scales.get(name)
        if arm == "A":
            return candidate["extent"] >= 0.05
        if scale is None:
            return False
        if arm == "B":
            ratio = candidate["extent"] / scale
            return 0.2 <= ratio <= 1.5
        if fragment is not None:
            entry = fragment["classes"].get(name)
            if entry:
                share = min(1.0, max(0.25, candidate["support"] / max(entry["n_support"], 1)))
                buckets = entry["v"]
                nearest_bucket = min(buckets, key=lambda k: abs(float(k) - share))
                mu = buckets[nearest_bucket]["mu"]
                sigma = max(buckets[nearest_bucket]["sigma"], 1e-3)
                expected = float(np.log(scale)) + mu
                return abs(float(np.log(max(candidate["extent"], 1e-6))) - expected) <= 2 * sigma
        ratio = candidate["extent"] / scale
        return 0.2 <= ratio <= 1.5

    report = {"scene": args.scene, "gt": args.gt, "host": args.host,
              "gt_class": gt_classes.get(args.gt), "gt_support": int(len(target_members)),
              "host_support": int(len(host_members)), "arms": {}}
    for arm in ("A", "B", "C"):
        ranked = sorted(candidates, key=lambda c: -rank(c, arm))
        chosen = [c for c in ranked if accept(c, arm)][: args.budget]
        report.setdefault("scores", {})[arm] = [round(rank(c, arm), 3) for c in ranked[:5]]
        kept = [trim(c, arm) for c in chosen]
        taken = np.concatenate(kept) if kept else np.zeros(0, int)
        taken_set = set(taken.tolist())
        hit = 0
        for candidate, block in zip(chosen, kept):
            block = candidate["members"]
            shared = int(np.count_nonzero(truth[block] == args.gt))
            union = len(block) + len(target_members) - shared
            candidate["iou_with_gt"] = round(shared / max(union, 1), 4)
            hit += int(candidate["iou_with_gt"] >= 0.25)
        target_taken = int(np.count_nonzero(truth[taken] == args.gt)) if len(taken) else 0
        damage = 1.0 - (target_taken / len(taken)) if len(taken) else 0.0
        report["arms"][arm] = {"accepted": len(chosen), "recovered": hit,
                               "taken": int(len(taken)),
                               "damage": round(float(damage), 4),
                               "classes": [c["class"] for c in chosen],
                               "extents": [c["extent"] for c in chosen]}

    signatures = {arm: (value["accepted"], value["taken"]) for arm, value in report["arms"].items()}
    if len(set(signatures.values())) == 1:
        report["warning"] = "涓変釜鑷傜粰鍑哄畬鍏ㄧ浉鍚岀殑鎺ュ彈闆嗗悎锛屽厛鏌ュ弬鏁颁紶閫掑啀瑙ｈ"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({arm: {"accepted": value["accepted"], "recovered": value["recovered"],
                            "damage": value["damage"]}
                      for arm, value in report["arms"].items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
