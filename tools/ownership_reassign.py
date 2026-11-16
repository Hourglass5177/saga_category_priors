"""P2b diagnostic: can a small centre claim host Gaussians at low damage?

For one host-absorbed target, this script recomputes the *actual* assignment
score used by tiled clustering:

    hybrid = ratio * cosine(feature, centre) + (1-ratio) * exp(-||xyz-centre|| / radius)

For every Gaussian currently assigned to the host, it asks whether one of the
candidate small centres from P2a scores higher than the host centre by a margin.
It then builds the claimed set and reports target coverage, IoU and damage
(fraction of claimed Gaussians that are not the target).  A low-damage point is
the prerequisite for P2b; if even this GT-diagnostic fails, a class prior or 2D
mask evidence is needed before ownership can be changed.

    python tools/ownership_reassign.py --scene scene0652_00 --gt-instance 9 \
        --centers ../outputs/fix-20261115-p2a/centers/scene0652_00.npz \
        --predictions ../outputs/fix-20261115-full/all70_clip \
        --output ../outputs/fix-20261115-p2a/reassign_scene0652_00_9.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_ROOT = Path(
    "/mnt/data/3dgs-research/project/cloud-root/autodl-tmp/saga/data/scannet-saga"
)
DEFAULT_GT = Path("/mnt/data/3dgs-research/project/work/scale/outputs/gt")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--gt-instance", type=int, required=True)
    parser.add_argument("--centers", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--gt", type=Path, default=DEFAULT_GT)
    parser.add_argument("--saga-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--radius", type=float, default=0.05)
    parser.add_argument("--candidate-radius", type=float, default=0.6)
    parser.add_argument("--candidate-min-support", type=int, default=40)
    parser.add_argument("--candidate-max-support", type=int, default=3000)
    parser.add_argument("--feature-ratio", type=float, default=0.5)
    parser.add_argument("--margins", type=float, nargs="+",
                        default=[0.0, 0.05, 0.1, 0.2, 0.3])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    from scipy.spatial import cKDTree

    from category_priors.evaluator import load_ground_truth_npz, load_ply_xyz
    from category_priors.taxonomy import load_taxonomy
    from tools.scale_adaptive_cluster import (FEATURE_PREFIX, normalize_rows,
                                              read_ply_columns, read_ply_features,
                                              unit_cube)
    from tools.target_eval import _vertex_instance_classes

    root = args.saga_root / args.scene
    xyz = read_ply_columns(root / "output_models/point_cloud/iteration_30000/"
                                  "scene_point_cloud.ply", ["x", "y", "z"])
    features = read_ply_features(root / "saga/contrastive_feature_point_cloud.ply",
                                 FEATURE_PREFIX)
    normalized_features = normalize_rows(features)
    normalized_xyz = unit_cube(xyz)

    coords, ground = load_ground_truth_npz(args.gt / f"{args.scene}.npz", args.scene)
    distance, nearest = cKDTree(coords).query(xyz, k=1, distance_upper_bound=args.radius,
                                              workers=-1)
    mapped = np.isfinite(distance)
    truth = np.full(len(xyz), -1, dtype=np.int64)
    truth[mapped] = ground.instance[np.where(mapped, nearest, 0)[mapped]]
    own = truth == args.gt_instance
    if not own.any():
        raise SystemExit(f"GT instance {args.gt_instance} has no mapped Gaussians")
    payload = json.loads((args.predictions / args.scene / "output.json").read_text(
        encoding="utf-8"))
    labels = np.asarray(payload["point_labels"], dtype=np.int64).reshape(-1)
    values, counts = np.unique(labels[own], return_counts=True)
    host = int(values[np.argmax(counts)])
    host_mask = labels == host if host >= 0 else np.zeros(len(labels), dtype=bool)
    if not host_mask.any():
        raise SystemExit("target has no host instance")

    data = np.load(args.centers)
    centres = np.asarray(data["xyz_centers"], dtype=np.float64)
    feature_centres = np.asarray(data["feature_centers"], dtype=np.float64)
    radii = np.maximum(np.asarray(data["radii"], dtype=np.float64), 1e-6)
    support = np.asarray(data["support"], dtype=np.int64)
    span = np.asarray(data["span"], dtype=np.float64)
    origin = np.asarray(data["origin"], dtype=np.float64)
    world = origin + centres * np.where(span > 1e-6, span, 1.0)
    target_centroid = xyz[own].mean(axis=0)
    d_target = np.linalg.norm(world - target_centroid, axis=1)

    host_centroid = normalized_xyz[host_mask].mean(axis=0)
    host_center = int(np.argmin(np.linalg.norm(centres - host_centroid, axis=1)))
    candidate_max = max(args.candidate_max_support, 3 * int(own.sum()))
    candidates = []
    for index in np.argsort(d_target):
        if d_target[index] > args.candidate_radius:
            break
        if index == host_center:
            continue
        if support[index] < args.candidate_min_support:
            continue
        if support[index] > candidate_max:
            continue
        candidates.append(int(index))
    if not candidates:
        raise SystemExit("no candidate centre; this is a clustering case, use P2c")

    host_points = np.flatnonzero(host_mask)
    similarity = normalized_features[host_points] @ feature_centres.T
    spatial_distance = np.linalg.norm(
        normalized_xyz[host_points, None, :] - centres[None, :, :], axis=-1)
    spatial = np.exp(-spatial_distance / radii[None, :])
    hybrid = args.feature_ratio * similarity + (1.0 - args.feature_ratio) * np.clip(
        spatial, 0.0, 1.0)
    host_score = hybrid[:, host_center]
    candidate_scores = hybrid[:, candidates]
    best_candidate = np.argmax(candidate_scores, axis=1)
    best_score = candidate_scores[np.arange(len(host_points)), best_candidate]
    best_candidate_global = np.asarray(candidates)[best_candidate]
    target_flag = own[host_points]

    rows = []
    for margin in args.margins:
        claimed = best_score > host_score + margin
        claimed_points = host_points[claimed]
        claimed_target = target_flag[claimed]
        claimed_support = int(claimed.sum())
        if claimed_support:
            damage = float(1.0 - claimed_target.mean())
            coverage = float(claimed_target.sum() / max(int(own.sum()), 1))
            shared = int(claimed_target.sum())
            union = int(claimed_support + own.sum() - shared)
            iou = float(shared / max(union, 1))
        else:
            damage, coverage, iou = 0.0, 0.0, 0.0
        rows.append({
            "margin": margin,
            "claimed": claimed_support,
            "damage": round(damage, 4),
            "target_coverage": round(coverage, 4),
            "iou": round(iou, 4),
            "recovery": bool(iou >= 0.25),
            "candidate_centres": sorted(set(int(index) for index in best_candidate_global[claimed])),
        })

    gt_class = _vertex_instance_classes(ground.semantic, ground.instance,
                                        load_taxonomy().canonical_classes).get(
                                            args.gt_instance)
    result = {
        "scene": args.scene,
        "gt_instance": args.gt_instance,
        "gt_class": gt_class,
        "target_support": int(own.sum()),
        "host_instance": host,
        "host_support": int(host_mask.sum()),
        "host_center": host_center,
        "candidates": candidates,
        "candidate_supports": {int(index): int(support[index]) for index in candidates},
        "margins": rows,
        "best_low_damage": next((row for row in sorted(rows, key=lambda item: item["margin"])
                                 if row["damage"] <= 0.05), None),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2),
                           encoding="utf-8")
    print(json.dumps({key: result[key] for key in (
        "scene", "gt_instance", "gt_class", "target_support", "host_support",
        "candidates", "best_low_damage")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
