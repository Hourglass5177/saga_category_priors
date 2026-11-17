"""P0 oracle-seeded host decomposition on 8e6 (diagnostic only).

For each A0-absorbed target:
- host = A0 prediction owning most target Gaussians;
- sample 10/20/40% of the target Gaussians *inside the host* as GT seeds;
- target prototype = mean seed feature; host prototype = mean feature of host
  Gaussians outside the target (oracle host, no target contamination);
- score = cosine(feature, target) - cosine(feature, host);
- assign host points with score > threshold to the target;
- evaluate on held-out target Gaussians only (seeds excluded).

This is an upper-bound diagnostic: GT is used for seeds and host prototype.
It cannot be reported as an automatic method.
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

TARGET = {"cup", "socket", "phone", "speaker", "switch", "book", "lamp", "trash can"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", default="8e6ff28354")
    parser.add_argument("--scene-root", type=Path, required=True)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--features", default="saga/contrastive_feature_point_cloud.ply")
    parser.add_argument("--fractions", nargs="+", type=float, default=[0.1, 0.2, 0.4])
    parser.add_argument("--thresholds", nargs="+", type=float, default=[0.0, 0.05, 0.1])
    parser.add_argument("--draws", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--only-absorbed", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from scipy.spatial import cKDTree

    from category_priors.evaluator import load_ground_truth_npz, load_ply_xyz
    from tools.scale_adaptive_cluster import FEATURE_PREFIX, read_ply_features

    rng = np.random.default_rng(args.seed)
    xyz = load_ply_xyz(args.scene_root / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply")
    features = read_ply_features(args.scene_root / args.features, FEATURE_PREFIX)
    features = features / np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-8)
    coords, ground = load_ground_truth_npz(args.gt / f"{args.scene}.npz", args.scene)
    summary = json.loads((args.gt / f"{args.scene}.json").read_text(encoding="utf-8"))
    classes = summary.get("instance_classes") or []
    distance, nearest = cKDTree(coords).query(xyz, k=1, distance_upper_bound=0.05, workers=-1)
    mapped = np.isfinite(distance)
    truth = np.full(len(xyz), -1, dtype=np.int64)
    truth[mapped] = ground.instance[np.where(mapped, nearest, 0)[mapped]]
    labels = np.asarray(json.loads((args.predictions / "output.json").read_text(encoding="utf-8"))
                        ["point_labels"], dtype=np.int64)

    rows = []
    for instance in np.unique(truth):
        if instance <= 0 or instance - 1 >= len(classes):
            continue
        name = str(classes[instance - 1]).lower()
        if name not in TARGET:
            continue
        own_mask = truth == instance
        own = np.flatnonzero(own_mask)
        if len(own) < 20:
            continue
        values, counts = np.unique(labels[own], return_counts=True)
        host = int(values[np.argmax(counts)])
        host_points = np.flatnonzero(labels == host)
        if host < 0 or len(host_points) < 20:
            continue
        own_host = np.intersect1d(own, host_points)
        host_non_target = np.setdiff1d(host_points, own)
        if len(own_host) < 20 or len(host_non_target) < 20:
            continue
        # A0 baseline best IoU/absorbed
        baseline_iou = 0.0
        baseline_cover = 0.0
        for prediction in np.unique(labels[labels >= 0]):
            predicted = labels == prediction
            inter = int(np.count_nonzero(predicted & own_mask))
            if inter == 0:
                continue
            baseline_iou = max(baseline_iou, inter / float(np.count_nonzero(predicted | own_mask)))
            baseline_cover = max(baseline_cover, inter / max(len(own), 1))
        if args.only_absorbed and not (baseline_iou < 0.25 and baseline_cover >= 0.5):
            continue
        for fraction in args.fractions:
            seed_count = max(1, int(round(fraction * len(own_host))))
            seed_count = min(seed_count, len(own_host) - 1)
            if seed_count < 1:
                continue
            for draw in range(args.draws):
                seeds = rng.choice(own_host, size=seed_count, replace=False)
                eval_own = np.setdiff1d(own_host, seeds)
                if len(eval_own) < 10:
                    continue
                target_proto = features[seeds].mean(axis=0)
                host_proto = features[host_non_target].mean(axis=0)
                target_proto = target_proto / max(np.linalg.norm(target_proto), 1e-8)
                host_proto = host_proto / max(np.linalg.norm(host_proto), 1e-8)
                scores = features[host_points] @ target_proto - features[host_points] @ host_proto
                for threshold in args.thresholds:
                    selected = host_points[scores > threshold]
                    predicted = np.zeros(len(xyz), dtype=bool)
                    predicted[selected] = True
                    eval_mask = np.zeros(len(xyz), dtype=bool)
                    eval_mask[eval_own] = True
                    inter = int(np.count_nonzero(predicted & eval_mask))
                    union = int(np.count_nonzero(predicted | eval_mask))
                    iou = inter / max(union, 1)
                    coverage = inter / max(len(eval_own), 1)
                    damage = int(np.count_nonzero(predicted[host_non_target])) / max(len(host_non_target), 1)
                    rows.append({
                        "instance": int(instance), "class": name, "own": int(len(own)),
                        "own_in_host": int(len(own_host)), "host": host,
                        "host_support": int(len(host_points)), "fraction": float(fraction),
                        "draw": int(draw), "threshold": float(threshold),
                        "seed_count": int(seed_count), "eval_count": int(len(eval_own)),
                        "iou": round(float(iou), 4), "coverage": round(float(coverage), 4),
                        "damage": round(float(damage), 4),
                        "baseline_iou": round(float(baseline_iou), 4),
                        "baseline_cover": round(float(baseline_cover), 4),
                        "baseline_absorbed": bool(baseline_iou < 0.25 and baseline_cover >= 0.5),
                    })

    # Aggregate: for each fraction/threshold, count targets with median IoU>=.25
    grouped = {}
    for row in rows:
        key = (row["fraction"], row["threshold"])
        grouped.setdefault(key, {}).setdefault(row["instance"], []).append(row)
    summary_rows = []
    for (fraction, threshold), per_target in sorted(grouped.items()):
        target_stats = []
        for instance, values in per_target.items():
            iou = float(np.median([v["iou"] for v in values]))
            damage = float(np.median([v["damage"] for v in values]))
            target_stats.append({"instance": instance, "class": values[0]["class"],
                                 "iou_median": round(iou, 4), "damage_median": round(damage, 4),
                                 "pass": bool(iou >= 0.25 and damage <= 0.05)})
        summary_rows.append({
            "fraction": fraction, "threshold": threshold,
            "targets": len(target_stats),
            "targets_iou_ge_025": sum(1 for t in target_stats if t["iou_median"] >= 0.25),
            "targets_pass": sum(1 for t in target_stats if t["pass"]),
            "median_iou": round(float(np.median([t["iou_median"] for t in target_stats])), 4)
            if target_stats else None,
            "target_stats": target_stats,
        })
    payload = {"scene": args.scene, "rows": rows, "summary": summary_rows,
               "note": "GT seeds + GT-excluded host prototype; upper-bound diagnostic only"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    for row in summary_rows:
        print(f"fraction={row['fraction']:.2f} threshold={row['threshold']:.2f} "
              f"targets={row['targets']} iou>=.25={row['targets_iou_ge_025']} "
              f"pass={row['targets_pass']} median_iou={row['median_iou']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
