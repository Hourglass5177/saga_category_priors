"""Evaluate per-scene feature adaptation on target-vs-host separability.

Training never sees ground truth; this tool reads GT only to score.  For each frozen
target it finds the prediction instance that owns most of its Gaussians (the host),
samples target/host Gaussians, and compares raw vs adapted features:

    cohesion   = mean cosine inside the target
    separation = mean cosine between target and host
    auc        = AUC of cosine-to-target-mean separating target vs host

The pre-registered success criterion is adapted AUC >= 0.65 (raw is about 0.5).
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenes", nargs="+", required=True)
    parser.add_argument("--targets", type=Path, required=True)
    parser.add_argument("--adapted", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--saga-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--gt", type=Path, default=DEFAULT_GT)
    parser.add_argument("--features", default="saga/contrastive_feature_point_cloud.ply")
    parser.add_argument("--max-points", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from scipy.spatial import cKDTree
    from sklearn.metrics import roc_auc_score

    from category_priors.evaluator import load_ground_truth_npz, load_ply_xyz
    from tools.scale_adaptive_cluster import FEATURE_PREFIX, read_ply_features

    targets = [entry for entry in json.loads(args.targets.read_text(encoding="utf-8"))["targets"]
               if entry["status"] == "keep"]
    rng = np.random.default_rng(args.seed)
    rows = []
    for scene in args.scenes:
        raw = read_ply_features(args.saga_root / scene / args.features, FEATURE_PREFIX)
        raw = raw / np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), 1e-8)
        adapted_path = args.adapted / scene / "adapted_features.npy"
        if not adapted_path.is_file():
            print(f"skip {scene}: no {adapted_path}")
            continue
        adapted = np.load(adapted_path)
        if adapted.shape != raw.shape:
            raise SystemExit(f"{scene}: adapted {adapted.shape} != raw {raw.shape}")
        adapted = adapted / np.maximum(np.linalg.norm(adapted, axis=1, keepdims=True), 1e-8)
        xyz = load_ply_xyz(args.saga_root / scene / "output_models/point_cloud/"
                           "iteration_30000/scene_point_cloud.ply")
        coords, ground = load_ground_truth_npz(args.gt / f"{scene}.npz", scene)
        distance, nearest = cKDTree(coords).query(xyz, k=1, distance_upper_bound=0.05,
                                                  workers=-1)
        mapped = np.isfinite(distance)
        truth = np.full(len(xyz), -1, dtype=np.int64)
        truth[mapped] = ground.instance[np.where(mapped, nearest, 0)[mapped]]
        payload = json.loads((args.predictions / scene / "output.json").read_text(encoding="utf-8"))
        labels = np.asarray(payload["point_labels"], dtype=np.int64).reshape(-1)
        for target in [entry for entry in targets if entry["scene"] == scene]:
            own = np.flatnonzero(truth == int(target["instance"]))
            if len(own) < 20:
                continue
            values, counts = np.unique(labels[own], return_counts=True)
            host = int(values[np.argmax(counts)])
            if host < 0:
                continue
            host_points = np.flatnonzero(labels == host)
            if len(host_points) < 20 or np.array_equal(host_points, own):
                continue
            own_sample = rng.choice(own, size=min(args.max_points, len(own)), replace=False)
            host_sample = rng.choice(host_points, size=min(args.max_points, len(host_points)),
                                     replace=False)
            row = {"scene": scene, "instance": int(target["instance"]),
                   "class": target["class"], "support": int(len(own)),
                   "host": host, "host_support": int(len(host_points))}
            for name, values in (("raw", raw), ("adapted", adapted)):
                mine = values[own_sample]
                theirs = values[host_sample]
                mean = mine.mean(axis=0)
                mean = mean / max(np.linalg.norm(mean), 1e-8)
                cohesion = float((mine @ mean).mean())
                separation = float((theirs @ mean).mean())
                scores = np.concatenate([mine @ mean, theirs @ mean])
                truth_labels = np.concatenate([np.ones(len(mine)), np.zeros(len(theirs))])
                auc = float(roc_auc_score(truth_labels, scores))
                row[name] = {"cohesion": round(cohesion, 4),
                             "separation": round(separation, 4),
                             "margin": round(cohesion - separation, 4),
                             "auc": round(auc, 4)}
            rows.append(row)
    raw_auc = [row["raw"]["auc"] for row in rows]
    adapted_auc = [row["adapted"]["auc"] for row in rows]
    summary = {
        "targets": len(rows),
        "raw_auc_median": round(float(np.median(raw_auc)), 4) if rows else None,
        "adapted_auc_median": round(float(np.median(adapted_auc)), 4) if rows else None,
        "raw_margin_median": round(float(np.median([row["raw"]["margin"] for row in rows])), 4)
        if rows else None,
        "adapted_margin_median": round(float(np.median([row["adapted"]["margin"] for row in rows])), 4)
        if rows else None,
        "targets_auc_ge_065": sum(1 for value in adapted_auc if value >= 0.65),
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({key: summary[key] for key in (
        "targets", "raw_auc_median", "adapted_auc_median",
        "raw_margin_median", "adapted_margin_median", "targets_auc_ge_065")},
        ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
