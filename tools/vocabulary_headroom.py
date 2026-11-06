"""Would a 200-class vocabulary let the size/shape prior score the small objects?

Today the pipeline and the evaluator share a 20-class vocabulary, so 93 of the 121
low-support ground-truth instances are void: their true class simply cannot be named,
and no prediction of them can ever be scored. The prior file, however, already carries
193 usable classes measured from ScanNet-train meshes, and a statistical prior needs no
per-class training to speak about a new class -- unlike the 32-prototype semantic head.

This tool measures the upper bound that vocabulary expansion would unlock: for every
low-support instance it reads the *raw* ScanNet200 label from the scene's aggregation
file and asks whether the geometry prior, ranking over all prior classes, names it
correctly at top-1 / top-5.

    python tools/vocabulary_headroom.py --output outputs/vocabulary-headroom.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--saga-root", type=Path,
                        default=Path("/mnt/data/3dgs-research/project/cloud-root/autodl-tmp/saga/data/scannet-saga"))
    parser.add_argument("--scannet-minimal", type=Path,
                        default=Path("/mnt/data/3dgs-research/project/cloud-root/autodl-tmp/saga/data/scannet-minimal"))
    parser.add_argument("--gt", type=Path,
                        default=Path("/mnt/data/3dgs-research/project/work/scale/outputs/gt"))
    parser.add_argument("--scenes", type=Path, default=Path("configs/baseline/phase1-scenes.json"))
    parser.add_argument("--priors", type=Path, default=Path("configs/baseline/metric-priors-train-v2.json"))
    parser.add_argument("--support", type=int, default=1500)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from scipy.spatial import cKDTree

    from category_priors.class_posterior import gaussian_logpdf, load_fusion_priors
    from category_priors.evaluator import load_ground_truth_npz, load_ply_xyz
    from long_tail_stats import read_groups, read_segments, vertex_instances

    priors = load_fusion_priors(args.priors)
    names = priors.candidates          # 31 SAGA classes share the prior columns
    all_names = [name.lower() for name in priors.names]
    valid = np.asarray([True] * len(all_names))
    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]

    rows = []
    for scene in scenes:
        gt_path = args.gt / f"{scene}.npz"
        ply = args.saga_root / scene / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply"
        scan = args.scannet_minimal / "scans" / scene
        if not (gt_path.is_file() and ply.is_file() and scan.is_dir()):
            continue
        groups = read_groups(scan / f"{scene}.aggregation.json")
        segments = read_segments(scan / f"{scene}_vh_clean_2.0.010000.segs.json")
        _, meta = vertex_instances(groups, segments)
        raw_label = {int(value): str(row["raw_label"]).lower() for value, row in meta.items()}

        xyz = load_ply_xyz(ply)
        coords, ground = load_ground_truth_npz(gt_path, scene)
        distance, nearest = cKDTree(coords).query(xyz, k=1, distance_upper_bound=0.05, workers=-1)
        mapped = np.isfinite(distance)
        truth = np.zeros(len(xyz), dtype=np.int64)
        truth[mapped] = ground.instance[nearest[mapped]]
        support = np.bincount(truth[truth > 0], minlength=int(truth.max()) + 1)

        for value, label in raw_label.items():
            count = int(support[value]) if value < len(support) else 0
            if not (0 < count < args.support):
                continue
            if label not in all_names:
                continue
            own = np.flatnonzero(truth == value)
            if len(own) < 30:
                continue
            points = xyz[own]
            centred = points - points.mean(axis=0)
            _, _, vt = np.linalg.svd(centred, full_matrices=False)
            projected = centred @ vt.T
            dims = np.sort(projected.max(axis=0) - projected.min(axis=0))[::-1]
            scores = gaussian_logpdf(np.log(np.maximum(dims, 1e-4)),
                                     priors.mean, priors.covariance)
            scores = np.where(valid, scores, -np.inf)
            order = np.argsort(-scores)
            target = all_names.index(label)
            rank = int(np.where(order == target)[0][0]) + 1
            rows.append({"scene": scene, "instance": int(value), "label": label,
                         "support": count, "rank_197": rank,
                         "top1": all_names[int(order[0])],
                         "saga_class": label in names})
        print(f"{scene}: {len(rows)}", flush=True)

    summary = {"low_support_instances": len(rows),
               "top1": round(float(np.mean([row["rank_197"] == 1 for row in rows])), 4) if rows else None,
               "top5": round(float(np.mean([row["rank_197"] <= 5 for row in rows])), 4) if rows else None,
               "median_rank": float(np.median([row["rank_197"] for row in rows])) if rows else None}
    summary["labels"] = Counter(row["label"] for row in rows).most_common(20)
    summary["by_instance"] = rows
    print(json.dumps({key: summary[key] for key in ("low_support_instances", "top1", "top5",
                                                    "median_rank", "labels")},
                     ensure_ascii=False, indent=2))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
