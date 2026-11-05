"""Attribute every ground-truth instance to a baseline and a candidate prediction.

Comparing two arms only by aggregate AP hides the thing that matters here: an arm
that loses five large instances and recovers six small ones can post the same
number as one that changes nothing. This tool prints, per support bucket, how many
GT instances the baseline already had, how many the candidate newly reaches, and
how many it drops.

A GT instance counts as reached when some predicted instance overlaps it at
IoU >= --iou, measured in the Gaussian domain after the usual 5 cm mapping.

    python tools/attribute_gt.py --baseline outputs/A0 --candidate outputs/A3 \
        --gt outputs/gt --saga-root ... --scenes configs/baseline/phase1-scenes.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def best_iou(labels: np.ndarray, truth: np.ndarray, instance: int) -> float:
    own = truth == instance
    count = int(own.sum())
    if not count:
        return 0.0
    values, counts = np.unique(labels[own], return_counts=True)
    best = 0.0
    for value, hit in zip(values, counts):
        if value < 0:
            continue
        size = int((labels == value).sum())
        best = max(best, hit / (count + size - hit))
    return float(best)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--saga-root", type=Path, required=True)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--iou", type=float, default=0.25)
    parser.add_argument("--radius", type=float, default=0.05)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    from scipy.spatial import cKDTree

    from category_priors.evaluator import load_ground_truth_npz, load_ply_xyz

    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
    buckets = {"<1500": [0, 1500], "1500-5000": [1500, 5000], ">=5000": [5000, 10**12]}
    tally = {name: {"total": 0, "kept": 0, "new": 0, "lost": 0} for name in buckets}
    rows = []
    for scene in scenes:
        base_path = args.baseline / scene / "output.json"
        cand_path = args.candidate / scene / "output.json"
        gt_path = args.gt / f"{scene}.npz"
        ply = args.saga_root / scene / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply"
        if not (base_path.is_file() and cand_path.is_file() and gt_path.is_file() and ply.is_file()):
            continue
        xyz = load_ply_xyz(ply)
        coords, ground = load_ground_truth_npz(gt_path, scene)
        distance, nearest = cKDTree(coords).query(xyz, k=1, distance_upper_bound=args.radius, workers=-1)
        mapped = np.isfinite(distance)
        truth = np.zeros(len(xyz), dtype=np.int64)
        truth[mapped] = ground.instance[nearest[mapped]]
        base = np.asarray(json.loads(base_path.read_text(encoding="utf-8"))["point_labels"])
        cand = np.asarray(json.loads(cand_path.read_text(encoding="utf-8"))["point_labels"])
        supports = np.bincount(truth[truth > 0], minlength=int(truth.max()) + 1)
        for instance in sorted(int(v) for v in np.unique(truth) if v > 0):
            support = int(supports[instance])
            bucket = next(name for name, (low, high) in buckets.items() if low <= support < high)
            before = best_iou(base, truth, instance)
            after = best_iou(cand, truth, instance)
            tally[bucket]["total"] += 1
            if before >= args.iou and after >= args.iou:
                tally[bucket]["kept"] += 1
            elif before < args.iou <= after:
                tally[bucket]["new"] += 1
            elif before >= args.iou > after:
                tally[bucket]["lost"] += 1
            rows.append({"scene": scene, "instance": instance, "support": support,
                         "baseline": round(before, 3), "candidate": round(after, 3)})

    for name, block in tally.items():
        # Baseline recall counts the instances the baseline already reached, which
        # is kept + lost: an auditor caught the earlier kept/total hiding losses.
        block["recall_baseline"] = round((block["kept"] + block["lost"]) / block["total"], 4) \
            if block["total"] else 0.0
        block["recall_candidate"] = round((block["kept"] + block["new"]) / block["total"], 4) \
            if block["total"] else 0.0
    print(json.dumps(tally, ensure_ascii=False, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({"buckets": tally, "rows": rows},
                                          ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
