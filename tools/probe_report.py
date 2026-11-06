"""Score one arm's predicted instances against ground truth, per support bucket.

Used by the scale-adaptive clustering probe: for every arm it reports how many of
the predicted instances actually correspond to an object (precision) and how many
ground-truth instances are reached, split by GT support so the long tail is
visible instead of being averaged away.

    python tools/probe_report.py --predictions outputs/probe --arms a0 a1 a2 a3 \
        --gt outputs/gt --saga-root ... --scenes probe3.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", required=True)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--saga-root", type=Path, required=True)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--iou", type=float, default=0.25)
    parser.add_argument("--evaluable-only", action="store_true",
                        help="count only GT instances carrying a taxonomy class; the old "
                             "behaviour included out-of-vocabulary ones and inflated the tail denominator")
    parser.add_argument("--radius", type=float, default=0.05)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    from scipy.spatial import cKDTree

    from category_priors.evaluator import load_ground_truth_npz, load_ply_xyz

    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
    prepared = {}
    for scene in scenes:
        gt_path = args.gt / f"{scene}.npz"
        ply = args.saga_root / scene / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply"
        if not (gt_path.is_file() and ply.is_file()):
            continue
        xyz = load_ply_xyz(ply)
        coords, ground = load_ground_truth_npz(gt_path, scene)
        distance, nearest = cKDTree(coords).query(xyz, k=1, distance_upper_bound=args.radius,
                                                   workers=-1)
        mapped = np.isfinite(distance)
        gaussian_instance = np.zeros(len(xyz), dtype=np.int64)
        gaussian_instance[mapped] = ground.instance[nearest[mapped]]
        # an instance is only evaluable if at least one of its vertices carries a class
        # from the taxonomy; the rest belong to classes the protocol cannot score
        evaluable = {int(value) for value in np.unique(ground.instance[ground.instance >= 0])
                     if np.any((ground.instance == value) & (ground.semantic >= 0))}
        prepared[scene] = (gaussian_instance, evaluable)

    buckets = {"<1500": [0, 1500], "1500-5000": [1500, 5000], ">=5000": [5000, 10 ** 12]}
    report = {}
    for arm in args.arms:
        totals = {"instances": 0, "matched": 0}
        bucket_rows = {name: {"total": 0, "hit": 0} for name in buckets}
        for scene, (truth, evaluable) in prepared.items():
            path = args.predictions / arm / scene / "output.json"
            if not path.is_file():
                continue
            labels = np.asarray(json.loads(path.read_text(encoding="utf-8"))["point_labels"])
            predicted = sorted(int(v) for v in np.unique(labels) if v >= 0)
            support = np.bincount(truth[truth > 0], minlength=int(truth.max()) + 1)
            truth_ids = sorted(int(v) for v in np.unique(truth) if v > 0)
            if args.evaluable_only:
                truth_ids = [value for value in truth_ids if value in evaluable]
            intersection = {}
            for instance in predicted:
                own = labels == instance
                values, counts = np.unique(truth[own], return_counts=True)
                for value, count in zip(values, counts):
                    if value > 0:
                        intersection[(instance, int(value))] = int(count)
            predicted_size = {instance: int((labels == instance).sum()) for instance in predicted}
            totals["instances"] += len(predicted)
            matched = 0
            for instance in predicted:
                best = 0.0
                for other in truth_ids:
                    shared = intersection.get((instance, other), 0)
                    if shared:
                        best = max(best, shared / (predicted_size[instance] + int(support[other]) - shared))
                if best >= args.iou:
                    matched += 1
            totals["matched"] += matched
            for instance in truth_ids:
                size = int(support[instance])
                bucket = next((name for name, (low, high) in buckets.items() if low <= size < high), None)
                if bucket is None:
                    continue
                bucket_rows[bucket]["total"] += 1
                best = 0.0
                for other in predicted:
                    shared = intersection.get((other, instance), 0)
                    if shared:
                        best = max(best, shared / (int(support[instance]) + predicted_size[other] - shared))
                if best >= args.iou:
                    bucket_rows[bucket]["hit"] += 1
        report[arm] = {
            "instances": totals["instances"],
            "precision": round(totals["matched"] / totals["instances"], 4) if totals["instances"] else 0.0,
            "buckets": {name: {"total": row["total"], "hit": row["hit"],
                               "recall": round(row["hit"] / row["total"], 4) if row["total"] else 0.0}
                        for name, row in bucket_rows.items()},
        }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
