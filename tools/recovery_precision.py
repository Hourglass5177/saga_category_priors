"""How many of the newly added instances actually land on a labelled object.

``eval_tail_instances.py`` asks, per GT instance, whether anything covers it. This
tool asks the opposite question, which is what decides whether a recovery arm is
usable at all: of the instances it added, how many overlap a GT instance.

    python tools/recovery_precision.py --merged merged-reob \
        --base b0-20261029 --saga-root <scannet-saga> \
        --scenes configs/baseline/phase1-scenes.json --output precision.json --label A2
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from category_priors.evaluator import load_ground_truth_npz, load_ply_xyz  # noqa: E402
from category_priors.instance_projection import project_declared_instances  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--merged", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True, help="B0 output root (has gt/)")
    parser.add_argument("--saga-root", type=Path, required=True)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--label", default="")
    args = parser.parse_args()

    from scipy.spatial import cKDTree

    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
    rows = []
    for index, scene in enumerate(scenes, 1):
        merge_path = args.merged / scene / "merge.json"
        output_path = args.merged / scene / "output.json"
        gt_path = args.base / "gt" / f"{scene}.npz"
        if not (merge_path.is_file() and output_path.is_file() and gt_path.is_file()):
            continue
        payload = json.loads(output_path.read_text(encoding="utf-8"))
        labels = project_declared_instances(payload["point_labels"], payload["instances"]).point_labels
        coords, ground = load_ground_truth_npz(gt_path, scene)
        points = load_ply_xyz(args.saga_root / scene /
                              "output_models/point_cloud/iteration_30000/scene_point_cloud.ply")
        distance, nearest = cKDTree(coords).query(points, k=1, distance_upper_bound=0.05, workers=-1)
        mapped = np.isfinite(distance)
        gaussian_gt = np.zeros(len(points), dtype=np.int64)
        gaussian_gt[mapped] = ground.instance[nearest[mapped]]
        sizes = np.bincount(gaussian_gt[gaussian_gt > 0],
                            minlength=int(gaussian_gt.max()) + 1)
        report = json.loads(merge_path.read_text(encoding="utf-8"))
        for item in report["new_instances"]:
            own = labels == item["instance_id"]
            if not own.any():
                rows.append(dict(scene=scene, instance=item["instance_id"],
                                 category=item["class"], members=0, best_iou=0.0))
                continue
            values, counts = np.unique(gaussian_gt[own], return_counts=True)
            keep = values > 0
            best = max((c / (own.sum() + sizes[v] - c)
                        for v, c in zip(values[keep], counts[keep])), default=0.0)
            rows.append(dict(scene=scene, instance=item["instance_id"],
                             category=item["class"], members=int(own.sum()),
                             best_iou=round(float(best), 4)))
        print(f"[{index}/{len(scenes)}] {scene}", flush=True)

    buckets = Counter()
    for row in rows:
        buckets["hit25" if row["best_iou"] >= 0.25
                else "hit10" if row["best_iou"] >= 0.10 else "none"] += 1
    total = len(rows)
    by_class = defaultdict(Counter)
    for row in rows:
        by_class[row["category"]][buckets_key(row)] += 1
    payload = {"label": args.label, "recovered": total, "buckets": dict(buckets),
               "precision_at_10": round((buckets["hit25"] + buckets["hit10"]) / total, 4) if total else 0.0,
               "by_class": {name: dict(value) for name, value in sorted(by_class.items())},
               "rows": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{args.label}: recovered={total} buckets={dict(buckets)} "
          f"precision@10={payload['precision_at_10']}")
    return 0


def buckets_key(row: dict) -> str:
    if row["best_iou"] >= 0.25:
        return "hit25"
    if row["best_iou"] >= 0.10:
        return "hit10"
    return "none"


if __name__ == "__main__":
    raise SystemExit(main())
