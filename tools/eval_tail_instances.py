"""Score instance existence in the Gaussian domain, per support bucket.

The official AP is blind to the objects we care about: the ScanNet mesh gives a
socket a handful of vertices, and ``min_region_size=100`` drops it before scoring
(``socket`` has literally zero evaluable GT in the 48 dev scenes). The teacher
asked for a metric aimed at the small objects, so this one works on instances:
map every Gaussian to its nearest ground-truth vertex, then ask whether any
declared instance covers each GT instance.

    python tools/eval_tail_instances.py --predictions merged-category \
        --gt b0-20261029/gt --saga-root <scannet-saga> --scenes configs/baseline/phase1-scenes.json \
        --output tail-instances.json --label A2
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from category_priors.evaluator import load_ground_truth_npz, load_ply_xyz  # noqa: E402
from category_priors.instance_projection import project_declared_instances  # noqa: E402


RADIUS = 0.05
BUCKETS = ((0, 100, "<100"), (100, 500, "100-500"), (500, 1500, "500-1500"),
           (1500, 10**12, ">=1500"))


def bucket(count: int) -> str:
    for low, high, name in BUCKETS:
        if low <= count < high:
            return name
    return BUCKETS[-1][2]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--saga-root", type=Path, required=True)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--label", default="")
    args = parser.parse_args()

    from scipy.spatial import cKDTree

    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
    rows = []
    for index, scene in enumerate(scenes, 1):
        output_path = args.predictions / scene / "output.json"
        if not output_path.is_file():
            continue
        payload = json.loads(output_path.read_text(encoding="utf-8"))
        projection = project_declared_instances(payload["point_labels"], payload["instances"])
        labels = projection.point_labels
        coords, ground = load_ground_truth_npz(args.gt / f"{scene}.npz", scene)
        # The GT npz is already expressed in the reconstruction frame (the
        # alignment is applied when it is built), so the Gaussians need no extra
        # transform here.
        points = load_ply_xyz(args.saga_root / scene /
                              "output_models/point_cloud/iteration_30000/scene_point_cloud.ply")
        tree = cKDTree(coords)
        distance, nearest = tree.query(points, k=1, distance_upper_bound=RADIUS, workers=-1)
        mapped = np.isfinite(distance)
        gaussian_gt = np.zeros(len(points), dtype=np.int64)
        gaussian_gt[mapped] = ground.instance[nearest[mapped]]

        sizes = np.bincount(labels[labels >= 0], minlength=int(labels.max()) + 1) if (labels >= 0).any() else np.zeros(1, np.int64)
        for instance in sorted(set(np.unique(ground.instance)) - {0}):
            own = gaussian_gt == instance
            count = int(own.sum())
            if count < 3:
                continue
            values, counts = np.unique(labels[own], return_counts=True)
            keep = values >= 3
            best, best_id = 0.0, -1
            for value, hit in zip(values[keep], counts[keep]):
                iou = hit / (count + sizes[value] - hit)
                if iou > best:
                    best, best_id = float(iou), int(value)
            class_ids = np.unique(ground.semantic[ground.instance == instance])
            class_ids = class_ids[class_ids >= 0]
            rows.append(dict(scene=scene, instance=int(instance), support=count,
                             bucket=bucket(count), iou=round(best, 4),
                             predicted=best_id,
                             category=int(class_ids[0]) if len(class_ids) else -1))
        print(f"[{index}/{len(scenes)}] {scene}", flush=True)

    taxonomy = json.loads((Path(__file__).resolve().parents[1] /
                           "category_priors/default_taxonomy.json").read_text(encoding="utf-8"))
    canonical = [name.lower() for name in taxonomy["canonical_classes"]]
    for row in rows:
        row["class_name"] = canonical[row["category"]] if 0 <= row["category"] < len(canonical) else None

    def summarise(subset):
        n = len(subset)
        if not n:
            return {"instances": 0}
        return {"instances": n,
                "recall_25": round(sum(1 for r in subset if r["iou"] >= 0.25) / n, 4),
                "recall_50": round(sum(1 for r in subset if r["iou"] >= 0.50) / n, 4),
                "no_instance": round(sum(1 for r in subset if r["iou"] < 0.10) / n, 4)}

    scoped = [r for r in rows if r["class_name"]]
    predicted_ids = set((r["scene"], r["predicted"]) for r in rows if r["predicted"] >= 0)
    report = {"label": args.label, "instances": len(scoped),
              "by_support": {name: summarise([r for r in scoped if r["bucket"] == name])
                             for _, _, name in BUCKETS},
              "all": summarise(scoped), "rows": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{args.label}: {len(scoped)} SAGA20 GT instances")
    for _, _, name in BUCKETS:
        value = report["by_support"][name]
        if value.get("instances"):
            print(f"  {name:9s} n={value['instances']:4d} recall@25={value['recall_25']:.3f} "
                  f"recall@50={value['recall_50']:.3f} no_instance={value['no_instance']:.3f}")
    print(f"  all n={report['all']['instances']} recall@25={report['all']['recall_25']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

