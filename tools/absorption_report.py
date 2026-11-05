"""Where do the tail instances go: absorbed by a large instance, or left free?

The probe showed that a second clustering pass on the leftover points cannot
recover the low-support objects, because they are not leftovers at all. This tool
measures that directly over the whole development set: for every ground-truth
instance it reports how much of it ends up inside a single predicted instance
(absorption) and how much stays background (free).

    python tools/absorption_report.py --predictions outputs/full/a0 \
        --gt outputs/gt --saga-root ... --scenes configs/baseline/phase1-scenes.json \
        --max-support 1500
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
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--saga-root", type=Path, required=True)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--max-support", type=int, default=1500)
    parser.add_argument("--radius", type=float, default=0.05)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    from scipy.spatial import cKDTree

    from category_priors.evaluator import load_ground_truth_npz, load_ply_xyz

    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
    rows = []
    for scene in scenes:
        prediction = args.predictions / scene / "output.json"
        gt_path = args.gt / f"{scene}.npz"
        ply = args.saga_root / scene / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply"
        if not (prediction.is_file() and gt_path.is_file() and ply.is_file()):
            continue
        xyz = load_ply_xyz(ply)
        coords, ground = load_ground_truth_npz(gt_path, scene)
        distance, nearest = cKDTree(coords).query(xyz, k=1, distance_upper_bound=args.radius,
                                                   workers=-1)
        mapped = np.isfinite(distance)
        truth = np.zeros(len(xyz), dtype=np.int64)
        truth[mapped] = ground.instance[nearest[mapped]]
        payload = json.loads(prediction.read_text(encoding="utf-8"))
        labels = np.asarray(payload["point_labels"])
        classes = {int(key): value.get("class", "?") for key, value in payload["instances"].items()}
        support = np.bincount(truth[truth > 0], minlength=int(truth.max()) + 1)
        for instance in sorted(int(v) for v in np.unique(truth) if v > 0):
            size = int(support[instance])
            if size > args.max_support:
                continue
            own = truth == instance
            total = int(own.sum())
            free = int((labels[own] < 0).sum())
            values, counts = np.unique(labels[own][labels[own] >= 0], return_counts=True)
            host, hosted = (-1, 0)
            if len(values):
                best = int(np.argmax(counts))
                host, hosted = int(values[best]), int(counts[best])
            rows.append({"scene": scene, "instance": instance, "support": size,
                         "absorbed": round(hosted / total, 3) if total else 0.0,
                         "free": round(free / total, 3) if total else 0.0,
                         "host": host, "host_class": classes.get(host, "-"),
                         "host_size": int((labels == host).sum()) if host >= 0 else 0})

    absorbed = [row for row in rows if row["absorbed"] >= 0.8]
    mostly_free = [row for row in rows if row["free"] >= 0.5]
    mixed = [row for row in rows if row["absorbed"] < 0.8 and row["free"] < 0.5]
    summary = {
        "instances": len(rows),
        "absorbed_ge_80pct": len(absorbed),
        "free_ge_50pct": len(mostly_free),
        "mixed": len(mixed),
        "mean_absorbed": round(float(np.mean([row["absorbed"] for row in rows])), 3) if rows else 0.0,
        "host_classes": {name: sum(1 for row in absorbed if row["host_class"] == name)
                         for name in sorted({row["host_class"] for row in absorbed})},
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({"summary": summary, "rows": rows},
                                          ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
