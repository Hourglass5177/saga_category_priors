"""Where did the gaussians of a ground-truth object actually end up?

The oracle said 72% of targets cannot be rebuilt from the noise pool at all. That leaves one
question before any new method: if their gaussians are not in the noise, which instance is
holding them? This tabulates, per target, the share of its gaussians sitting in the noise pool,
in the largest predicted instance, in the second largest, and in the remaining ones.

Ground truth is used for diagnosis only.

    python tools/host_attribution.py --scenes ../scratch/hold_space.json \
        --predictions ../outputs/all70 --output ../outputs/host_hold.json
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
from tools.target_eval import _vertex_instance_classes  # noqa: E402

DEFAULT_ROOT = Path(
    "/mnt/data/3dgs-research/project/cloud-root/autodl-tmp/saga/data/scannet-saga"
)
POINT_CLOUD = "output_models/point_cloud/iteration_30000/scene_point_cloud.ply"
TARGETS = ("cup", "book", "socket", "switch", "phone", "speaker", "lamp", "trash can")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--gt", type=Path,
                        default=Path("/mnt/data/3dgs-research/project/work/scale/outputs/gt"))
    parser.add_argument("--xyz-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--min-support", type=int, default=80)
    parser.add_argument("--only-targets", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from scipy.spatial import cKDTree

    classes = [str(name) for name in load_taxonomy().canonical_classes]
    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
    rows = []
    for scene in scenes:
        source = args.predictions / scene / "output.json"
        gt_path = args.gt / f"{scene}.npz"
        if not source.is_file() or not gt_path.is_file():
            continue
        payload = json.loads(source.read_text())
        labels = np.asarray(payload["point_labels"], dtype=np.int64)
        xyz = load_ply_xyz(args.xyz_root / scene / POINT_CLOUD)
        coords, ground = load_ground_truth_npz(gt_path, scene)
        distance, nearest = cKDTree(coords).query(xyz, k=1, distance_upper_bound=0.05,
                                                  workers=-1)
        mapped = np.isfinite(distance)
        truth = np.full(len(xyz), -1, dtype=np.int64)
        truth[mapped] = ground.instance[np.where(mapped, nearest, 0)[mapped]]
        gt_classes = _vertex_instance_classes(ground.semantic, ground.instance, classes)
        for instance, name in gt_classes.items():
            if name is None or name not in set(classes):
                continue
            if args.only_targets and name not in TARGETS:
                continue
            own = np.flatnonzero(truth == instance)
            if len(own) < args.min_support:
                continue
            holding = labels[own]
            noise = float(np.mean(holding < 0))
            hosts = defaultdict(int)
            for value in holding[holding >= 0].tolist():
                hosts[int(value)] += 1
            ordered = sorted(hosts.items(), key=lambda item: -item[1])
            top_share = ordered[0][1] / len(own) if ordered else 0.0
            second_share = ordered[1][1] / len(own) if len(ordered) > 1 else 0.0
            rest = sum(count for _, count in ordered[2:]) / len(own) if len(ordered) > 2 else 0.0
            rows.append({"scene": scene, "gt": int(instance), "class": name,
                         "support": int(len(own)),
                         "noise": round(noise, 4),
                         "top_host": int(ordered[0][0]) if ordered else -1,
                         "top_share": round(top_share, 4),
                         "second_share": round(second_share, 4),
                         "rest": round(rest, 4)})
        print(f"{scene}: 累计 {len(rows)} 个目标", flush=True)

    per_class = defaultdict(lambda: {"targets": 0, "noise_median": [], "top_median": [],
                                     "single_host": 0})
    for row in rows:
        bucket = per_class[row["class"]]
        bucket["targets"] += 1
        bucket["noise_median"].append(row["noise"])
        bucket["top_median"].append(row["top_share"])
        bucket["single_host"] += int(row["top_share"] >= 0.5)
    summary = {}
    for name, bucket in per_class.items():
        summary[name] = {"targets": bucket["targets"],
                         "noise_median": round(float(np.median(bucket["noise_median"])), 3),
                         "top_host_median": round(float(np.median(bucket["top_median"])), 3),
                         "host_holds_majority": bucket["single_host"]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"targets": len(rows), "per_class": summary,
                                       "rows": rows}, ensure_ascii=False), encoding="utf-8")
    noise_median = round(float(np.median([r["noise"] for r in rows])), 3) if rows else None
    top_median = round(float(np.median([r["top_share"] for r in rows])), 3) if rows else None
    print(json.dumps({"targets": len(rows), "noise_median": noise_median,
                      "top_host_median": top_median,
                      "host_holds_majority": sum(1 for r in rows if r["top_share"] >= 0.5)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
