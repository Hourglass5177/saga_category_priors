"""Upper bound: if every residual gaussian of an object were merged, how much of it comes back?

Every previous round scored single residual blocks. That asks the wrong question. A cup split into
rim, body and handle gives three blocks that each look like nothing; merged, they might be a cup.
Before building any assembly machinery, measure whether the material is there at all.

For each ground-truth target on the holdout scenes:

    coverage(any set) = |set ∩ GT| / |GT|      (the merged set never leaves the GT, so IoU == coverage)

and compare the best single block against the union of *all* residual gaussians of that object.

Verdicts:
    unreachable  even the oracle merge stays under 0.25  -> residual noise cannot rebuild it
    assembly     the merge clears 0.25 but no single block does -> association is the bottleneck
    ranking      a single block already clears 0.25 -> sorting/acceptance is the bottleneck

    python tools/oracle_assembly.py --scenes ../scratch/hold_space.json \
        --predictions ../outputs/all70 --output ../outputs/oracle_hold.json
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

from category_priors.evaluator import load_ground_truth_npz, load_ply_xyz  # noqa: E402
from category_priors.taxonomy import load_taxonomy  # noqa: E402
from tools.noise_rescue import ordered_blobs  # noqa: E402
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
    parser.add_argument("--link", type=float, default=0.03)
    parser.add_argument("--min-points", type=int, default=40)
    parser.add_argument("--iou", type=float, default=0.25)
    parser.add_argument("--only-targets", action="store_true",
                        help="restrict to the eight long-tail classes")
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
        labels = np.asarray(json.loads(source.read_text())["point_labels"], dtype=np.int64)
        xyz = load_ply_xyz(args.xyz_root / scene / POINT_CLOUD)
        coords, ground = load_ground_truth_npz(gt_path, scene)
        distance, nearest = cKDTree(coords).query(xyz, k=1, distance_upper_bound=0.05,
                                                  workers=-1)
        mapped = np.isfinite(distance)
        truth = np.full(len(xyz), -1, dtype=np.int64)
        truth[mapped] = ground.instance[np.where(mapped, nearest, 0)[mapped]]
        gt_classes = _vertex_instance_classes(ground.semantic, ground.instance, classes)
        noise = np.flatnonzero(labels < 0)
        blocks = [noise[local] for local in ordered_blobs(xyz[noise], args.link,
                                                          args.min_points)]
        for instance, name in gt_classes.items():
            if name is None or name not in set(classes):
                continue
            if args.only_targets and name not in TARGETS:
                continue
            own = np.flatnonzero(truth == instance)
            if len(own) < 80:
                continue
            residual = own[labels[own] < 0]
            merged = len(residual) / len(own)
            best = 0.0
            for block in blocks:
                shared = int(np.count_nonzero(truth[block] == instance))
                if shared == 0:
                    continue
                purity = shared / len(block)
                if purity < 0.6:
                    continue
                # true IoU against the GT, not coverage: a block that is 60% pure at 25%
                # coverage only reaches IoU 0.214, so comparing coverage to 0.25 overcounts
                iou_block = shared / (len(block) + len(own) - shared)
                best = max(best, iou_block)
            if merged >= args.iou and best < args.iou:
                verdict = "assembly"
            elif best >= args.iou:
                verdict = "ranking"
            else:
                verdict = "unreachable"
            rows.append({"scene": scene, "gt": int(instance), "class": name,
                         "support": int(len(own)), "residual_support": int(len(residual)),
                         "merged_coverage": round(merged, 4),
                         "best_block_coverage": round(best, 4), "verdict": verdict})
        print(f"{scene}: 累计 {len(rows)} 个目标", flush=True)

    counts = {}
    for row in rows:
        counts[row["verdict"]] = counts.get(row["verdict"], 0) + 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"iou": args.iou, "only_targets": args.only_targets,
                                       "counts": counts, "rows": rows},
                                      ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"targets": len(rows), **counts}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
