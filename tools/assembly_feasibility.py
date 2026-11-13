"""Are the fragments of an oracle-recoverable target even geometrically connected?

The oracle says a quarter of the targets would clear IoU 0.25 if all their residual gaussians were
merged. Every association rule we tried fails to reach them. This checks the simplest possible
explanation: the fragments are too far apart for any geometric link to exist. If so, assembly is
not a modelling problem but an impossibility, and those targets must come from releasing members
held by the wrong host instance.

    python tools/assembly_feasibility.py --scenes ../scratch/hold_space.json \
        --predictions ../outputs/all70 --oracle ../outputs/oracle_hold.json \
        --output ../outputs/feasibility.json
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
from tools.noise_rescue import ordered_blobs  # noqa: E402

DEFAULT_ROOT = Path(
    "/mnt/data/3dgs-research/project/cloud-root/autodl-tmp/saga/data/scannet-saga"
)
POINT_CLOUD = "output_models/point_cloud/iteration_30000/scene_point_cloud.ply"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--oracle", type=Path, required=True)
    parser.add_argument("--gt", type=Path,
                        default=Path("/mnt/data/3dgs-research/project/work/scale/outputs/gt"))
    parser.add_argument("--xyz-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--link", type=float, default=0.03)
    parser.add_argument("--min-points", type=int, default=40)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from scipy.spatial import cKDTree

    wanted = {(row["scene"], row["gt"]): row for row in
              json.loads(args.oracle.read_text(encoding="utf-8"))["rows"]
              if row["verdict"] == "assembly"}
    scenes = sorted({scene for scene, _ in wanted})
    results = []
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
        noise = np.flatnonzero(labels < 0)
        blocks = [noise[local] for local in ordered_blobs(xyz[noise], args.link,
                                                          args.min_points)]
        for block in blocks:
            pass
        for (target_scene, target), row in wanted.items():
            if target_scene != scene:
                continue
            own_blocks = []
            for block in blocks:
                inside = truth[block]
                values = inside[inside > 0]
                if not len(values):
                    continue
                unique, counts = np.unique(values, return_counts=True)
                if int(unique[np.argmax(counts)]) == target and counts.max() / len(block) >= 0.5:
                    own_blocks.append(block)
            if len(own_blocks) < 2:
                continue
            gaps = []
            for i in range(len(own_blocks)):
                for j in range(i + 1, len(own_blocks)):
                    left = xyz[own_blocks[i]]
                    right = xyz[own_blocks[j]]
                    gap = cKDTree(left).query(right, k=1, workers=-1)[0].min()
                    gaps.append(float(gap))
            results.append({"scene": scene, "gt": int(target), "class": row["class"],
                            "blocks": len(own_blocks),
                            "merged_coverage": row["merged_coverage"],
                            "min_gap": round(min(gaps), 4),
                            "gaps": [round(g, 3) for g in sorted(gaps)[:5]]})
        print(f"{scene}: 累计 {len(results)} 个 assembly 层目标", flush=True)

    if results:
        min_gaps = np.asarray([row["min_gap"] for row in results])
        summary = {"targets": len(results),
                   "min_gap_median": round(float(np.median(min_gaps)), 4),
                   "within_0.05": int((min_gaps <= 0.05).sum()),
                   "within_0.10": int((min_gaps <= 0.10).sum()),
                   "within_0.25": int((min_gaps <= 0.25).sum()),
                   "over_0.50": int((min_gaps > 0.50).sum())}
    else:
        summary = {"targets": 0}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({**summary, "rows": results},
                                      ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
