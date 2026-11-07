"""Write a GT instance-labelled JSON so the renderer can draw ground truth next to a prediction.

``tools/render_instances.py`` colours whatever ``point_labels`` it is given; giving it the
ground truth produces the reference image the prediction is compared against. The GT lives
on mesh vertices, so the Gaussians inherit it through the same 5 cm nearest-vertex rule the
evaluator uses -- the picture and the number then describe the same object.

    python tools/export_gt_labels.py --scene scene0100_00 --gt outputs/gt \
        --saga-root <scannet-saga> --output outputs/views_gt/scene0100_00_gt.json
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--saga-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--radius", type=float, default=0.05)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from scipy.spatial import cKDTree

    from category_priors.evaluator import load_ground_truth_npz, load_ply_xyz

    root = args.saga_root / args.scene
    xyz = load_ply_xyz(root / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply")
    coords, ground = load_ground_truth_npz(args.gt / f"{args.scene}.npz", args.scene)
    distance, nearest = cKDTree(coords).query(xyz, k=1, distance_upper_bound=args.radius, workers=-1)
    mapped = np.isfinite(distance)
    labels = np.full(len(xyz), -1, dtype=np.int64)
    labels[mapped] = ground.instance[np.where(mapped, nearest, 0)[mapped]]

    payload = {
        "scene": args.scene,
        "source": "ground truth mapped onto Gaussians",
        "point_labels": labels.tolist(),
        "instances": {str(int(value)): {} for value in np.unique(labels) if value > 0},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload), encoding="utf-8")
    print(f"{args.scene}: {int(mapped.sum())}/{len(xyz)} 高斯映射到真值，"
          f"{len(payload['instances'])} 个实例 -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
