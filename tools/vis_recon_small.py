"""Side-by-side Gaussians of small GT objects in two (or more) reconstructions (CPU).

One row per small GT object (SAGA20, >= 100 vertices, PCA-OBB diagonal <= 0.886 m), one
column per model. Each panel is the top view (x-y) of a box around the object's GT
vertices (``--margin`` m on every side): Gaussians with opacity > 0.1 as dots (size and
alpha by opacity), the GT vertices as a blue outline, and the support count (opaque
Gaussians within 2 cm of a GT vertex) in the title.

    python tools/vis_recon_small.py --gt <gt>/<scene>.npz --ply r0=<r0.ply> --ply r2=<r2.ply> \
        --output vis.png --title <scene> --max-objects 12
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def load_gaussians(path: Path):
    from plyfile import PlyData

    vertex = PlyData.read(str(path))["vertex"]
    xyz = np.stack([vertex["x"], vertex["y"], vertex["z"]], axis=1).astype(np.float64)
    opacity = 1.0 / (1.0 + np.exp(-np.asarray(vertex["opacity"], dtype=np.float64)))
    return xyz, opacity


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--ply", action="append", required=True, help="label=path")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--title", default="")
    parser.add_argument("--margin", type=float, default=0.10)
    parser.add_argument("--max-objects", type=int, default=12)
    parser.add_argument("--min-vertices", type=int, default=100)
    args = parser.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.spatial import cKDTree

    from category_priors.evaluation_strata import load_evaluation_strata
    from category_priors.evaluator import load_ground_truth_npz
    from category_priors.taxonomy import load_taxonomy
    from tools.recon_small_probe import small_objects

    saga20 = [name.lower() for name in load_taxonomy().canonical_classes]
    small_diag = load_evaluation_strata().small_diagonal_threshold_m
    coords, gt = load_ground_truth_npz(args.gt, args.gt.stem)
    objects = small_objects(coords, gt, saga20, args.min_vertices, small_diag)
    objects = sorted(objects, key=lambda o: (o["class"], int(o["vertices"].sum())))
    objects = objects[: args.max_objects]
    models = []
    for item in args.ply:
        label, path = item.split("=", 1)
        xyz, opacity = load_gaussians(Path(path))
        models.append((label, xyz, opacity, cKDTree(xyz)))

    rows, cols = max(len(objects), 1), len(models)
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.0 * rows), squeeze=False)
    for r, obj in enumerate(objects):
        pts = coords[obj["vertices"]]
        low, high = pts.min(axis=0) - args.margin, pts.max(axis=0) + args.margin
        for c, (label, xyz, opacity, tree) in enumerate(models):
            ax = axes[r][c]
            inside = np.all((xyz >= low) & (xyz <= high), axis=1) & (opacity > 0.1)
            near = tree.query_ball_point(pts, r=0.02)
            support = np.unique(np.concatenate([np.asarray(n, np.int64) for n in near]))
            support = int(np.count_nonzero(opacity[support] > 0.1)) if len(support) else 0
            ax.scatter(xyz[inside, 0], xyz[inside, 1], s=2 + 6 * opacity[inside],
                       c="#444444", alpha=0.6, linewidths=0)
            ax.scatter(pts[:, 0], pts[:, 1], s=0.3, c="#1f77b4", alpha=0.25, linewidths=0)
            ax.set_xlim(low[0], high[0])
            ax.set_ylim(low[1], high[1])
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"{label}: {obj['class']} #{obj['gt_instance']}  support {support}",
                         fontsize=7)
    fig.suptitle(f"{args.title}  grey = Gaussians (opacity > 0.1), blue = GT vertices",
                 fontsize=9)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=130, bbox_inches="tight")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
