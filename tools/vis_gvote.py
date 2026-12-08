"""Picture the 2D-vote candidates of one scene and what the class size prior did to them.

Top view (x-y) of the scene Gaussians (grey); candidates kept by the size-prior gate in
green, candidates the gate dropped in red (both from a ``tools/gvote_components.py
--write-candidates`` file); with ``--gt`` the small ground-truth objects (SAGA20, vertex
box diagonal <= 0.886 m) as blue boxes with their class. Kept candidates are labelled
with class and extents in cm.

    python tools/vis_gvote.py --candidates <cand-prior>/<scene>.npz --ply <scene>.ply \
        --gt <gt>/<scene>.npz --output vis_<scene>.png --title "<scene>"
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--ply", type=Path, required=True)
    parser.add_argument("--gt", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--title", default="")
    parser.add_argument("--small-diag", type=float, default=0.886)
    args = parser.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    from category_priors.evaluator import load_ply_xyz
    from category_priors.gvote import load_candidates
    from category_priors.size_prior import robust_extents

    xyz = load_ply_xyz(args.ply)
    candidates = load_candidates(args.candidates)
    rng = np.random.default_rng(0)
    sample = xyz[rng.choice(len(xyz), size=min(len(xyz), 60000), replace=False)]
    fig, ax = plt.subplots(figsize=(11, 11))
    ax.scatter(sample[:, 0], sample[:, 1], s=0.2, c="#bbbbbb", linewidths=0)
    kept = [c for c in candidates if c["prior_keep"]]
    dropped = [c for c in candidates if not c["prior_keep"]]
    for cand in dropped:
        pts = xyz[cand["members"]]
        ax.scatter(pts[:, 0], pts[:, 1], s=0.6, c="#d62728", linewidths=0, alpha=0.5)
    for cand in kept:
        pts = xyz[cand["members"]]
        ax.scatter(pts[:, 0], pts[:, 1], s=1.5, c="#2ca02c", linewidths=0)
        ext = robust_extents(pts.astype(np.float64)) * 100
        centre = pts.mean(axis=0)
        ax.annotate(f"{cand['class']} {ext[0]:.0f}x{ext[1]:.0f}x{ext[2]:.0f}",
                    (centre[0], centre[1]), fontsize=6, color="#1a6b1a")
    if args.gt is not None and args.gt.is_file():
        from category_priors.evaluator import load_ground_truth_npz
        from category_priors.taxonomy import load_taxonomy
        from tools.target_eval import _vertex_instance_classes

        coords, ground = load_ground_truth_npz(args.gt)
        names = [str(n) for n in load_taxonomy().canonical_classes]
        classes = _vertex_instance_classes(ground.semantic, ground.instance, names)
        for instance, name in classes.items():
            if name is None:
                continue
            pts = coords[ground.instance == instance]
            if len(pts) < 100:
                continue
            low, high = pts.min(axis=0), pts.max(axis=0)
            if np.linalg.norm(high - low) > args.small_diag:
                continue
            ax.add_patch(Rectangle((low[0], low[1]), high[0] - low[0], high[1] - low[1],
                                   fill=False, edgecolor="#1f77b4", linewidth=1.0))
            ax.annotate(name, (low[0], high[1]), fontsize=6, color="#1f77b4")
    ax.set_aspect("equal")
    ax.set_title(f"{args.title}  kept {len(kept)} (green) / dropped {len(dropped)} (red); "
                 "blue = small GT")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=150, bbox_inches="tight")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
