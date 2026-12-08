"""Picture what the size-prior branch gate removed and kept in one scene.

The prior run (``--size-prior prior``) records every judged other_classes cluster
(class, support, extents, weight, dropped) but not its points. The ``off`` run of the
same features creates the same clusters in the same order (same seed, the gate acts after
clustering), so its ``branch_class_before_merge`` holds the points of every cluster:
clusters are matched by class and creation order.

Output: one PNG with a top view and a side view; scene Gaussians grey, kept small-class
clusters green, gate-dropped clusters red, each labelled with class and extents (cm).

    python tools/vis_size_prior.py --off-trace <t1>/b1/<scene>/stage_trace \
        --prior-trace <prior>/b1-prior/<scene>/stage_trace \
        --ply <scene>/output_models/point_cloud/iteration_30000/scene_point_cloud.ply \
        --output vis_<scene>.png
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


def match_clusters(off_classes: dict[int, str], gate_records: list[dict]) -> list[tuple[int, dict]]:
    """Pair gate records with off-run branch ids by class, in creation order."""
    queues: dict[str, list[int]] = {}
    for branch_id in sorted(off_classes):
        queues.setdefault(off_classes[branch_id].lower(), []).append(branch_id)
    pairs = []
    for record in gate_records:
        queue = queues.get(record["class"], [])
        if queue:
            pairs.append((queue.pop(0), record))
    return pairs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--off-trace", type=Path, required=True, help="stage_trace prefix (no suffix)")
    parser.add_argument("--prior-trace", type=Path, required=True)
    parser.add_argument("--ply", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--title", default="")
    args = parser.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from category_priors.evaluator import load_ply_xyz

    xyz = load_ply_xyz(args.ply)
    off_meta = json.loads(args.off_trace.with_suffix(".json").read_text(encoding="utf-8"))
    branch = np.load(args.off_trace.with_suffix(".npz"))["branch_class_before_merge"]
    prior_meta = json.loads(args.prior_trace.with_suffix(".json").read_text(encoding="utf-8"))
    records = [r for r in prior_meta["size_prior"]["records"] if r["stage"] == "branch_gate"]
    off_classes = {int(k): v for k, v in off_meta["branch_instance_classes"].items()}
    pairs = match_clusters(off_classes, records)

    rng = np.random.default_rng(0)
    background = xyz[rng.choice(len(xyz), size=min(len(xyz), 60000), replace=False)]
    figure, axes = plt.subplots(1, 2, figsize=(16, 8))
    for axis, (i, j, name) in zip(axes, ((0, 1, "top (x-y)"), (0, 2, "side (x-z)"))):
        axis.scatter(background[:, i], background[:, j], s=0.2, c="0.8", linewidths=0)
        for branch_id, record in pairs:
            points = xyz[branch == branch_id]
            if not len(points):
                continue
            colour = "red" if record["dropped"] else "green"
            axis.scatter(points[:, i], points[:, j], s=1.5, c=colour, linewidths=0)
            centre = points.mean(axis=0)
            dims = "x".join(f"{100 * v:.0f}" for v in record["extents_m"])
            axis.annotate(f"{record['class']} {dims}cm w={record['weight']:.2f}",
                          (centre[i], centre[j]), fontsize=7, color=colour)
        axis.set_title(name)
        axis.set_aspect("equal")
    kept = sum(not r["dropped"] for _, r in pairs)
    dropped = sum(r["dropped"] for _, r in pairs)
    figure.suptitle(f"{args.title}  size-prior gate: kept {kept} (green), dropped {dropped} (red)")
    figure.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=110)
    print(json.dumps({"kept": kept, "dropped": dropped, "matched": len(pairs),
                      "records": len(records)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
