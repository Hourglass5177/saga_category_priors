"""Freeze the list of small targets every arm is scored on.

The evaluations kept drifting because the denominator changed: one report counted 121
low-support instances, another 44, and a few of those turned out to be bad annotations
(a "lamp" whose ground-truth region is a patch of blanket, see
``docs/figures/gtcheck_lamp.png``). This tool writes one file, once, that every later
arm reads.

A target is dropped when its three-dimensional extent is more than ``--max-ratio`` times
the class's typical diagonal: that is the signature of a ground-truth region that has
swallowed the surface the object sits on, and no method should be scored on it. Known
bad instances are listed in ``MANUAL_EXCLUSIONS`` with the evidence that condemned them.

    python tools/freeze_targets.py --output configs/tail/targets-audited.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_ROOT = Path(
    "/mnt/data/3dgs-research/project/cloud-root/autodl-tmp/saga/data/scannet-saga"
)
WORK = Path("/mnt/data/3dgs-research/project/work/scale")

# scene:instance -> why it cannot be scored. Keep this list short and evidenced.
MANUAL_EXCLUSIONS = {
    ("scene0648_01", 31): "ground truth is a diffuse patch on bedding/wall, not a lamp "
                          "(docs/figures/gtcheck_lamp.png)",
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=Path, default=WORK / "outputs/target8-71-seeds.json")
    parser.add_argument("--gt", type=Path, default=WORK / "outputs/gt")
    parser.add_argument("--saga-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--priors", type=Path,
                        default=ROOT / "configs/baseline/metric-priors-train-v2.json")
    parser.add_argument("--max-ratio", type=float, default=3.0,
                        help="drop targets whose 3D extent exceeds this many class diagonals")
    parser.add_argument("--min-ratio", type=float, default=0.33,
                        help="flag (but keep) targets smaller than this many class diagonals")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from scipy.spatial import cKDTree

    from category_priors.evaluator import load_ground_truth_npz, load_ply_xyz

    priors = json.loads(args.priors.read_text(encoding="utf-8"))
    names = [str(name).lower() for name in priors["class_names"]]
    diagonal = {}
    for position, name in enumerate(names):
        if priors["valid"][position]:
            diagonal[name] = float(np.linalg.norm(np.exp(priors["log_dimensions_mean"][position])))
    alias = {"socket": "power outlet", "switch": "light switch", "phone": "telephone"}

    seeds = json.loads(args.seeds.read_text(encoding="utf-8"))
    targets = []
    for row in seeds:
        scene, instance, klass = row["scene"], int(row["inst"]), row["cls"]
        entry = {"scene": scene, "instance": instance, "class": klass,
                 "support": int(row.get("support", 0)), "status": "keep", "reason": ""}
        key = (scene, instance)
        if key in MANUAL_EXCLUSIONS:
            entry.update(status="excluded", reason=MANUAL_EXCLUSIONS[key])
            targets.append(entry)
            continue

        gt_path = args.gt / f"{scene}.npz"
        ply = args.saga_root / scene / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply"
        if not (gt_path.is_file() and ply.is_file()):
            entry.update(status="missing", reason="gt or reconstruction not found")
            targets.append(entry)
            continue
        xyz = load_ply_xyz(ply)
        coords, ground = load_ground_truth_npz(gt_path, scene)
        distance, nearest = cKDTree(coords).query(xyz, k=1, distance_upper_bound=0.05, workers=-1)
        mapped = np.isfinite(distance)
        members = mapped & (ground.instance[np.where(mapped, nearest, 0)] == instance)
        if members.sum() < 5:
            entry.update(status="excluded", reason="fewer than 5 Gaussians map to it")
            targets.append(entry)
            continue
        points = xyz[members]
        extent = float(np.linalg.norm(points.max(axis=0) - points.min(axis=0)))
        reference = diagonal.get(alias.get(klass, klass))
        entry["extent_m"] = round(extent, 3)
        if reference is None:
            entry["extent_ratio"] = None
        else:
            ratio = extent / max(reference, 1e-4)
            entry["extent_ratio"] = round(ratio, 2)
            if ratio > args.max_ratio:
                entry.update(status="excluded",
                             reason=f"extent {ratio:.1f}x the class diagonal (annotation swallowed its support)")
            elif ratio < args.min_ratio:
                entry["reason"] = f"extent only {ratio:.2f}x the class diagonal (kept, flagged)"
        targets.append(entry)

    counts = Counter(entry["status"] for entry in targets)
    payload = {
        "source": str(args.seeds),
        "rules": {"max_ratio": args.max_ratio, "min_ratio": args.min_ratio,
                  "manual_exclusions": {f"{s}:{i}": why for (s, i), why in MANUAL_EXCLUSIONS.items()}},
        "counts": dict(counts),
        "classes": dict(Counter(entry["class"] for entry in targets if entry["status"] == "keep")),
        "targets": targets,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"targets": len(targets), **dict(counts),
                      "by_class": payload["classes"]}, ensure_ascii=False))
    for entry in targets:
        if entry["status"] != "keep":
            print(f"  dropped {entry['scene']} #{entry['instance']} {entry['class']}: {entry['reason']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
