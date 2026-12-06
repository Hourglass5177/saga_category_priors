#!/usr/bin/env python3
"""One protocol entry point for overall / small / tail / head / large ScanNet AP.

Primary small-object number (agreed 2026-12-06): ``small`` = COCO-style AP_small on the
full GT, objects whose PCA box diagonal is <= the frozen threshold in
``evaluation_strata.json`` (0.886 m), with point-level precision/recall. ``not_small`` is
the complementary guardrail. ``teacher_classes`` lists the overall per-class AP and
prediction counts of the teacher's ``other_classes`` that exist in SAGA20 (class axis).

This intentionally does not invent a new AP.  It delegates the prediction/GT
projection and ScanNet matching to ``category_priors.evaluator`` through
``tools/tail_ap.py``, and only builds the strata-specific GT copies with
``tools/make_tail_gt.py``.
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

from category_priors.evaluation_strata import load_evaluation_strata  # noqa: E402
from category_priors.taxonomy import load_taxonomy  # noqa: E402
from tools.make_tail_gt import build as build_stratum_gt  # noqa: E402
from tools.tail_ap import score as ap_score  # noqa: E402

# teacher other_classes (postprocess.DEFAULT_OTHER_CLASSES) that exist in SAGA20
TEACHER_SMALL_CLASSES = ("book", "cup", "phone", "socket", "switch")


def _tail_ids(strata_path: Path) -> set[int]:
    strata = load_evaluation_strata(strata_path)
    taxonomy = load_taxonomy()
    canonical = [name.lower() for name in taxonomy.canonical_classes]
    missing = [name for name in strata.tail_classes if name.lower() not in canonical]
    if missing:
        raise SystemExit(f"tail classes not in taxonomy: {missing}")
    return {canonical.index(name.lower()) for name in strata.tail_classes}


def build_strata(gt: Path, saga_root: Path, scenes: Path, output: Path,
                 strata_path: Path, radius: float) -> dict[str, Path]:
    """Build tail/head/large GT copies once and return their roots."""
    scene_list = json.loads(scenes.read_text(encoding="utf-8"))["scenes"]
    tails = _tail_ids(strata_path)
    modes = {
        "tail": ("class", 0),
        "head": ("class-head", 0),
        "large": ("support-large", 5000),
    }
    roots: dict[str, Path] = {}
    for name, (mode, support) in modes.items():
        destination = output / name
        destination.mkdir(parents=True, exist_ok=True)
        manifest_path = destination / "manifest.json"
        if manifest_path.is_file():
            roots[name] = destination
            continue
        records = []
        for scene in scene_list:
            gt_path = gt / f"{scene}.npz"
            ply = saga_root / scene / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply"
            if not (gt_path.is_file() and ply.is_file()):
                continue
            arrays, record = build_stratum_gt(
                scene, gt_path, ply, mode=mode, support=support,
                tail_ids=tails, radius=radius,
            )
            np.savez_compressed(destination / f"{scene}.npz", **arrays)
            records.append(record)
        manifest_path.write_text(json.dumps({
            "mode": mode, "support": support, "scenes": records,
            "kept_instances": sum(len(row["kept"]) for row in records),
            "dropped_instances": sum(len(row["dropped"]) for row in records),
        }, ensure_ascii=False, indent=1), encoding="utf-8")
        roots[name] = destination
    return roots


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--saga-root", type=Path, required=True)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--profile", choices=("historical10", "official9"), default="historical10")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--strata-root", type=Path, default=None)
    parser.add_argument("--strata", type=Path,
                        default=ROOT / "category_priors/evaluation_strata.json")
    parser.add_argument("--radius", type=float, default=0.05)
    parser.add_argument("--min-region-size", type=int, default=100)
    parser.add_argument("--bootstrap", type=int, default=0)
    parser.add_argument("--skip-strata", action="store_true")
    parser.add_argument("--min-mapped", type=float, default=0.90,
                        help="share of GT vertices with a Gaussian within --radius required "
                             "per scene (ScanNet++: 0.85; the laser mesh can extend beyond "
                             "the 120 captured frames)")
    args = parser.parse_args()

    report: dict = {
        "predictions": str(args.predictions),
        "profile": args.profile,
        "gt": str(args.gt),
        "scenes": str(args.scenes),
        "radius_m": args.radius,
        "min_region_size": args.min_region_size,
        "protocol": "ScanNet200-SAGA20",
        "official_server_result": False,
    }
    report["overall"] = ap_score(
        args.gt, args.predictions, args.saga_root,
        json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"],
        args.profile, args.radius, args.min_region_size, args.bootstrap,
        min_mapped=args.min_mapped,
    )
    small_diag = load_evaluation_strata(args.strata).small_diagonal_threshold_m
    scene_list = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
    report["small"] = ap_score(args.gt, args.predictions, args.saga_root, scene_list,
                               args.profile, args.radius, args.min_region_size,
                               args.bootstrap, size_range=(0.0, small_diag), min_mapped=args.min_mapped)
    report["not_small"] = ap_score(args.gt, args.predictions, args.saga_root, scene_list,
                                   args.profile, args.radius, args.min_region_size,
                                   args.bootstrap, size_range=(small_diag, float("inf")),
                                   min_mapped=args.min_mapped)
    report["teacher_classes"] = {
        name: {key: report["overall"]["per_class"][name].get(key)
               for key in ("ap_0.25", "ap_0.50", "gt_instances", "pred_instances")}
        for name in TEACHER_SMALL_CLASSES if name in report["overall"]["per_class"]
    }
    if not args.skip_strata:
        strata_root = args.strata_root or (args.output.parent / "strata_gt")
        roots = build_strata(args.gt, args.saga_root, args.scenes,
                             strata_root, args.strata, args.radius)
        for name, root in roots.items():
            report[name] = ap_score(
                root, args.predictions, args.saga_root,
                json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"],
                args.profile, args.radius, args.min_region_size, args.bootstrap,
                min_mapped=args.min_mapped,
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    summary = {}
    for key in ("overall", "small", "not_small", "tail", "head", "large"):
        block = report.get(key)
        if isinstance(block, dict):
            summary[key] = {
                "value": block["value"],
                "ap50": block["ap50"],
                "ap25": block["ap25"],
                "gt": block["gt_instances_counted"],
                "scenes": block["scenes_used"],
                "missing": block["scenes_missing"],
                "ci": block.get("bootstrap"),
            }
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
