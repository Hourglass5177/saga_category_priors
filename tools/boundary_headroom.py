"""How much small-object AP is lost on boundaries rather than on finding objects?

For every prediction whose best same-class GT is a small object found at IoU >= --found,
its vertex mask is replaced by an ideal one, then small AP is recomputed:

* trim: prediction AND GT (only the extra points removed: what a size prior could cut);
* fill: prediction OR GT (only the missing points added);
* exact: the GT mask.

    python tools/boundary_headroom.py --predictions <dir> --gt <gt> --saga-root <root> \
        --scenes dev.json [--min-mapped 0.85] --output out.json
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--saga-root", type=Path, required=True)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--min-mapped", type=float, default=0.90)
    parser.add_argument("--found", type=float, default=0.25)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from category_priors.evaluation_strata import load_evaluation_strata
    from category_priors.evaluator import (HISTORICAL_10_OVERLAPS, _all_ground_truth_instances,
                                           evaluate_instances, obb_diagonal)
    from category_priors.taxonomy import load_taxonomy
    from tools.tail_ap import load

    classes = load_taxonomy().canonical_classes
    small = load_evaluation_strata(ROOT / "category_priors/evaluation_strata.json").small_diagonal_threshold_m
    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
    gt, pred, _ = load(args.gt, args.predictions, args.saga_root, scenes, 0.05, args.min_mapped)
    gt_by = {g.scene_id: g for g in gt}
    variants = {"base": [], "trim": [], "fill": [], "exact": []}
    stats = []
    for p in pred:
        g = gt_by[p.scene_id]
        best, best_mask = 0.0, None
        for mask in _all_ground_truth_instances(g, p.class_id):
            inter = np.count_nonzero(mask & p.mask)
            if inter:
                iou = inter / np.count_nonzero(mask | p.mask)
                if iou > best:
                    best, best_mask = iou, mask
        fix = best_mask is not None and best >= args.found and obb_diagonal(g.coords[best_mask]) <= small
        variants["base"].append(p)
        if not fix:
            for k in ("trim", "fill", "exact"):
                variants[k].append(p)
            continue
        inter = np.count_nonzero(best_mask & p.mask)
        stats.append({"iou": best, "precision": inter / np.count_nonzero(p.mask),
                      "recall": inter / np.count_nonzero(best_mask)})
        variants["trim"].append(dataclasses.replace(p, mask=p.mask & best_mask))
        variants["fill"].append(dataclasses.replace(p, mask=p.mask | best_mask))
        variants["exact"].append(dataclasses.replace(p, mask=best_mask.copy()))
    report = {"predictions": str(args.predictions), "found_iou": args.found, "fixed": len(stats)}
    if stats:
        report["fixed_median"] = {k: float(np.median([s[k] for s in stats])) for k in ("iou", "precision", "recall")}
    for name, preds in variants.items():
        r = evaluate_instances(gt, preds, classes, overlaps=HISTORICAL_10_OVERLAPS,
                               min_region_size=100, size_range=(0.0, small))["aggregate"]
        report[name] = {k: v for k, v in r.items() if k.startswith(("historical", "map_0.25", "map_0.50", "map_0.75"))}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
