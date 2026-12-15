"""How much small-object AP is lost on boundaries rather than on finding objects?

For every prediction whose best same-class GT is a small object found at IoU >= --found,
its vertex mask is replaced by an ideal one, then small AP is recomputed:

* trim: prediction AND GT (only the extra points removed: what a size prior could cut);
* fill: prediction OR GT (only the missing points added);
* exact: the GT mask.

With --prior, box cuts split the cut into "where" and "how big": the prior box placed by the
densest window (what tools/prior_refine.py does) or at the GT centre / axes, with the correct,
shuffled or class-agnostic prior size, and the GT's own extent as the reference.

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
    parser.add_argument("--prior", type=Path, default=None, help="给了就加上先验盒变体（拆解定位与尺寸）")
    parser.add_argument("--tau", type=float, default=1.5)
    parser.add_argument("--margin", type=float, default=0.02)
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
    boxes = {}
    if args.prior is not None:
        from category_priors.size_prior import PriorTable
        from tools.prior_refine import densest_window, frame

        names = tuple(c.lower() for c in classes)
        tables = {m: PriorTable(args.prior, names, mode=m, seed=0, gate="range", tau=2.0) for m in ("class", "shuffle", "agnostic")}
        boxes = {"先验盒·最密定位": ("class", "dense"), "先验盒·真值定位": ("class", "gt"),
                 "打乱盒·真值定位": ("shuffle", "gt"), "类无关盒·真值定位": ("agnostic", "gt"), "真值盒·真值定位": (None, "gt"),
                 "真值尺寸·最密定位": ("gtsize", "dense"), "先验0.6倍·最密定位": ("class0.6", "dense")}
        for k in boxes:
            variants[k] = []

    def box_cut(p, gt_mask, coords, mode, where):
        pts = coords[p.mask]
        name = classes[p.class_id].lower()
        if where == "gt":
            gpts = coords[gt_mask]
            center = np.median(gpts, axis=0)
            _, _, axes = np.linalg.svd(gpts - gpts.mean(axis=0), full_matrices=False)
        else:
            center, axes = frame(pts)
        local = (pts - center) @ axes.T
        if mode is None:                                    # 真值自己的范围
            g = (coords[gt_mask] - center) @ axes.T
            bounds = np.stack([g.min(0), g.max(0)], 1)
            keep = np.all((local >= bounds[:, 0] - args.margin) & (local <= bounds[:, 1] + args.margin), axis=1)
        else:
            if mode == "gtsize":                                # 真值自己的尺寸，位置交给最密窗口
                g = (coords[gt_mask] - center) @ axes.T
                dims = np.sort(g.max(0) - g.min(0))[::-1] + 2 * args.margin
            else:
                t = tables["class" if mode == "class0.6" else mode]
                if name not in t.table:
                    return p.mask
                dims = np.exp(t.table[name][0]) * args.tau * (0.6 if mode == "class0.6" else 1.0) + 2 * args.margin
            keep = np.ones(len(pts), bool)
            for k in range(3):
                lo, hi = densest_window(local[keep, k], float(dims[k])) if where == "dense" else (-dims[k] / 2, dims[k] / 2)
                keep &= (local[:, k] >= lo) & (local[:, k] <= hi)
        out = np.zeros_like(p.mask)
        out[np.nonzero(p.mask)[0][keep]] = True
        return out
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
            for k in variants:
                if k != "base":
                    variants[k].append(p)
            continue
        for k, (mode, where) in boxes.items():
            variants[k].append(dataclasses.replace(p, mask=box_cut(p, best_mask, g.coords, mode, where)))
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
