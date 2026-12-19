"""按丢失桶补上理想实例，小物体 mAP 能到多少？（只读；配合 small_loss_buckets.py）

对指定桶里的每个小物体真值，追加一个"理想预测"（掩码 = 真值顶点掩码，类别正确，分数 0.01，排在所有
已有预测之后），再算小物体 mAP。另一档把已找到的预测换成真值掩码（= boundary_headroom 的 exact）。

    python tools/formation_headroom.py --buckets lb.json --predictions <B> --gt <gt> --saga-root <root> \
        --scenes s.json --min-mapped 0.80 --output out.json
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
    for name in ("buckets", "predictions", "gt", "saga-root", "scenes", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--min-mapped", type=float, default=0.90)
    args = parser.parse_args()

    from category_priors.evaluation_strata import load_evaluation_strata
    from category_priors.evaluator import (HISTORICAL_10_OVERLAPS, PredictedInstance, _all_ground_truth_instances,
                                           evaluate_instances, obb_diagonal)
    from category_priors.taxonomy import load_taxonomy
    from tools.tail_ap import load

    classes = load_taxonomy().canonical_classes
    names = [c.lower() for c in classes]
    small = load_evaluation_strata(ROOT / "category_priors/evaluation_strata.json").small_diagonal_threshold_m
    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
    gt, pred, _ = load(args.gt, args.predictions, args.saga_root, scenes, 0.05, args.min_mapped)
    gt_by = {g.scene_id: g for g in gt}
    rows = json.loads(args.buckets.read_text(encoding="utf-8"))["rows"]
    by_scene: dict[str, list] = {}
    for r in rows:
        by_scene.setdefault(r["scene"], []).append(r)

    # 每个场景的小物体真值掩码，顺序与 small_loss_buckets.py 相同
    oracle: dict[str, list] = {}
    for scene, rs in by_scene.items():
        g = gt_by[scene]
        masks = []
        for iid in np.unique(g.instance):
            if iid < 0:
                continue
            m = g.instance == iid
            if int(g.semantic[m][0]) < 0 or m.sum() < 100 or obb_diagonal(g.coords[m]) > 0.886:
                continue
            masks.append((m, int(g.semantic[m][0])))
        assert len(masks) == len(rs), scene
        oracle[scene] = [(r["bucket"], m, c) for r, (m, c) in zip(rs, masks)]

    def add(buckets: set[str]) -> list:
        extra, k = [], 10 ** 6
        for scene, items in oracle.items():
            for b, m, c in items:
                if b in buckets:
                    k += 1
                    extra.append(PredictedInstance(scene_id=scene, instance_id=k, class_id=c, score=0.01, mask=m.copy()))
        return extra

    def exact_found(preds: list) -> list:
        out = []
        for p in preds:
            g = gt_by[p.scene_id]
            best, best_mask = 0.0, None
            for mask in _all_ground_truth_instances(g, p.class_id):
                inter = np.count_nonzero(mask & p.mask)
                if inter:
                    iou = inter / np.count_nonzero(mask | p.mask)
                    if iou > best:
                        best, best_mask = iou, mask
            fix = best_mask is not None and best >= 0.25 and obb_diagonal(g.coords[best_mask]) <= small
            out.append(dataclasses.replace(p, mask=best_mask.copy()) if fix else p)
        return out

    malformed = {"合并后丢", "过大", "过小", "错位", "叫错类"}
    exact = exact_found(pred)
    variants = {
        "基线": pred,
        "+合并后丢": pred + add({"合并后丢"}),
        "+过大": pred + add({"过大"}),
        "+过小": pred + add({"过小"}),
        "+错位": pred + add({"错位"}),
        "+全部畸形（合并后丢/过大/过小/错位/叫错类）": pred + add(malformed),
        "已找到换真值掩码": exact,
        "已找到换真值掩码 +全部畸形": exact + add(malformed),
        "+没有（没被任何检测碰到的）": pred + add({"没有"}),
        "全部理想": exact + add(malformed | {"没有"}),
    }
    report = {}
    for name, preds in variants.items():
        r = evaluate_instances(gt, preds, classes, overlaps=HISTORICAL_10_OVERLAPS,
                               min_region_size=100, size_range=(0.0, small))["aggregate"]
        report[name] = {k: v for k, v in r.items() if k.startswith(("historical", "map_0.25", "map_0.50", "map_0.75"))}
        print(f"{name:28s} 小物体 mAP {r['historical_map_50_95'] * 100:6.2f}  AP25 {r['map_0.25'] * 100:6.2f}", flush=True)
    args.output.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
