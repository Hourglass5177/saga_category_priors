"""隐藏高斯（任何视角都没上过渲染表面的高斯）分对了，小物体 mAP 能到多少？（只读）

只改"已找到"的小物体预测（同类真值 IoU >= --found，真值对角线 <= 小物体线）的成员，把成员拆成
上过表面的（来自二维掩码投票）和没上过表面的（合并时按 5 cm 内最近可见高斯扩散来的）两部分：
  去掉隐藏成员      只留上过表面的成员
  隐藏理想          上过表面的照旧 + 隐藏高斯里离这个真值物体最近的（不管现在归谁）
  可见理想          上过表面的高斯换成离真值物体最近的 + 隐藏成员照旧
  理想高斯          全部换成离真值物体最近的高斯（= member_headroom 的同名档，做核对）

    python tools/hidden_headroom.py --predictions <B> --gt <gt> --saga-root <root> --cache <cache-S> \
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
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("predictions", "gt", "saga-root", "cache", "scenes", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--min-mapped", type=float, default=0.80)
    parser.add_argument("--found", type=float, default=0.25)
    args = parser.parse_args()

    from scipy.spatial import cKDTree

    from category_priors.evaluation_strata import load_evaluation_strata
    from category_priors.evaluator import (HISTORICAL_10_OVERLAPS, _all_ground_truth_instances, evaluate_instances,
                                           load_ground_truth_npz, load_ply_xyz, obb_diagonal)
    from category_priors.instance_projection import project_declared_instances
    from category_priors.taxonomy import load_taxonomy
    from tools.tail_ap import load

    classes = load_taxonomy().canonical_classes
    small = load_evaluation_strata(ROOT / "category_priors/evaluation_strata.json").small_diagonal_threshold_m
    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
    keys = ("base", "去掉隐藏成员", "隐藏理想", "可见理想", "理想高斯")
    variants = {k: [] for k in keys}
    all_gt, n_fixed = [], 0
    for scene in scenes:
        gt, pred, _ = load(args.gt, args.predictions, args.saga_root, [scene], 0.05, args.min_mapped)
        g = gt[0]
        all_gt.append(g)
        coords, gtv = load_ground_truth_npz(args.gt / f"{scene}.npz", scene)
        xyz = load_ply_xyz(args.saga_root / scene / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply")
        observed = np.load(args.cache / f"{scene}.npz")["observed"]
        out = json.loads((args.predictions / scene / "output.json").read_text(encoding="utf-8"))
        labels = project_declared_instances(out["point_labels"], out.get("instances", {})).point_labels
        n_g = len(xyz)
        dist, vnear = cKDTree(xyz).query(coords, k=1, distance_upper_bound=0.05, workers=-1)
        vnear = np.where(np.isfinite(dist), vnear, -1)
        gd, gnear = cKDTree(coords).query(xyz, k=1, distance_upper_bound=0.05, workers=-1)
        g_oracle = np.full(n_g, -1)
        ok = np.isfinite(gd)
        g_oracle[ok] = gtv.instance[gnear[ok]]

        def to_vertices(gset: np.ndarray) -> np.ndarray:
            inside = np.zeros(n_g + 1, bool)
            inside[gset] = True
            return inside[vnear]

        for p in pred:
            best, best_mask = 0.0, None
            for mask in _all_ground_truth_instances(g, p.class_id):
                inter = np.count_nonzero(mask & p.mask)
                if inter:
                    iou = inter / np.count_nonzero(mask | p.mask)
                    if iou > best:
                        best, best_mask = iou, mask
            variants["base"].append(p)
            if best_mask is None or best < args.found or obb_diagonal(g.coords[best_mask]) > small:
                for k in keys[1:]:
                    variants[k].append(p)
                continue
            n_fixed += 1
            ids, cnt = np.unique(gtv.instance[best_mask], return_counts=True)
            gt_id = int(ids[np.argmax(cnt)])
            gp = np.nonzero(labels == p.instance_id)[0]
            vis_part, hid_part = gp[observed[gp]], gp[~observed[gp]]
            oracle = np.nonzero(g_oracle == gt_id)[0]
            variants["去掉隐藏成员"].append(dataclasses.replace(p, mask=to_vertices(vis_part)))
            variants["隐藏理想"].append(dataclasses.replace(p, mask=to_vertices(np.concatenate([vis_part, oracle[~observed[oracle]]]))))
            variants["可见理想"].append(dataclasses.replace(p, mask=to_vertices(np.concatenate([oracle[observed[oracle]], hid_part]))))
            variants["理想高斯"].append(dataclasses.replace(p, mask=to_vertices(oracle)))
        print(scene, n_fixed, flush=True)
    report = {"fixed": n_fixed}
    for name, preds in variants.items():
        r = evaluate_instances(all_gt, preds, classes, overlaps=HISTORICAL_10_OVERLAPS,
                               min_region_size=100, size_range=(0.0, small))["aggregate"]
        report[name] = {k: v for k, v in r.items() if k.startswith(("historical", "map_0.25", "map_0.50", "map_0.75"))}
        print(f"{name:10s} 小物体 mAP {r['historical_map_50_95'] * 100:6.2f}  AP50 {r['map_0.50'] * 100:6.2f}", flush=True)
    args.output.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
