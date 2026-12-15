"""归因：为什么先验修边在 ScanNet++ 上涨、在 ScanNet 上不涨。基线 B 开发集，评测同口径的顶点空间。

用法：python attribution.py <预测目录> <真值目录> <saga_root> <场景表> <先验> <min_mapped>
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
from scipy.spatial import cKDTree

from category_priors.evaluator import _all_ground_truth_instances, load_ply_xyz, obb_diagonal
from category_priors.open_vocab_names import SMALL_TARGETS
from category_priors.size_prior import TEACHER_SMALL_CLASSES, PriorTable, robust_extents
from category_priors.taxonomy import load_taxonomy
from tools.tail_ap import load

pred_dir, gt_dir, root, scenes, prior, mm = sys.argv[1:7]
classes = [c.lower() for c in load_taxonomy().canonical_classes]
table = PriorTable(Path(prior), tuple(classes), mode="class", seed=0, gate="range", tau=2.0)
small_cls = set(TEACHER_SMALL_CLASSES) | set(SMALL_TARGETS)
sc = json.load(open(scenes))["scenes"]
G, P, _ = load(Path(gt_dir), Path(pred_dir), Path(root), sc, 0.05, float(mm))
by = {}
for p in P:
    by.setdefault((p.scene_id, p.class_id), []).append(p)


def pca_box(pts):
    c = np.median(pts, 0)
    _, _, ax = np.linalg.svd(pts - pts.mean(0), full_matrices=False)
    return c, ax


R = {k: [] for k in ("n_small_gt", "small_class", "found", "prec", "rec", "infl", "extra_out_gtbox", "extra_out_priorbox",
                     "gt_out_priorbox", "gt_over_prior", "gauss_over_gt", "nn_dist", "best_is_base")}
ex_pts = {"extra": 0, "extra_out_gtbox": 0, "extra_out_priorbox": 0, "gt": 0, "gt_out_priorbox": 0}
for g in G:
    xyz = load_ply_xyz(Path(root) / g.scene_id / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply")
    d, near = cKDTree(xyz).query(g.coords, k=1)
    R["nn_dist"].append(np.median(d))
    gtree = cKDTree(g.coords)
    dg, owner_v = gtree.query(xyz, k=1, distance_upper_bound=0.05)
    for c, name in enumerate(classes):
        for m in _all_ground_truth_instances(g, c):
            if m.sum() < 100 or obb_diagonal(g.coords[m]) > 0.886:
                continue
            R["n_small_gt"].append(1)
            R["small_class"].append(name in small_cls)
            gpts = g.coords[m]
            gext = robust_extents(gpts)
            # 高斯"完美集合"：最近真值顶点落在这个物体上的高斯
            ok = np.isfinite(dg)
            mine = np.zeros(len(xyz), bool)
            mine[ok] = m[owner_v[ok]]
            if mine.sum() >= 10:
                R["gauss_over_gt"].append(np.linalg.norm(robust_extents(xyz[mine])) / max(np.linalg.norm(gext), 1e-6))
            if name in table.table:
                R["gt_over_prior"].append(gext / np.exp(table.table[name][0]))
            best, bp = 0.0, None
            for p in by.get((g.scene_id, c), []):
                i = np.count_nonzero(p.mask & m)
                if i and i / np.count_nonzero(p.mask | m) > best:
                    best, bp = i / np.count_nonzero(p.mask | m), p
            R["found"].append(best >= 0.25)
            if best < 0.25:
                continue
            inter = np.count_nonzero(bp.mask & m)
            R["prec"].append(inter / bp.mask.sum()); R["rec"].append(inter / m.sum())
            R["infl"].append(obb_diagonal(g.coords[bp.mask]) / obb_diagonal(gpts))
            R["best_is_base"].append(bp.score >= 0.3025)
            center, ax = pca_box(gpts)
            lg = (gpts - center) @ ax.T
            extra = bp.mask & ~m
            le = (g.coords[extra] - center) @ ax.T
            out_gt = ~np.all((le >= lg.min(0) - 0.02) & (le <= lg.max(0) + 0.02), axis=1)
            ex_pts["extra"] += extra.sum(); ex_pts["extra_out_gtbox"] += out_gt.sum()
            if name in table.table:
                half = (np.exp(table.table[name][0]) * 1.5 + 0.04) / 2
                ex_pts["extra_out_priorbox"] += (~np.all(np.abs(le) <= half, axis=1)).sum()
                ex_pts["gt"] += m.sum(); ex_pts["gt_out_priorbox"] += (~np.all(np.abs(lg) <= half, axis=1)).sum()

f = np.array(R["found"])
print(f"小物体真值 {len(R['n_small_gt'])} 个；属于小物体类 {np.mean(R['small_class']):.0%}；找到（IoU>=0.25）{f.mean():.0%}")
print(f"真值顶点到最近高斯距离（场景中位）{np.median(R['nn_dist'])*100:.1f} cm")
print(f"同一物体：高斯集合对角线 / 真值网格对角线 中位 {np.median(R['gauss_over_gt']):.2f}")
r = np.array(R["gt_over_prior"])
print(f"真值物体尺寸 / 先验均值（长、中、短）中位 {np.round(np.median(r, 0), 2).tolist()}")
print(f"已找到：精度中位 {np.median(R['prec']):.2f}  召回中位 {np.median(R['rec']):.2f}  预测/真值对角线中位 {np.median(R['infl']):.2f}  "
      f"最佳预测来自老师管线 {np.mean(R['best_is_base']):.0%}")
e = ex_pts
print(f"多余点：在真值盒（+2cm）外 {e['extra_out_gtbox']/max(e['extra'],1):.0%}；在先验盒（以真值定位，1.5 倍+4cm）外 {e['extra_out_priorbox']/max(e['extra'],1):.0%}")
print(f"真值点被先验盒（以真值定位）切掉的比例 {e['gt_out_priorbox']/max(e['gt'],1):.1%}")
