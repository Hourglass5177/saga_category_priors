import json, sys, numpy as np
sys.path.insert(0, ".")
from pathlib import Path
from scipy.spatial import cKDTree
from category_priors.evaluator import _all_ground_truth_instances, obb_diagonal
from tools.tail_ap import load
pred_dir, gt_dir, root, scenes, mm = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], float(sys.argv[5])
gt, pred, _ = load(Path(gt_dir), Path(pred_dir), Path(root), json.load(open(scenes))["scenes"], 0.05, mm)
by = {g.scene_id: g for g in gt}
bins = {"其它物体": 0, "背景<3cm": 0, "背景3-10cm": 0, "背景>10cm": 0}; miss = {"<3cm": 0, "3-10cm": 0, ">10cm": 0}
size_ratio = []
for p in pred:
    g = by[p.scene_id]; best, bm = 0, None
    for m in _all_ground_truth_instances(g, p.class_id):
        i = np.count_nonzero(m & p.mask)
        if i and i / np.count_nonzero(m | p.mask) > best: best, bm = i / np.count_nonzero(m | p.mask), m
    if bm is None or best < 0.25 or obb_diagonal(g.coords[bm]) > 0.886: continue
    size_ratio.append(obb_diagonal(g.coords[p.mask]) / obb_diagonal(g.coords[bm]))
    extra = p.mask & ~bm
    other = extra & (g.instance >= 0) & (g.semantic >= 0)
    bins["其它物体"] += int(other.sum())
    bg = np.nonzero(extra & ~other)[0]
    if len(bg):
        d, _ = cKDTree(g.coords[bm]).query(g.coords[bg])
        bins["背景<3cm"] += int((d < 0.03).sum()); bins["背景3-10cm"] += int(((d >= 0.03) & (d < 0.1)).sum()); bins["背景>10cm"] += int((d >= 0.1).sum())
    ms = np.nonzero(bm & ~p.mask)[0]
    if len(ms):
        d, _ = cKDTree(g.coords[p.mask]).query(g.coords[ms])
        miss["<3cm"] += int((d < 0.03).sum()); miss["3-10cm"] += int(((d >= 0.03) & (d < 0.1)).sum()); miss[">10cm"] += int((d >= 0.1).sum())
t = sum(bins.values()); u = sum(miss.values())
print("多出来的顶点构成:", {k: f"{v/t:.0%}" for k, v in bins.items()}, "共", t)
print("缺失顶点离预测的距离:", {k: f"{v/u:.0%}" for k, v in miss.items()}, "共", u)
r = np.array(size_ratio); print("预测对角线/真值对角线 中位 %.2f，>1.3 的比例 %.0f%%，<0.8 的比例 %.0f%%" % (np.median(r), 100*(r>1.3).mean(), 100*(r<0.8).mean()))
