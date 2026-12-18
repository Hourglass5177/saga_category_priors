"""高斯表示 + 评测映射本身的上限：每个高斯取最近真值顶点的实例（理想高斯标签），
再按评测同口径（顶点取 5 cm 内最近高斯）映射回顶点，量每个小物体的顶点 IoU。
用法：python oracle_iou.py <真值目录> <saga_root> <场景表>"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, ".")
from scipy.spatial import cKDTree
from category_priors.evaluator import load_ground_truth_npz, load_ply_xyz, obb_diagonal

gt_dir, root, scenes = Path(sys.argv[1]), Path(sys.argv[2]), json.load(open(sys.argv[3]))["scenes"]
ious, sizes, ngs = [], [], []
for s in scenes:
    coords, gt = load_ground_truth_npz(gt_dir / f"{s}.npz", s)
    xyz = load_ply_xyz(root / s / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply")
    d, j = cKDTree(coords).query(xyz, k=1, distance_upper_bound=0.05, workers=-1)
    glab = np.full(len(xyz), -1); ok = np.isfinite(d); glab[ok] = gt.instance[j[ok]]
    d2, k = cKDTree(xyz).query(coords, k=1, distance_upper_bound=0.05, workers=-1)
    vlab = np.full(len(coords), -1); ok2 = np.isfinite(d2); vlab[ok2] = glab[k[ok2]]
    for iid in np.unique(gt.instance):
        if iid < 0 or gt.semantic[gt.instance == iid][0] < 0: continue
        m = gt.instance == iid
        if m.sum() < 100: continue
        diag = obb_diagonal(coords[m])
        if diag > 0.886: continue
        p = vlab == iid
        ious.append((m & p).sum() / (m | p).sum()); sizes.append(diag)
        ngs.append(int((glab == iid).sum()))
ious, sizes, ngs = map(np.array, (ious, sizes, ngs))
print(f"小物体 {len(ious)} 个；理想高斯标签映射回顶点的 IoU：中位 {np.median(ious):.3f}，"
      f"≥0.5 {np.mean(ious >= 0.5):.0%}，≥0.75 {np.mean(ious >= 0.75):.0%}，≥0.9 {np.mean(ious >= 0.9):.0%}")
print(f"每个小物体的高斯数：中位 {np.median(ngs):.0f}，<20 个的占 {np.mean(ngs < 20):.0%}")
for lo, hi in ((0, 0.2), (0.2, 0.4), (0.4, 0.886)):
    sel = (sizes > lo) & (sizes <= hi)
    if sel.any(): print(f"  对角线 {lo}–{hi} m：{sel.sum()} 个，IoU 中位 {np.median(ious[sel]):.3f}，高斯数中位 {np.median(ngs[sel]):.0f}")
