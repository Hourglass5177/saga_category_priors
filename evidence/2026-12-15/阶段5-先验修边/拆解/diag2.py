# 修前 IoU>=0.5、修后 <0.5 的小真值：看匹配预测被剪成了什么样
import json, sys, numpy as np
sys.path.insert(0, ".")
from pathlib import Path
from category_priors.evaluator import _all_ground_truth_instances, obb_diagonal
from category_priors.taxonomy import load_taxonomy
from tools.tail_ap import load
base, new, gt_dir, root, scenes, mm = sys.argv[1:7]
cls = [c.lower() for c in load_taxonomy().canonical_classes]
sc = json.load(open(scenes))["scenes"]
G, P0, _ = load(Path(gt_dir), Path(base), Path(root), sc, 0.05, float(mm))
_, P1, _ = load(Path(gt_dir), Path(new), Path(root), sc, 0.05, float(mm))
idx1 = {(p.scene_id, p.instance_id): p for p in P1}
n = 0
for g in G:
    for c in range(len(cls)):
        for m in _all_ground_truth_instances(g, c):
            if m.sum() < 100 or obb_diagonal(g.coords[m]) > 0.886: continue
            best = None
            for p in P0:
                if p.scene_id != g.scene_id or p.class_id != c: continue
                i = np.count_nonzero(p.mask & m)
                if i and (best is None or i / np.count_nonzero(p.mask | m) > best[0]): best = (i / np.count_nonzero(p.mask | m), p)
            if best is None or best[0] < 0.5: continue
            p0 = best[1]; p1 = idx1.get((p0.scene_id, p0.instance_id))
            m1 = p1.mask if p1 is not None else np.zeros_like(m)
            iou1 = np.count_nonzero(m1 & m) / max(np.count_nonzero(m1 | m), 1)
            if iou1 >= 0.5: continue
            n += 1
            print(f"{g.scene_id} {cls[c]:10s} 分数 {p0.score:.3f} 真值对角线 {obb_diagonal(g.coords[m]):.2f} 预测对角线 {obb_diagonal(g.coords[p0.mask]):.2f}->{obb_diagonal(g.coords[m1]) if m1.sum()>3 else 0:.2f} "
                  f"IoU {best[0]:.2f}->{iou1:.2f} 顶点 {p0.mask.sum()}->{m1.sum()} 召回 {np.count_nonzero(p0.mask&m)/m.sum():.2f}->{np.count_nonzero(m1&m)/m.sum():.2f}")
print("共", n)
