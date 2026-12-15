# 修边前后：哪些预测从"大"变成"小"（进入小物体分层），它们是真是假、分数多高
import json, sys, numpy as np
sys.path.insert(0, ".")
from pathlib import Path
from category_priors.evaluator import _all_ground_truth_instances, obb_diagonal
from tools.tail_ap import load
base, new, gt_dir, root, scenes, mm = sys.argv[1:7]
sc = json.load(open(scenes))["scenes"]
G, P0, _ = load(Path(gt_dir), Path(base), Path(root), sc, 0.05, float(mm))
_, P1, _ = load(Path(gt_dir), Path(new), Path(root), sc, 0.05, float(mm))
gb = {g.scene_id: g for g in G}
p1 = {(p.scene_id, p.instance_id): p for p in P1}
def size(p): 
    m = p.mask; return obb_diagonal(gb[p.scene_id].coords[m]) if m.sum() > 3 else 0.0
def best(p):
    b = 0.0
    for m in _all_ground_truth_instances(gb[p.scene_id], p.class_id):
        i = np.count_nonzero(m & p.mask)
        if i: b = max(b, i / np.count_nonzero(m | p.mask))
    return b
entered, stayed = [], 0
for p in P0:
    q = p1.get((p.scene_id, p.instance_id))
    if q is None: continue
    s0, s1 = size(p), size(q)
    if s0 > 0.886 and s1 <= 0.886: entered.append((p.score, best(q), s0, s1))
    elif s0 <= 0.886: stayed += 1
e = np.array(entered) if entered else np.zeros((0, 4))
print(f"原本就小的预测 {stayed} 个；被剪后新进入小物体分层的 {len(e)} 个")
if len(e):
    hi = e[:, 0] >= 0.303
    print(f"  其中老师管线实例（分数>=0.303）{hi.sum()} 个，与同类真值 IoU>=0.25 的只有 {(e[hi,1]>=0.25).sum()} 个")
    print(f"  检测补充实例 {(~hi).sum()} 个，与同类真值 IoU>=0.25 的 {(e[~hi,1]>=0.25).sum()} 个")
    print("  新进入者原尺寸中位 %.2f m -> 剪后 %.2f m" % (np.median(e[:, 2]), np.median(e[:, 3])))
