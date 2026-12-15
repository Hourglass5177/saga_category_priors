# 修边前后：每个真值物体的最佳同类 IoU 变化，按类别和大小汇总
import json, sys, collections, numpy as np
sys.path.insert(0, ".")
from pathlib import Path
from category_priors.evaluator import _all_ground_truth_instances, obb_diagonal
from category_priors.taxonomy import load_taxonomy
from tools.tail_ap import load
base, new, gt_dir, root, scenes = sys.argv[1:6]
classes = [c.lower() for c in load_taxonomy().canonical_classes]
sc = json.load(open(scenes))["scenes"]
G, P0, _ = load(Path(gt_dir), Path(base), Path(root), sc, 0.05, 0.85)
_, P1, _ = load(Path(gt_dir), Path(new), Path(root), sc, 0.05, 0.85)
def by(P):
    d = collections.defaultdict(list)
    for p in P: d[(p.scene_id, p.class_id)].append(p.mask)
    return d
B0, B1 = by(P0), by(P1)
rows = collections.defaultdict(list)
for g in G:
    for c in range(len(classes)):
        for m in _all_ground_truth_instances(g, c):
            if m.sum() < 100: continue
            small = obb_diagonal(g.coords[m]) <= 0.886
            def best(B):
                b = 0.0
                for pm in B.get((g.scene_id, c), []):
                    i = np.count_nonzero(pm & m)
                    if i: b = max(b, i / np.count_nonzero(pm | m))
                return b
            rows[(small, classes[c])].append((best(B0), best(B1)))
for small in (True, False):
    print("== 小物体" if small else "== 大物体")
    for (s, c), v in sorted(rows.items(), key=lambda kv: -len(kv[1])):
        if s != small: continue
        v = np.array(v); f = v[:, 0] >= 0.25
        if f.sum() == 0: continue
        print(f"  {c:12s} 个数 {len(v):3d} 找到 {f.sum():3d}  IoU 中位 {np.median(v[f,0]):.2f} -> {np.median(v[f,1]):.2f}  变差>0.1: {(v[f,1] < v[f,0]-0.1).sum()}  变好>0.1: {(v[f,1] > v[f,0]+0.1).sum()}")
