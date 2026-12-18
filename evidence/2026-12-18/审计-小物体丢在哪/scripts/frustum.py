"""'没有' 桶的小物体：中心落在多少个视角的视锥里（不管遮挡）。用法：python frustum.py <vis json> <gt dir> <cache dir>"""
import json, sys
from collections import Counter
from pathlib import Path
import numpy as np
sys.path.insert(0, ".")
from category_priors.evaluator import load_ground_truth_npz, obb_diagonal
rows = json.load(open(sys.argv[1], encoding="utf-8"))["rows"]
gt_dir, cache_dir = Path(sys.argv[2]), Path(sys.argv[3])
by = {}
for r in rows: by.setdefault(r["scene"], []).append(r)
out = Counter(); per_bucket = {}
for scene, rs in by.items():
    coords, gt = load_ground_truth_npz(gt_dir / f"{scene}.npz", scene)
    d = np.load(cache_dir / f"{scene}.npz"); P = d["proj"]
    small = []
    for iid in np.unique(gt.instance):
        if iid < 0: continue
        m = gt.instance == iid
        if int(gt.semantic[m][0]) < 0 or m.sum() < 100 or obb_diagonal(coords[m]) > 0.886: continue
        small.append(coords[m].mean(0))
    for r, c in zip(rs, small):
        h = np.append(c, 1.0) @ P            # (F, 4)：行向量 × full_proj_transform（与 lift_scene 同约定）
        w = h[:, 3]
        ndc = h[:, :2] / np.maximum(w[:, None], 1e-6)
        n = int(((w > 0.05) & (np.abs(ndc) < 1).all(1)).sum())
        k = "0 个视锥" if n == 0 else ("1–9 个" if n < 10 else "≥10 个")
        per_bucket.setdefault(r["bucket"], Counter())[k] += 1
for b, c in per_bucket.items(): print(b, dict(c))
