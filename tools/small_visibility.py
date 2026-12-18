"""小物体在所用视角里到底被拍到几次？（只读：投影缓存 + 真值；配合 small_loss_buckets.py 的分桶）

对每个小物体真值，取它顶点的最近高斯（5 cm 内，评测同口径），数有多少个视角里其中 >= 30% 的高斯
在渲染表面上可见（投影缓存的逐视角可见集合，即 --lift project 的深度一致判定）。

    python tools/small_visibility.py --buckets lb.json --gt <gt> --saga-root <root> --cache <cache-S> --output out.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("buckets", "gt", "saga-root", "cache", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()

    from scipy.sparse import csr_matrix
    from scipy.spatial import cKDTree

    from category_priors.evaluator import load_ground_truth_npz, load_ply_xyz, obb_diagonal

    report = json.loads(args.buckets.read_text(encoding="utf-8"))
    rows = report["rows"]
    by_scene: dict[str, list] = {}
    for r in rows:
        by_scene.setdefault(r["scene"], []).append(r)
    for scene, rs in by_scene.items():
        coords, gt = load_ground_truth_npz(args.gt / f"{scene}.npz", scene)
        xyz = load_ply_xyz(args.saga_root / scene / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply")
        d = np.load(args.cache / f"{scene}.npz")
        n_f = len(d["frames"])
        vis = csr_matrix((np.ones(len(d["vis_ids"]), np.float32), d["vis_ids"], d["vis_off"]), shape=(n_f, len(xyz)))
        dist, vnear = cKDTree(xyz).query(coords, k=1, distance_upper_bound=0.05, workers=-1)
        ok = np.isfinite(dist)
        small = []
        for iid in np.unique(gt.instance):
            if iid < 0:
                continue
            m = gt.instance == iid
            if int(gt.semantic[m][0]) < 0 or m.sum() < 100 or obb_diagonal(coords[m]) > 0.886:
                continue
            small.append(np.unique(vnear[m & ok]))
        assert len(small) == len(rs), (scene, len(small), len(rs))   # 与分桶同一顺序
        for r, gs in zip(rs, small):
            if len(gs) == 0:
                r["views"] = r["views10"] = 0
                r["max_share"], r["n_gauss"] = 0.0, 0
                continue
            ind = np.zeros(len(xyz), np.float32)
            ind[gs] = 1
            cnt = vis @ ind
            share = cnt / len(gs)
            r["views"] = int((share >= 0.3).sum())
            r["views10"] = int(((share >= 0.1) & (cnt >= 3)).sum())
            r["max_share"] = float(share.max())
            r["n_gauss"] = int(len(gs))
        print(scene, flush=True)
    def level(v):
        return "0 个视角" if v == 0 else ("1–2 个" if v <= 2 else ("3–9 个" if v <= 9 else "≥10 个"))
    table: dict[str, Counter] = {}
    for r in rows:
        table.setdefault(r["bucket"], Counter())[level(r["views"])] += 1
        table.setdefault(r["bucket"] + "（≥10% 且 ≥3 个高斯）", Counter())[level(r.get("views10", 0))] += 1
    levels = ["0 个视角", "1–2 个", "3–9 个", "≥10 个"]
    report["visibility_by_bucket"] = {b: {l: c.get(l, 0) for l in levels} for b, c in table.items()}
    args.output.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report["visibility_by_bucket"], indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
