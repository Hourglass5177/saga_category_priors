"""小物体丢在哪一步？（只读：投影缓存 + 已有预测 + 真值）

每个小物体真值（SAGA20 类、>= 100 顶点、PCA 包围盒对角线 <= 0.886 m）按下面顺序归到一个桶：

  已找到      最终预测里有同类实例，顶点 IoU >= 0.25
  合并后丢    合并前的检测实例（投票比例 >= 0.5）有同类 IoU >= 0.25，最终预测里没有（分流、归属竞争、保护大实例）
  过大        同类检测实例碰到了它但 IoU < 0.25，且最佳那个比真值大 2 倍以上（渗出、和邻居粘连）
  过小        同上，最佳那个不到真值的一半（碎片）
  错位        同上，大小相近但重叠不够
  叫错类      没有同类检测实例碰到它，但有别类检测实例 IoU >= 0.25
  没有        检测实例都没碰到（二维没检出，或没投上去）

"碰到" = 顶点交集 > 0。高斯集合按评测同口径变成顶点掩码（顶点取 5 cm 内最近高斯）。

    python tools/small_loss_buckets.py --predictions <B> --gt <gt> --saga-root <root> --cache <cache-S> \
        --scenes s.json --output out.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("predictions", "gt", "saga-root", "cache", "scenes", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--overlap", type=float, default=0.3)
    args = parser.parse_args()

    from scipy.sparse import csr_matrix
    from scipy.spatial import cKDTree

    from category_priors.evaluator import load_ground_truth_npz, load_ply_xyz, obb_diagonal
    from category_priors.instance_projection import project_declared_instances
    from category_priors.taxonomy import load_taxonomy
    from tools.detect_first_3d import instance_candidates

    names = [c.lower() for c in load_taxonomy().canonical_classes]
    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
    ns = SimpleNamespace(group="link", link="overlap", overlap=args.overlap, size_prior=None, prior_tau=2.0)
    rows = []
    for scene in scenes:
        coords, gt = load_ground_truth_npz(args.gt / f"{scene}.npz", scene)
        xyz = load_ply_xyz(args.saga_root / scene / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply")
        d = np.load(args.cache / f"{scene}.npz")
        n_g, n_v = len(xyz), len(coords)
        dist, vnear = cKDTree(xyz).query(coords, k=1, distance_upper_bound=0.05, workers=-1)
        ok = np.isfinite(dist)
        vnear = np.where(ok, vnear, 0)

        def to_vertex_matrix(sets: list[np.ndarray]) -> csr_matrix:
            """实例 × 顶点（0/1）：顶点的最近高斯在实例里。"""
            if not sets:
                return csr_matrix((0, n_v))
            lens = np.array([len(s) for s in sets])
            m = csr_matrix((np.ones(lens.sum(), np.float32), np.concatenate(sets), np.r_[0, np.cumsum(lens)]),
                           shape=(len(sets), n_g))
            v = m[:, vnear].tocsr()
            v = v.multiply(ok[None, :].astype(np.float32)).tocsr()
            v.eliminate_zeros()
            return v

        out = json.loads((args.predictions / scene / "output.json").read_text(encoding="utf-8"))
        insts = out.get("instances", {})
        glab = project_declared_instances(out["point_labels"], insts).point_labels
        final_ids = [int(k) for k, v in insts.items()
                     if int(k) >= 0 and str(v.get("class", "")).lower() in names]
        final_cls = np.array([names.index(str(insts[str(k)]["class"]).lower()) for k in final_ids], int)
        F = to_vertex_matrix([np.nonzero(glab == k)[0] for k in final_ids])
        cands, _ = instance_candidates(d, ns, names)
        raw = [(cand[ratio >= 0.5], c) for cand, ratio, c, _, _ in cands]
        raw = [(g, c) for g, c in raw if len(g) >= 3]
        R = to_vertex_matrix([g for g, _ in raw])
        raw_cls = np.array([c for _, c in raw], int)

        small = []
        for iid in np.unique(gt.instance):
            if iid < 0:
                continue
            m = gt.instance == iid
            sem = int(gt.semantic[m][0])
            if sem < 0 or m.sum() < 100 or obb_diagonal(coords[m]) > 0.886:
                continue
            small.append((iid, sem, np.nonzero(m)[0]))
        if not small:
            continue
        lens = np.array([len(v) for _, _, v in small])
        G = csr_matrix((np.ones(lens.sum(), np.float32), np.concatenate([v for _, _, v in small]),
                        np.r_[0, np.cumsum(lens)]), shape=(len(small), n_v))

        def iou_table(P: csr_matrix):
            inter = (P @ G.T).toarray()                    # 预测 × 真值
            size_p = np.asarray(P.sum(1)).ravel()
            return inter, size_p, inter / np.maximum(size_p[:, None] + lens[None, :] - inter, 1)

        fi, fs, fiou = iou_table(F) if F.shape[0] else (np.zeros((0, len(small))),) * 3
        ri, rs, riou = iou_table(R) if R.shape[0] else (np.zeros((0, len(small))),) * 3
        for j, (iid, sem, _) in enumerate(small):
            same_f = final_cls == sem
            best_f = float(fiou[same_f, j].max()) if same_f.any() else 0.0
            same_r = raw_cls == sem
            best_r = float(riou[same_r, j].max()) if same_r.any() else 0.0
            touch_r = same_r & (ri[:, j] > 0) if len(raw_cls) else np.zeros(0, bool)
            other_r = float(riou[~same_r, j].max()) if (~same_r).any() else 0.0
            if best_f >= 0.25:
                bucket = "已找到"
            elif best_r >= 0.25:
                bucket = "合并后丢"
            elif touch_r.any():
                k = np.nonzero(touch_r)[0][np.argmax(riou[touch_r, j])]
                ratio = rs[k] / lens[j]
                bucket = "过大" if ratio >= 2 else ("过小" if ratio <= 0.5 else "错位")
            elif other_r >= 0.25:
                bucket = "叫错类"
            else:
                bucket = "没有"
            rows.append({"scene": scene, "class": names[sem], "bucket": bucket, "iou_final": best_f,
                         "iou_raw": best_r, "n_vertices": int(lens[j])})
        print(scene, Counter(r["bucket"] for r in rows if r["scene"] == scene), flush=True)

    total = Counter(r["bucket"] for r in rows)
    order = ["已找到", "合并后丢", "过大", "过小", "错位", "叫错类", "没有"]
    report = {"n_small": len(rows), "buckets": {b: total.get(b, 0) for b in order}}
    by_class: dict[str, Counter] = {}
    for r in rows:
        by_class.setdefault(r["class"], Counter())[r["bucket"]] += 1
    report["by_class"] = {c: {b: v.get(b, 0) for b in order} for c, v in sorted(by_class.items(), key=lambda x: -sum(x[1].values()))}
    report["rows"] = rows
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
