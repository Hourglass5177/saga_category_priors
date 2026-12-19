"""畸形小物体是什么样的？拆、并能救回多少？（只读：投影缓存 + 已有预测 + 真值）

在 small_loss_buckets 的分桶结果上，对"过大""过小"的小物体看合并前的检测实例（投票比例 >= 0.5 的成员）：

过大：取碰到它、IoU 最大的同类检测实例 k
  - k 盖住了几个同类真值物体（该物体 >= 30% 顶点在 k 里）：>= 2 个就是"多个物体粘连"，适合拆；
    1 个就是"一个物体加背景"，只能剪（盒子修边已证明收益小）
  - k 的稳健尺寸比本类先验大多少（最大的 |log(尺寸/先验均值)| / log 2，> 1 即超出 2 倍容差）
  - 理想拆：按真值盖住的物体数 n 对 k 的高斯坐标做 k 均值拆成 n 块，最好那块的 IoU
过小：同类碎片 = 碰到它且 >= 50% 落在它上面的同类检测实例
  - 碎片个数；最好单片 IoU；全部碎片并起来的 IoU（>= 0.25 即"并"能救）
  - 碎片的尺寸是否小于先验（同上，取有符号的最小比值）

    python tools/malformed_split_merge.py --buckets lb.json --gt <gt> --saga-root <root> --cache <cache-S> \
        --scenes s.json --prior <先验表> --output out.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("buckets", "gt", "saga-root", "cache", "scenes", "prior", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--overlap", type=float, default=0.3)
    parser.add_argument("--stable-std", type=float, default=0.55)
    args = parser.parse_args()

    from scipy.cluster.vq import kmeans2
    from scipy.sparse import csr_matrix
    from scipy.spatial import cKDTree

    from category_priors.evaluator import load_ground_truth_npz, load_ply_xyz, obb_diagonal
    from category_priors.size_prior import PriorTable, robust_extents
    from category_priors.taxonomy import load_taxonomy
    from tools.detect_first_3d import instance_candidates

    names = [c.lower() for c in load_taxonomy().canonical_classes]
    table = PriorTable(args.prior, tuple(names), mode="class", seed=0, gate="range", tau=2.0).table
    stable = {n for n, (_, cov) in table.items()
              if cov is not None and float(np.sqrt(np.maximum(np.diag(cov), 0)).mean()) <= args.stable_std}
    print("稳定类:", sorted(stable), flush=True)

    def log_ratio(c: str, pts: np.ndarray) -> tuple[float, float]:
        """(最大的 log(尺寸/先验)/log2, 最小的)；无先验返回 nan。"""
        if c not in table or len(pts) < 4:
            return float("nan"), float("nan")
        r = (np.log(np.maximum(robust_extents(pts), 1e-4)) - table[c][0]) / math.log(2.0)
        return float(r.max()), float(r.min())

    buckets = json.loads(args.buckets.read_text(encoding="utf-8"))["rows"]
    by_scene: dict[str, list] = {}
    for r in buckets:
        by_scene.setdefault(r["scene"], []).append(r)
    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
    ns = SimpleNamespace(group="link", link="overlap", overlap=args.overlap, size_prior=None, prior_tau=2.0)
    out_rows = []
    for scene in scenes:
        coords, gt = load_ground_truth_npz(args.gt / f"{scene}.npz", scene)
        xyz = load_ply_xyz(args.saga_root / scene / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply")
        d = np.load(args.cache / f"{scene}.npz")
        n_g, n_v = len(xyz), len(coords)
        dist, vnear = cKDTree(xyz).query(coords, k=1, distance_upper_bound=0.05, workers=-1)
        ok = np.isfinite(dist)
        vnear = np.where(ok, vnear, 0)

        def to_vertex_matrix(sets: list[np.ndarray]) -> csr_matrix:
            if not sets:
                return csr_matrix((0, n_v))
            lens = np.array([len(s) for s in sets])
            m = csr_matrix((np.ones(lens.sum(), np.float32), np.concatenate(sets), np.r_[0, np.cumsum(lens)]),
                           shape=(len(sets), n_g))
            v = m[:, vnear].tocsr()
            v = v.multiply(ok[None, :].astype(np.float32)).tocsr()
            v.eliminate_zeros()
            return v

        cands, _ = instance_candidates(d, ns, names)
        raw = [(cand[ratio >= 0.5], c) for cand, ratio, c, _, _ in cands]
        raw = [(g, c) for g, c in raw if len(g) >= 3]
        R = to_vertex_matrix([g for g, _ in raw])
        raw_cls = np.array([c for _, c in raw], int)
        rs = np.asarray(R.sum(1)).ravel()

        objs, small = [], []
        for iid in np.unique(gt.instance):
            if iid < 0:
                continue
            m = gt.instance == iid
            sem = int(gt.semantic[m][0])
            if sem < 0 or m.sum() < 100:
                continue
            objs.append((iid, sem, np.nonzero(m)[0]))
            if obb_diagonal(coords[m]) <= 0.886:
                small.append(len(objs) - 1)
        lens = np.array([len(v) for _, _, v in objs])
        G = csr_matrix((np.ones(lens.sum(), np.float32), np.concatenate([v for _, _, v in objs]),
                        np.r_[0, np.cumsum(lens)]), shape=(len(objs), n_v))
        obj_cls = np.array([s for _, s, _ in objs], int)
        inter = (R @ G.T).toarray() if R.shape[0] else np.zeros((0, len(objs)))
        iou = inter / np.maximum(rs[:, None] + lens[None, :] - inter, 1)

        rows = by_scene.get(scene, [])
        if len(rows) != len(small):
            raise SystemExit(f"{scene}: 分桶 {len(rows)} 个，真值小物体 {len(small)} 个，对不上")
        for br, oj in zip(rows, small):
            sem = obj_cls[oj]
            if names[sem] != br["class"] or lens[oj] != br["n_vertices"]:
                raise SystemExit(f"{scene}: 物体顺序对不上")
            if br["bucket"] not in ("过大", "过小", "错位"):
                continue
            c = names[sem]
            row = {"scene": scene, "class": c, "bucket": br["bucket"], "stable": c in stable,
                   "n_vertices": int(lens[oj])}
            same = raw_cls == sem
            touch = np.nonzero(same & (inter[:, oj] > 0))[0]
            if br["bucket"] in ("过大", "错位"):
                k = touch[np.argmax(iou[touch, oj])]
                covered = np.nonzero((obj_cls == sem) & (inter[k] >= 0.3 * lens))[0]
                on_same = float(inter[k, obj_cls == sem].sum() / max(rs[k], 1))
                hi, lo = log_ratio(c, xyz[raw[k][0]])
                row.update(iou=float(iou[k, oj]), n_covered=int(len(covered)), on_same_class=on_same,
                           size_over=hi, size_under=lo, n_gauss=int(len(raw[k][0])))
                n = max(len(covered), 2)
                g = raw[k][0]
                if len(g) >= n * 3:
                    _, lab = kmeans2(xyz[g], n, seed=0, minit="++")
                    parts = to_vertex_matrix([g[lab == p] for p in range(n) if (lab == p).sum() > 0])
                    pi = (parts @ G[oj].T).toarray().ravel()
                    ps = np.asarray(parts.sum(1)).ravel()
                    row["split_iou"] = float((pi / np.maximum(ps + lens[oj] - pi, 1)).max())
                else:
                    row["split_iou"] = 0.0
            else:  # 过小
                frags = touch[inter[touch, oj] >= 0.5 * rs[touch]]
                row["n_frag"] = int(len(frags))
                row["best_iou"] = float(iou[touch, oj].max())
                if len(frags):
                    union = np.unique(np.concatenate([raw[k][0] for k in frags]))
                    U = to_vertex_matrix([union])
                    ui = float((U @ G[oj].T).toarray().ravel()[0])
                    row["merge_iou"] = ui / max(float(U.sum()) + lens[oj] - ui, 1)
                    los = [log_ratio(c, xyz[raw[k][0]])[1] for k in frags]
                    row["frag_size_under"] = float(np.nanmax(los)) if len(los) else float("nan")
                    row["union_size_over"] = log_ratio(c, xyz[union])[0]
                else:
                    row["merge_iou"] = 0.0
            out_rows.append(row)
        print(scene, Counter(r["bucket"] for r in out_rows if r["scene"] == scene), flush=True)

    def summarize(rows):
        big = [r for r in rows if r["bucket"] == "过大"]
        small = [r for r in rows if r["bucket"] == "过小"]
        mis = [r for r in rows if r["bucket"] == "错位"]
        return {
            "过大": {"个数": len(big), "稳定类": sum(r["stable"] for r in big),
                    "盖住>=2个同类物体": sum(r["n_covered"] >= 2 for r in big),
                    "超出先验2倍容差": sum(r["size_over"] > 1 for r in big),
                    "盖住>=2个且超出先验": sum(r["n_covered"] >= 2 and r["size_over"] > 1 for r in big),
                    "理想拆后IoU>=0.25": sum(r["split_iou"] >= 0.25 for r in big),
                    "理想拆后IoU>=0.5": sum(r["split_iou"] >= 0.5 for r in big),
                    "落在同类物体上的比例中位": float(np.median([r["on_same_class"] for r in big])) if big else None},
            "过小": {"个数": len(small), "稳定类": sum(r["stable"] for r in small),
                    "碎片>=2": sum(r["n_frag"] >= 2 for r in small),
                    "碎片=1": sum(r["n_frag"] == 1 for r in small),
                    "碎片=0（碰到的检测实例大半不在它上面）": sum(r["n_frag"] == 0 for r in small),
                    "并后IoU>=0.25": sum(r["merge_iou"] >= 0.25 for r in small),
                    "并后IoU>=0.5": sum(r["merge_iou"] >= 0.5 for r in small),
                    "碎片小于先验2倍容差": sum((r.get("frag_size_under") or 0) < -1 for r in small)},
            "错位": {"个数": len(mis), "盖住>=2个同类物体": sum(r["n_covered"] >= 2 for r in mis),
                    "理想拆后IoU>=0.25": sum(r["split_iou"] >= 0.25 for r in mis)},
        }

    report = {"stable_classes": sorted(stable), "all": summarize(out_rows),
              "stable_only": summarize([r for r in out_rows if r["stable"]]),
              "by_class": {c: dict(Counter(r["bucket"] for r in out_rows if r["class"] == c))
                           for c in sorted({r["class"] for r in out_rows})},
              "rows": out_rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=1, ensure_ascii=False, default=lambda o: o.item()), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=1, ensure_ascii=False, default=lambda o: o.item()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
