"""逐高斯归属还有多少空间？（只读：投影缓存 + 已有预测 + 真值）

对每个"已找到"的小物体预测（同类真值 IoU >= --found，真值对角线 <= 小物体线），对上合并前的检测实例
（detect_first_3d.instance_candidates），拿到它全部候选高斯的投票比例，然后只改"哪些候选算成员"：

* 统一截断 t：候选里投票比例 >= t 的算成员（t = 0.5 即现行规则，应与基线一致）；
* 平滑：投票比例在 16 个近邻高斯上取平均后再截断（非候选高斯按 0 计）；
* 理想截断：每个实例单独挑让顶点 IoU 最高的 t（上限，用到真值）；
* 先验截断：每个实例挑 t（限制在 0.3–0.7），使保留高斯的稳健范围最接近本类先验尺寸；
  只对稳定类（对数尺寸标准差三方向均值 <= --stable-std）这么做，其余类保持现行规则。
  对照：打乱先验 3 个种子、类无关先验（稳定类判断始终按真实类别）；
* 理想高斯：直接用"每个高斯取最近真值顶点的实例"得到的高斯集合（表示上限）；
* 完全：直接用真值顶点掩码（与 boundary_headroom.py 的 exact 相同，做核对）。

不在候选里、也不在预测里的高斯，任何截断都拿不到，另报"候选覆盖率"。高斯集合按评测同口径变成顶点掩码
（顶点取 5 cm 内最近的高斯）。对不上检测实例的预测（来自老师管线）各变体都不动。

    python tools/member_headroom.py --predictions <B> --gt <gt> --saga-root <root> --cache <cache-S> \
        --scenes s.json --prior <先验> --min-mapped 0.80 --output out.json
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

GRID = np.round(np.arange(0.05, 0.951, 0.05), 2)


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    from scipy.stats import rankdata

    r = rankdata(np.concatenate([pos, neg]))
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--saga-root", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--stable-std", type=float, default=0.55)
    parser.add_argument("--min-mapped", type=float, default=0.90)
    parser.add_argument("--found", type=float, default=0.25)
    parser.add_argument("--overlap", type=float, default=0.3, help="与生成基线时的 --overlap 相同")
    parser.add_argument("--smooth-k", type=int, default=16)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from scipy.spatial import cKDTree

    from category_priors.evaluation_strata import load_evaluation_strata
    from category_priors.evaluator import (HISTORICAL_10_OVERLAPS, _all_ground_truth_instances,
                                           evaluate_instances, load_ground_truth_npz, load_ply_xyz,
                                           obb_diagonal)
    from category_priors.instance_projection import project_declared_instances
    from category_priors.size_prior import PriorTable, robust_extents
    from category_priors.taxonomy import load_taxonomy
    from tools.detect_first_3d import instance_candidates
    from tools.tail_ap import load

    classes = load_taxonomy().canonical_classes
    names = tuple(c.lower() for c in classes)
    small = load_evaluation_strata(ROOT / "category_priors/evaluation_strata.json").small_diagonal_threshold_m
    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
    gt, pred, _ = load(args.gt, args.predictions, args.saga_root, scenes, 0.05, args.min_mapped)
    gt_by = {g.scene_id: g for g in gt}

    tables = {"class": PriorTable(args.prior, names, mode="class", seed=0, gate="range", tau=2.0)}
    for s in (0, 1, 2):
        tables[f"shuffle{s}"] = PriorTable(args.prior, names, mode="shuffle", seed=s, gate="range", tau=2.0)
    tables["agnostic"] = PriorTable(args.prior, names, mode="agnostic", seed=0, gate="range", tau=2.0)
    stable = {n for n, (_, cov) in tables["class"].table.items()
              if cov is not None and float(np.sqrt(np.maximum(np.diag(cov), 0)).mean()) <= args.stable_std}
    print("稳定类:", sorted(stable), flush=True)

    global_keys = [f"统一{t:.2f}" for t in GRID[1::2]] + [f"平滑统一{t:.2f}" for t in GRID[1::2]]
    prior_keys = [f"先验截断·{m}" for m in tables]
    variants = {k: [] for k in ["base", "理想截断", "平滑理想截断", "理想高斯", "完全", *global_keys, *prior_keys]}
    rows, pos_raw, neg_raw, pos_sm, neg_sm = [], [], [], [], []
    ns = SimpleNamespace(group="link", link="overlap", overlap=args.overlap, size_prior=None, prior_tau=2.0)

    by_scene: dict[str, list] = {}
    for p in pred:
        by_scene.setdefault(p.scene_id, []).append(p)
    for scene in scenes:
        if scene not in gt_by:
            continue
        g = gt_by[scene]
        coords, gtv = load_ground_truth_npz(args.gt / f"{scene}.npz", scene)
        out = json.loads((args.predictions / scene / "output.json").read_text(encoding="utf-8"))
        glabels = project_declared_instances(out["point_labels"], out.get("instances", {})).point_labels
        xyz = load_ply_xyz(args.saga_root / scene / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply")
        d = np.load(args.cache / f"{scene}.npz")
        assert len(d["xyz"]) == len(xyz) == len(glabels), scene
        n_g = len(xyz)
        dist, vnear = cKDTree(xyz).query(coords, k=1, distance_upper_bound=0.05, workers=-1)
        vnear = np.where(np.isfinite(dist), vnear, -1)
        gd, gnear = cKDTree(coords).query(xyz, k=1, distance_upper_bound=0.05, workers=-1)
        g_oracle = np.full(n_g, -1)
        ok = np.isfinite(gd)
        g_oracle[ok] = gtv.instance[gnear[ok]]
        knn = cKDTree(xyz).query(xyz, k=args.smooth_k, workers=-1)[1]

        def to_vertices(gset: np.ndarray) -> np.ndarray:
            inside = np.zeros(n_g + 1, bool)
            inside[gset] = True
            return inside[vnear]                         # vnear = -1 → inside[-1] = False（多开的一格）

        cands, _ = instance_candidates(d, ns, list(names))
        for p in by_scene.get(scene, []):
            best, best_mask, best_id = 0.0, None, -1
            for mask in _all_ground_truth_instances(g, p.class_id):
                inter = np.count_nonzero(mask & p.mask)
                if inter:
                    iou = inter / np.count_nonzero(mask | p.mask)
                    if iou > best:
                        best, best_mask = iou, mask
            fix = best_mask is not None and best >= args.found and obb_diagonal(g.coords[best_mask]) <= small
            variants["base"].append(p)
            if not fix:
                for k in variants:
                    if k != "base":
                        variants[k].append(p)
                continue
            ids, cnt = np.unique(gtv.instance[best_mask], return_counts=True)
            gt_id = int(ids[np.argmax(cnt)])
            gp = np.nonzero(glabels == p.instance_id)[0]
            assert np.array_equal(to_vertices(gp), p.mask), (scene, p.instance_id)
            variants["完全"].append(dataclasses.replace(p, mask=best_mask.copy()))
            variants["理想高斯"].append(dataclasses.replace(p, mask=to_vertices(np.nonzero(g_oracle == gt_id)[0])))
            # 对上合并前的检测实例：同类、现行成员与该预测高斯重叠最多
            match, top = None, 0
            for cand, ratio, c, _, _ in cands:
                if c != p.class_id:
                    continue
                o = np.intersect1d(cand[ratio >= 0.5], gp, assume_unique=True).size
                if o > top:
                    match, top = (cand, ratio), o
            if match is None:                            # 来自老师管线：不动
                for k in variants:
                    if k not in ("base", "完全", "理想高斯"):
                        variants[k].append(p)
                rows.append({"scene": scene, "class": names[p.class_id], "iou": best, "matched": False})
                continue
            cand, ratio = match
            # 可改动的候选：去掉"现行规则下算成员、但最终被别的实例或受保护的大实例拿走"的高斯
            lost = cand[(ratio >= 0.5) & ~np.isin(cand, gp)]
            keep_c = ~np.isin(cand, lost)
            cand, ratio = cand[keep_c], ratio[keep_c]
            fixed = np.setdiff1d(gp, cand[ratio >= 0.5], assume_unique=True)   # 现行规则以外得到的成员（扩散等）照留
            full = np.zeros(n_g)
            full[cand] = ratio
            smooth = full[knn[cand]].mean(1)
            truth = g_oracle[cand] == gt_id
            pos_raw.append(ratio[truth]); neg_raw.append(ratio[~truth])
            pos_sm.append(smooth[truth]); neg_sm.append(smooth[~truth])
            n_true = int((g_oracle == gt_id).sum())
            covered = int(np.isin(np.nonzero(g_oracle == gt_id)[0], np.concatenate([cand, fixed])).sum())

            def member(t: float, score: np.ndarray) -> np.ndarray:
                return np.concatenate([fixed, cand[score >= t]])

            def vmask(t: float, score: np.ndarray) -> np.ndarray:
                return to_vertices(member(t, score))

            def viou(m: np.ndarray) -> float:
                return np.count_nonzero(m & best_mask) / max(np.count_nonzero(m | best_mask), 1)

            for key in global_keys:
                sm = key.startswith("平滑")
                t = float(key[-4:])
                variants[key].append(dataclasses.replace(p, mask=vmask(t, smooth if sm else ratio)))
            ious_raw = [viou(vmask(t, ratio)) for t in GRID]
            ious_sm = [viou(vmask(t, smooth)) for t in GRID]
            t_raw, t_sm = GRID[int(np.argmax(ious_raw))], GRID[int(np.argmax(ious_sm))]
            variants["理想截断"].append(dataclasses.replace(p, mask=vmask(t_raw, ratio)))
            variants["平滑理想截断"].append(dataclasses.replace(p, mask=vmask(t_sm, smooth)))
            name = names[p.class_id]
            t_prior = {}
            for m, table in tables.items():
                k = f"先验截断·{m}"
                if name not in stable or name not in table.table:
                    variants[k].append(p)
                    t_prior[m] = None
                    continue
                target = np.sort(table.table[name][0])[::-1]          # 对数尺寸（长、中、短）
                best_t, best_err = 0.5, np.inf
                for t in GRID[(GRID >= 0.3) & (GRID <= 0.7)]:
                    pts = xyz[member(t, smooth)]
                    if len(pts) < 4:
                        continue
                    ext = np.sort(np.log(np.maximum(robust_extents(pts.astype(np.float64)), 1e-4)))[::-1]
                    err = float(np.sum((ext - target) ** 2))
                    if err < best_err:
                        best_t, best_err = float(t), err
                variants[k].append(dataclasses.replace(p, mask=vmask(best_t, smooth)))
                t_prior[m] = best_t
            rows.append({"scene": scene, "class": name, "matched": True, "iou": best,
                         "iou_t0.5": ious_raw[GRID.tolist().index(0.5)], "iou_best_raw": max(ious_raw),
                         "iou_best_smooth": max(ious_sm), "t_best_raw": float(t_raw), "t_best_smooth": float(t_sm),
                         "t_prior": t_prior, "n_cand": int(len(cand)), "n_true": n_true,
                         "coverage": covered / max(n_true, 1)})
        print(f"{scene}: 已找到 {sum(r['scene'] == scene for r in rows)}", flush=True)

    matched = [r for r in rows if r["matched"]]
    report = {"predictions": str(args.predictions), "found_iou": args.found, "fixed": len(rows),
              "matched_to_detection": len(matched), "stable_classes": sorted(stable),
              "auc_raw": auc(np.concatenate(pos_raw), np.concatenate(neg_raw)) if pos_raw else None,
              "auc_smooth": auc(np.concatenate(pos_sm), np.concatenate(neg_sm)) if pos_sm else None}
    if matched:
        for k in ("iou", "iou_t0.5", "iou_best_raw", "iou_best_smooth", "coverage"):
            report[f"median_{k}"] = float(np.median([r[k] for r in matched]))
        report["t_best_smooth_hist"] = {f"{t:.2f}": int(sum(abs(r["t_best_smooth"] - t) < 1e-6 for r in matched))
                                        for t in GRID}
        report["t_prior_class_hist"] = {str(t): int(sum(r["t_prior"].get("class") == t for r in matched))
                                        for t in sorted({r["t_prior"].get("class") for r in matched}, key=str)}
    for name, preds in variants.items():
        r = evaluate_instances(gt, preds, classes, overlaps=HISTORICAL_10_OVERLAPS,
                               min_region_size=100, size_range=(0.0, small))["aggregate"]
        report[name] = {k: v for k, v in r.items() if k.startswith(("historical", "map_0.25", "map_0.50", "map_0.75"))}
        print(f"{name:14s} 小物体 mAP {r['historical_map_50_95'] * 100:.2f}", flush=True)
    report["rows"] = rows
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
