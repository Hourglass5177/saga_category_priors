"""先验修边：用类别尺寸先验修正已分割小物体的高斯成员（剪掉多余 + 补上缺失）。

对每个被修实例（类别有先验、稳健对角线 <= --max-diag）：
1. 剪：以实例中位点为中心，用离中心最近一半的点做主轴；沿三个主轴依次保留"点最多的、
   长度 = 该类先验尺寸 x tau + 2 x margin"的窗口，窗口外的高斯放回背景。
2. 补：在同一个盒子里，从当前成员出发按 --grow 半径区域生长，把背景高斯（--fill large 时
   也包括未被修的大实例的高斯）并进来。实例按分数从高到低依次补，先到先得。

--size 决定每轴长度从哪来：
  class / shuffle / agnostic：正确先验 / 打乱先验 / 类无关先验（size_prior.PriorTable）；
  quantile：不用先验，每轴只保留实例自己 5-95% 分位（通用剪法对照）；
  component：不用先验，只保留最大的 3 cm 连通块（通用剪法对照）。

    python tools/prior_refine.py --predictions <dir> --out <dir> --saga-root <root> --scenes s.json \
        --prior <json> --size class --tau 1.5 --margin 0.03 --fill background
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PLY = "output_models/point_cloud/iteration_30000/scene_point_cloud.ply"


def densest_window(values: np.ndarray, length: float) -> tuple[float, float]:
    v = np.sort(values)
    end = np.searchsorted(v, v + length, side="right")
    i = int(np.argmax(end - np.arange(len(v))))
    return float(v[i]), float(v[i] + length)


def largest_component(points: np.ndarray, radius: float = 0.03) -> np.ndarray:
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    n = len(points)
    pairs = cKDTree(points).query_pairs(radius, output_type="ndarray")
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    _, comp = connected_components(graph, directed=False)
    return comp == np.bincount(comp).argmax()


def load_features(folder: Path) -> np.ndarray:
    """老师管线后处理用的实例特征：归一化 -> 乘尺度门控（scale 1.0）-> 再归一化。"""
    import torch
    from plyfile import PlyData

    v = PlyData.read(str(folder / "contrastive_feature_point_cloud.ply"))["vertex"]
    f = np.stack([np.asarray(v[f"f_{i}"], np.float32) for i in range(32)], axis=1)
    gate = torch.load(folder / "scale_gate.pt", map_location="cpu")
    w, b = gate["0.weight"].numpy()[:, 0], gate["0.bias"].numpy()
    f /= np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-12)
    f *= 1.0 / (1.0 + np.exp(-(w * 1.0 + b)))
    return f / np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-12)


def feature_frame(points: np.ndarray, feats: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """用特征找实例本体：和实例特征中心最像的一半高斯，返回其中心、主轴和每个点的相似度。"""
    c = feats.mean(axis=0)
    sim = feats @ (c / max(np.linalg.norm(c), 1e-12))
    core = points[sim >= np.median(sim)]
    if len(core) < 4:
        core = points
    _, _, axes = np.linalg.svd(core - core.mean(axis=0), full_matrices=False)
    return np.median(core, axis=0), axes, sim


def frame(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    center = np.median(points, axis=0)
    dist = np.linalg.norm(points - center, axis=1)
    core = points[dist <= np.median(dist)]
    if len(core) < 4:
        core = points
    _, _, axes = np.linalg.svd(core - core.mean(axis=0), full_matrices=False)
    return center, axes                                # rows: principal axes, longest first


def refine_scene(output: dict, xyz: np.ndarray, table, args, feats: np.ndarray | None = None) -> tuple[dict, dict]:
    from scipy.spatial import cKDTree

    from category_priors.size_prior import robust_extents

    labels = np.asarray(output["point_labels"], dtype=np.int64)
    big = np.asarray(output.get("is_big_gaussian", np.zeros(len(labels), bool)), dtype=bool)
    instances = output["instances"]
    keys = sorted((k for k in instances if int(k) >= 0), key=lambda k: -float(instances[k]["score"]))
    boxes, refined, kept = {}, set(), {}
    stats = {"refined": 0, "cut": 0, "filled": 0, "taken_from_large": 0}
    for key in keys:                                   # 1. 剪
        name = str(instances[key]["class"]).lower()
        if name not in args.classes_with_prior or (args.only is not None and name not in args.only):
            continue
        unstable = args.stable is not None and name not in args.stable
        if unstable and args.plausible <= 0:           # 类内尺寸差异大的类：不修
            continue
        own = np.nonzero(labels == int(key))[0]
        if len(own) < 10:
            continue
        pts = xyz[own]
        diag_now = float(np.linalg.norm(robust_extents(pts)))
        if diag_now > args.max_diag:
            continue
        if args.layer_guard and diag_now > args.small_line:
            # 不跨分层：大实例只有在先验确认"这一类不可能这么大"时才修（均值 + 2 倍标准差也是小的）
            if args.size in ("quantile", "component", "feature") or name not in table.table:
                continue
            mean, cov = table.table[name]
            upper = np.exp(mean + 2 * np.sqrt(np.maximum(np.diag(cov), 0))) if cov is not None else np.exp(mean) * 2
            if float(np.linalg.norm(upper)) > args.small_line:
                continue
        if args.plausible > 0 and args.size in ("class", "shuffle", "agnostic") and (args.stable is None or unstable):
            # 按本类尺寸分布判断要不要修：当前尺寸在 均值 + z 倍标准差 以内就是"这一类本来就可能这么大"，不动
            if name not in table.table or table.table[name][1] is None:
                continue
            mean, cov = table.table[name]
            upper = mean + args.plausible * np.sqrt(np.maximum(np.diag(cov), 0))
            if np.all(np.log(np.maximum(robust_extents(pts), 1e-4)) <= upper):
                continue
        if feats is not None:
            center, axes, sim = feature_frame(pts, feats[own])
        else:
            center, axes = frame(pts)
        local = (pts - center) @ axes.T
        if args.size == "feature":                     # 无先验对照：只留和特征中心最像的 70%
            keep = sim >= np.quantile(sim, 0.3)
            bounds = [(float(local[keep, k].min()), float(local[keep, k].max())) for k in range(3)]
        elif args.size == "component":
            keep = largest_component(pts)
            bounds = [(float(local[keep, k].min()), float(local[keep, k].max())) for k in range(3)]
        elif args.size == "quantile":
            bounds = [tuple(np.percentile(local[:, k], [5, 95])) for k in range(3)]
            keep = np.all([(local[:, k] >= b[0]) & (local[:, k] <= b[1]) for k, b in enumerate(bounds)], axis=0)
        else:
            if name not in table.table:
                continue
            mean, cov = table.table[name]
            if args.z > 0 and cov is not None:      # 类内尺寸变化：均值 + z 倍标准差（对数尺寸）
                size = np.exp(mean + args.z * np.sqrt(np.maximum(np.diag(cov), 0)))
            else:
                size = np.exp(mean) * args.tau
            dims = np.maximum(size + 2 * args.margin, args.min_len)
            keep, bounds = np.ones(len(own), bool), []
            for k in range(3):
                if feats is not None:                  # 特征定位：盒子以本体为中心
                    lo, hi = -float(dims[k]) / 2, float(dims[k]) / 2
                else:
                    lo, hi = densest_window(local[keep, k], float(dims[k]))
                keep &= (local[:, k] >= lo) & (local[:, k] <= hi)
                bounds.append((lo, hi))
        if args.keep_attached > 0 and not keep.all():  # 不切开连续表面：与保留部分相连的点都留下
            from scipy.sparse import coo_matrix
            from scipy.sparse.csgraph import connected_components

            pairs = cKDTree(pts).query_pairs(args.keep_attached, output_type="ndarray")
            graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(pts),) * 2)
            _, comp = connected_components(graph, directed=False)
            keep |= np.isin(comp, np.unique(comp[keep]))
        if args.no_cut:
            keep = np.ones(len(own), bool)          # 只用盒子来补
        if keep.sum() < 3:
            continue
        labels[own[~keep]] = -1
        kept[key] = float(keep.mean())
        stats["cut"] += int((~keep).sum())
        stats["refined"] += 1
        refined.add(int(key))
        boxes[key] = (center, axes, np.asarray(bounds, float))
    if args.fill != "none" and boxes:                  # 2. 补
        tree = cKDTree(xyz)
        for key in keys:
            if key not in boxes:
                continue
            center, axes, bounds = boxes[key]
            radius = float(np.linalg.norm(np.maximum(np.abs(bounds[:, 0]), np.abs(bounds[:, 1]))))
            near = np.asarray(tree.query_ball_point(center, radius), dtype=np.int64)
            local = (xyz[near] - center) @ axes.T
            inside = np.all((local >= bounds[:, 0]) & (local <= bounds[:, 1]), axis=1)
            cand = near[inside & ~big[near]]
            owner = labels[cand]
            free = owner < 0
            if args.fill == "large":
                free |= (owner >= 0) & ~np.isin(owner, list(refined))
            cand = cand[free & (owner != int(key))]
            if len(cand) == 0:
                continue
            ctree = cKDTree(xyz[cand])
            taken = np.zeros(len(cand), bool)
            frontier = xyz[labels == int(key)]
            for _ in range(args.grow_steps):
                hits = ctree.query_ball_point(frontier, args.grow)
                new = np.unique(np.concatenate([np.asarray(h, np.int64) for h in hits]))
                new = new[~taken[new]]
                if len(new) == 0:
                    break
                taken[new] = True
                frontier = xyz[cand[new]]
            got = cand[taken]
            stats["taken_from_large"] += int((labels[got] >= 0).sum())
            labels[got] = int(key)
            stats["filled"] += int(len(got))
    alive = set(np.unique(labels[labels >= 0]).tolist())
    out = dict(output)
    out["point_labels"] = labels.tolist()
    out["instances"] = {}
    for k, v in instances.items():
        if int(k) >= 0 and int(k) not in alive:
            continue
        if args.rescore > 0 and k in kept:          # 要剪掉一大半才像这一类：多半不是这一类，降分
            v = dict(v, score=float(v["score"]) * kept[k] ** args.rescore)
        out["instances"][k] = v
    return out, stats


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--saga-root", type=Path, required=True)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--prior", type=Path, required=True, help="尺寸先验文件（也决定哪些类别会被修）")
    parser.add_argument("--size", choices=("class", "shuffle", "agnostic", "quantile", "component", "feature"), default="class")
    parser.add_argument("--seed", type=int, default=0, help="shuffle 的种子")
    parser.add_argument("--tau", type=float, default=1.5, help="先验尺寸放宽倍数")
    parser.add_argument("--margin", type=float, default=0.03, help="每侧加的高斯厚度余量（m）")
    parser.add_argument("--max-diag", type=float, default=1.5, help="只修稳健对角线不超过它的实例（m）")
    parser.add_argument("--fill", choices=("none", "background", "large"), default="background")
    parser.add_argument("--grow", type=float, default=0.03, help="补：区域生长半径（m）")
    parser.add_argument("--grow-steps", type=int, default=30)
    parser.add_argument("--z", type=float, default=0.0,
                        help=">0：每个方向允许长度 = exp(对数均值 + z x 对数标准差)，替代 --tau（先验需带协方差）")
    parser.add_argument("--min-len", type=float, default=0.0,
                        help="每个方向至少允许这么长（m）：高斯实测厚度远大于先验厚度，薄物体不能按先验厚度剪")
    parser.add_argument("--rescore", type=float, default=0.0,
                        help=">0：分数乘以（剪后保留比例）的这个次方")
    parser.add_argument("--layer-guard", action="store_true",
                        help="只修本来就小的预测；大实例仅当先验均值+2σ 也小于 --small-line 时才修")
    parser.add_argument("--small-line", type=float, default=0.886, help="小物体线（m），与指标一致")
    parser.add_argument("--plausible", type=float, default=0.0,
                        help=">0：只修尺寸超出本类 exp(对数均值 + z x 对数标准差) 的实例（按类内方差决定信不信先验）")
    parser.add_argument("--keep-attached", type=float, default=0.0,
                        help=">0：剪掉的点若与保留部分在这个半径内连通，就留下（m）")
    parser.add_argument("--feature-dir", default=None,
                        help="特征定位：含 contrastive_feature_point_cloud.ply 与 scale_gate.pt 的目录，{scene} 为场景名")
    parser.add_argument("--no-cut", action="store_true", help="不剪，只补（拆解用）")
    parser.add_argument("--classes", choices=("all", "small"), default="all",
                        help="small：只修老师的小类和 SAM 3 小物体目标类")
    parser.add_argument("--stable-std", type=float, default=None,
                        help="按类内方差选类：先验对数尺寸标准差（三方向均值）不超过它的类照常修；"
                             "其余类不修，若同时给 --plausible 则只修大得不合理的实例。始终按真实类别判断")
    args = parser.parse_args()

    from category_priors.evaluator import load_ply_xyz
    from category_priors.prediction_finalization import write_prediction_output_atomic
    from category_priors.size_prior import PriorTable
    from category_priors.taxonomy import load_taxonomy

    classes = tuple(c.lower() for c in load_taxonomy().canonical_classes)
    mode = args.size if args.size in ("shuffle", "agnostic") else "class"
    table = PriorTable(args.prior, classes, mode=mode, seed=args.seed, gate="range", tau=2.0)
    by_class = PriorTable(args.prior, classes, mode="class", seed=0, gate="range", tau=2.0).table
    args.classes_with_prior = set(by_class)
    if mode == "agnostic" and any(cov is None for _, cov in table.table.values()):
        # 没有逐物体样本时，类无关分布 = 各类分布的混合：均值取平均，协方差 = 类内协方差平均 + 类均值之间的协方差
        means = np.array([m for m, _ in by_class.values()])
        covs = [c for _, c in by_class.values() if c is not None]
        pooled = (means.mean(axis=0), np.mean(covs, axis=0) + np.cov(means.T))
        table.table = {key: pooled for key in table.table}
    args.stable = None
    if args.stable_std is not None:
        args.stable = {name for name, (_, cov) in by_class.items()
                       if cov is not None and float(np.sqrt(np.maximum(np.diag(cov), 0)).mean()) <= args.stable_std}
        print("稳定类（照修）:", sorted(args.stable), flush=True)
        print("不稳定类:", sorted(set(by_class) - args.stable), flush=True)
    args.only = None
    if args.classes == "small":
        from category_priors.open_vocab_names import SMALL_TARGETS
        from category_priors.size_prior import TEACHER_SMALL_CLASSES

        args.only = set(TEACHER_SMALL_CLASSES) | set(SMALL_TARGETS)
        print("只修这些类:", sorted(args.only), flush=True)
    if getattr(table, "pairing", None):
        print("打乱配对:", json.dumps(table.pairing, ensure_ascii=False), flush=True)
    total = {}
    for scene in json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]:
        output = json.loads((args.predictions / scene / "output.json").read_text(encoding="utf-8"))
        xyz = load_ply_xyz(args.saga_root / scene / PLY)
        feats = load_features(Path(args.feature_dir.format(scene=scene))) if args.feature_dir else None
        if feats is not None and len(feats) != len(xyz):
            raise SystemExit(f"{scene}: 特征与高斯数目不一致")
        refined, stats = refine_scene(output, xyz, table, args, feats)
        write_prediction_output_atomic(args.out / scene / "output.json", refined)
        print(scene, json.dumps(stats), flush=True)
        for k, v in stats.items():
            total[k] = total.get(k, 0) + v
    print("合计", json.dumps(total), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
