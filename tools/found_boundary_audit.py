"""已找到的小物体：缺的顶点卡在哪一步、修边剪 / 补了什么（只读：投影缓存 + 两组预测 + 真值）

对每个小物体真值（SAGA20 类、>= 100 顶点、对角线 <= 0.886 m），取基线里同类、顶点 IoU 最高的预测；IoU >= --found
算"已找到"。评测时一个顶点算被预测 = 它 5 cm 内最近的高斯是成员，所以全部在顶点上分账：

缺的顶点（真值里、预测外）按它最近的高斯分：
  无高斯        5 cm 内没有高斯
  投票不足      在对上的检测实例的候选里，投票比例 < 0.5
  被拿走        在候选里、投票够，但最终归了别的实例
  别的实例      不在候选里，最终属于别的实例（同类 / 异类分开记）
  没上过表面    任何视角里中心都不在渲染表面上（隐藏高斯），扩散也没给它这个标签
  同类掩码另组  上过表面、被同类掩码盖到过，但在另一个检测实例里
  掩码没盖到    上过表面，但从没被同类掩码盖到
多出的顶点（预测里、真值外）按顶点的真值分：同类别的其他物体 / 其他类物体 / 背景表面；再按来源分：
投票成员（二维掩码投进来的）/ 没上过表面（隐藏高斯扩散来的）/ 其他。
缺的顶点里"没上过表面"的高斯，再记它 5 cm 内最近的可见高斯属于谁（扩散为什么没把它给这个物体）。
预测的成员高斯按"上过表面 / 没上过表面"分开记它离哪个真值最近。

修边（--refined，与基线同实例编号）：对同一个实例，剪掉的、保留的、补进来的高斯按"它离哪个真值最近"分：
本物体 / 同类其他物体 / 其他物体 / 背景表面 / 不贴表面（5 cm 内没有顶点）；另记先验盒尺寸与真值实际尺寸之比，
以及这个预测盖住几个同类真值物体（>= 2 个记为"同类相邻歧义"）。

    python tools/found_boundary_audit.py --base <B> --refined <修边> --gt <gt> --saga-root <root> --cache <cache-S> \
        --scenes s.json --prior <先验> --output out.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PLY = "output_models/point_cloud/iteration_30000/scene_point_cloud.ply"
MISS = ("无高斯", "投票不足", "被拿走", "别的实例·同类", "别的实例·异类", "没上过表面", "同类掩码另组", "掩码没盖到")
EXTRA = ("同类其他物体", "其他类物体", "背景表面")
GKIND = ("本物体", "同类其他物体", "其他物体", "背景表面", "不贴表面")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("base", "refined", "gt", "saga-root", "cache", "scenes", "prior", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--found", type=float, default=0.25)
    parser.add_argument("--min-mapped", type=float, default=0.80)
    parser.add_argument("--overlap", type=float, default=0.3, help="与生成基线时的 --overlap 相同")
    parser.add_argument("--tau", type=float, default=1.5, help="与修边相同")
    parser.add_argument("--margin", type=float, default=0.02, help="与修边相同")
    args = parser.parse_args()

    from scipy.spatial import cKDTree

    from category_priors.evaluator import load_ground_truth_npz, load_ply_xyz, obb_diagonal
    from category_priors.instance_projection import project_declared_instances
    from category_priors.size_prior import PriorTable, robust_extents
    from category_priors.taxonomy import load_taxonomy
    from tools.detect_first_3d import instance_candidates
    from tools.tail_ap import load

    names = tuple(c.lower() for c in load_taxonomy().canonical_classes)
    table = PriorTable(args.prior, names, mode="class", seed=0, gate="range", tau=2.0).table
    ns = SimpleNamespace(group="link", link="overlap", overlap=args.overlap, size_prior=None, prior_tau=2.0)
    rows = []
    for scene in json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]:
        gt, pb, _ = load(args.gt, args.base, args.saga_root, [scene], 0.05, args.min_mapped)
        _, pr, _ = load(args.gt, args.refined, args.saga_root, [scene], 0.05, args.min_mapped)
        g = gt[0]
        coords, gtv = load_ground_truth_npz(args.gt / f"{scene}.npz", scene)
        xyz = load_ply_xyz(args.saga_root / scene / PLY)
        d = np.load(args.cache / f"{scene}.npz")
        n_g = len(xyz)
        observed = d["observed"]
        out_b = json.loads((args.base / scene / "output.json").read_text(encoding="utf-8"))
        out_r = json.loads((args.refined / scene / "output.json").read_text(encoding="utf-8"))
        lab_b = project_declared_instances(out_b["point_labels"], out_b.get("instances", {})).point_labels
        lab_r = project_declared_instances(out_r["point_labels"], out_r.get("instances", {})).point_labels
        cls_of = {int(k): names.index(str(v["class"]).lower()) for k, v in out_b["instances"].items()
                  if int(k) >= 0 and str(v["class"]).lower() in names}

        dist, vnear = cKDTree(xyz).query(coords, k=1, distance_upper_bound=0.05, workers=-1)
        vnear = np.where(np.isfinite(dist), vnear, -1)
        gd, gnear = cKDTree(coords).query(xyz, k=1, distance_upper_bound=0.05, workers=-1)
        g_inst = np.full(n_g, -2)                     # -2 不贴表面，-1 背景表面，>= 0 真值物体
        ok = np.isfinite(gd)
        g_inst[ok] = gtv.instance[gnear[ok]]
        inst_cls = {int(i): int(gtv.semantic[gtv.instance == i][0]) for i in np.unique(gtv.instance) if i >= 0}

        obs_idx = np.nonzero(observed)[0]
        obs_tree = cKDTree(xyz[obs_idx])
        cands, _ = instance_candidates(d, ns, list(names))
        in_cls_mask = {}
        for cand, _, c, _, _ in cands:
            in_cls_mask.setdefault(c, []).append(cand)
        in_cls_mask = {c: np.unique(np.concatenate(v)) for c, v in in_cls_mask.items()}

        def best(m, cls, preds):
            top, arg = 0.0, None
            for p in preds:
                if p.class_id != cls:
                    continue
                inter = np.count_nonzero(m & p.mask)
                if inter:
                    iou = inter / np.count_nonzero(m | p.mask)
                    if iou > top:
                        top, arg = iou, p
            return top, arg

        def gkind(gs, gt_id, cls):
            k = g_inst[gs]
            same = np.array([inst_cls.get(int(i), -1) == cls for i in k]) if len(k) else np.zeros(0, bool)
            return {"本物体": int((k == gt_id).sum()), "同类其他物体": int(((k >= 0) & (k != gt_id) & same).sum()),
                    "其他物体": int(((k >= 0) & (k != gt_id) & ~same).sum()), "背景表面": int((k == -1).sum()),
                    "不贴表面": int((k == -2).sum())}

        for iid in np.unique(g.instance):
            if iid < 0:
                continue
            m = g.instance == iid
            cls = int(g.semantic[m][0])
            if cls < 0 or m.sum() < 100 or obb_diagonal(g.coords[m]) > 0.886:
                continue
            iou_b, p = best(m, cls, pb)
            iou_r, _ = best(m, cls, pr)
            row = {"scene": scene, "instance": int(iid), "class": names[cls], "n_vertices": int(m.sum()),
                   "iou_b": iou_b, "iou_r": iou_r, "found": iou_b >= args.found}
            if p is None:
                rows.append(row)
                continue
            gp = np.nonzero(lab_b == p.instance_id)[0]
            assert np.array_equal(np.append(np.isin(np.arange(n_g), gp), False)[vnear], p.mask), (scene, p.instance_id)
            # 这个预测盖住几个同类真值物体（各自 >= 30% 顶点）
            same_cls = [i for i, c in inst_cls.items() if c == cls]
            covered = [i for i in same_cls if np.count_nonzero(p.mask & (gtv.instance == i)) >= 0.3 * np.count_nonzero(gtv.instance == i)]
            row["same_class_covered"] = len(covered)
            # 缺的顶点
            match = None
            top = 0
            for cand, ratio, c, _, frames in cands:
                if c != cls:
                    continue
                o = np.intersect1d(cand[ratio >= 0.5], gp, assume_unique=True).size
                if o > top:
                    match, top = (cand, ratio), o
            row["from_detection"] = match is not None
            miss_v = np.nonzero(m & ~p.mask)[0]
            gv = vnear[miss_v]
            cnt = dict.fromkeys(MISS, 0)
            cnt["无高斯"] = int((gv < 0).sum())
            gv = gv[gv >= 0]
            pos = {}
            if match is not None:
                cand, ratio = match
                pos = dict(zip(cand.tolist(), ratio.tolist()))
            other_mask = in_cls_mask.get(cls, np.zeros(0, np.int64))
            for gg in gv.tolist():
                if gg in pos:
                    cnt["投票不足" if pos[gg] < 0.5 else "被拿走"] += 1
                elif lab_b[gg] >= 0:
                    cnt["别的实例·同类" if cls_of.get(int(lab_b[gg]), -1) == cls else "别的实例·异类"] += 1
                elif not observed[gg]:
                    cnt["没上过表面"] += 1
                elif np.searchsorted(other_mask, gg) < len(other_mask) and other_mask[np.searchsorted(other_mask, gg)] == gg:
                    cnt["同类掩码另组"] += 1
                else:
                    cnt["掩码没盖到"] += 1
            row["miss"] = cnt
            ex_v = np.nonzero(p.mask & ~m)[0]
            ki = gtv.instance[ex_v]
            same = np.array([inst_cls.get(int(i), -1) == cls for i in ki]) if len(ki) else np.zeros(0, bool)
            row["extra"] = {"同类其他物体": int(((ki >= 0) & same).sum()), "其他类物体": int(((ki >= 0) & ~same).sum()),
                            "背景表面": int((ki < 0).sum())}
            row["predicted"] = int(np.count_nonzero(p.mask & m))
            obs_g = observed[gp]
            row["members"] = {"上过表面": gkind(gp[obs_g], int(iid), cls), "没上过表面": gkind(gp[~obs_g], int(iid), cls)}
            ge = vnear[ex_v]
            voted = set(np.asarray(match[0])[np.asarray(match[1]) >= 0.5].tolist()) if match is not None else set()
            row["extra_source"] = {"投票成员": int(sum(1 for x in ge.tolist() if x in voted)),
                                   "没上过表面": int(sum(1 for x in ge.tolist() if x not in voted and not observed[x])),
                                   "其他": int(sum(1 for x in ge.tolist() if x not in voted and observed[x]))}
            hid = np.unique([x for x in vnear[miss_v].tolist() if x >= 0 and lab_b[x] < 0 and not observed[x]])
            why = {"最近可见是背景表面": 0, "最近可见是本物体": 0, "最近可见是别的物体": 0, "5cm内没有可见高斯": 0}
            if len(hid):
                dd, nn = obs_tree.query(xyz[hid], k=1, distance_upper_bound=0.05)
                for dist_i, n_i in zip(dd, nn):
                    if not np.isfinite(dist_i):
                        why["5cm内没有可见高斯"] += 1
                        continue
                    k = g_inst[obs_idx[n_i]]
                    why["最近可见是本物体" if k == iid else "最近可见是背景表面" if k < 0 else "最近可见是别的物体"] += 1
            row["hidden_missing_gaussians"] = why
            # 修边对同一个实例做了什么
            gr = np.nonzero(lab_r == p.instance_id)[0]
            if not np.array_equal(gr, gp):
                cut, kept, fill = np.setdiff1d(gp, gr), np.intersect1d(gp, gr), np.setdiff1d(gr, gp)
                row["refine"] = {"剪掉": gkind(cut, int(iid), cls), "保留": gkind(kept, int(iid), cls),
                                 "补进": gkind(fill, int(iid), cls)}
                name = names[cls]
                if name in table:
                    box = np.sort(np.exp(table[name][0]) * args.tau + 2 * args.margin)[::-1]
                    ext = np.sort(robust_extents(coords[m].astype(np.float64)))[::-1]
                    row["gt_extent"] = ext.round(3).tolist()
                    row["box"] = box.round(3).tolist()
                    row["gt_over_box"] = float(np.max(ext / box))
            rows.append(row)
        print(scene, sum(r["scene"] == scene and r.get("found") for r in rows), flush=True)

    found = [r for r in rows if r.get("found")]
    summary = {"n_small": len(rows), "n_found": len(found)}
    for tag, sel in (("全部已找到", found), ("不含同类相邻", [r for r in found if r.get("same_class_covered", 0) <= 1])):
        tot_v = sum(r["n_vertices"] for r in sel)
        miss = {k: sum(r["miss"][k] for r in sel) for k in MISS}
        extra = {k: sum(r["extra"][k] for r in sel) for k in EXTRA}
        src = {k: sum(r["extra_source"][k] for r in sel) for k in ("投票成员", "没上过表面", "其他")}
        why = {k: sum(r["hidden_missing_gaussians"][k] for r in sel) for k in sel[0]["hidden_missing_gaussians"]}
        mem = {a: {k: sum(r["members"][a][k] for r in sel) for k in GKIND} for a in ("上过表面", "没上过表面")}
        summary[tag] = {"n": len(sel), "真值顶点": tot_v, "已预测": sum(r["predicted"] for r in sel),
                        "缺": miss, "多": extra, "多的来源": src, "缺的隐藏高斯为何没继承": why, "成员高斯": mem}
        print("  多的来源", src, "\n  缺的隐藏高斯", why, "\n  成员高斯", mem, flush=True)
        print(f"\n== {tag}（{len(sel)} 个物体，真值顶点 {tot_v}）", flush=True)
        print("  已预测", f"{summary[tag]['已预测'] / tot_v:.1%}")
        for k in MISS:
            print(f"  缺·{k:8s} {miss[k] / tot_v:6.1%}")
        for k in EXTRA:
            print(f"  多·{k:8s} {extra[k] / tot_v:6.1%}（相对真值顶点数）")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
