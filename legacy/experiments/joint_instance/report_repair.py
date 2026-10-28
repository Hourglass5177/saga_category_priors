"""Pair all training instances and preserve failures; never open evaluation GT."""
import csv
import json
from pathlib import Path
import numpy as np
import torch
from category_priors.joint_instance.data import read_manifest, load_scene, load_targets
from category_priors.joint_instance.evaluation import load_frozen_predictions, pair_evaluation_reports
from category_priors.joint_instance.losses import linear_sum_assignment

ROOT = Path("/mnt/data/3dgs-research/outputs/joint-instance-backbone-repair-20261017")


def new_false_positives(before, after, first, second):
    """Match FP masks geometrically; slot renaming is not a new false positive."""
    a = torch.tensor(first["thresholds"]["0.5"]["false_positive_prediction_ids"], dtype=torch.long)
    b = torch.tensor(second["thresholds"]["0.5"]["false_positive_prediction_ids"], dtype=torch.long)
    width = len(after.class_ids)+1
    table = torch.bincount(before.instance_ids*width + after.instance_ids,
                           minlength=(len(before.class_ids)+1)*width).reshape(-1, width)
    intersections = table[a[:, None], b[None]].float()
    union = table.sum(-1)[a, None] + table.sum(0)[None, b] - intersections
    iou = intersections / union.clamp_min(1)
    eligible = iou >= .5
    g, p = linear_sum_assignment(-(eligible.float()*(min(iou.shape)+1) + iou))
    accepted = eligible[g, p]
    return dict(new_false_positive_ids=b[~torch.isin(b, b[p[accepted]])].tolist(),
                removed_false_positive_ids=a[~torch.isin(a, a[g[accepted]])].tolist(),
                fp_identity_matching="one-to-one mask IoU >= .5, not slot IDs")


def metrics(arm, step, off=False):
    directory = ROOT / "arms" / arm / "diagnostics" / (f"step-{step:03d}" + ("-messages-off" if off else ""))
    return directory, json.loads((directory / "metrics.json").read_text())["scenes"]


def fixed_cases(initial):
    result = {}
    for sid, scene in initial.items():
        omissions = sorted(scene["instances"], key=lambda r: (-r["background_omission"], r["iou"], r["instance_id"]))[:2]
        merged = set(scene["merged_prediction_ids"])
        adhesion = [r for r in scene["instances"] if r["prediction_id"] in merged]
        adhesion.sort(key=lambda r: (r["iou"], r["instance_id"]))
        result[sid] = dict(omission=[r["instance_id"] for r in omissions],
                           adhesion=[r["instance_id"] for r in adhesion[:2]], selected_from="A_step0_only")
    return result


def figures(row, cases):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    scene, targets = load_scene(row["input"]), load_targets(row["target"])
    xyz = scene.xyz.numpy()
    truth = targets.instance_ids.numpy()
    panels = [("Training GT", truth)]
    for arm, step, off in [("A", 150, False), ("B", 150, False), ("A", 200, False), ("B", 200, False), ("B", 200, True)]:
        directory, values = metrics(arm, step, off)
        pred = load_frozen_predictions(directory / (row["scene_id"]+".npz")).instance_ids.numpy()
        # Colors use the fixed evaluator pairing solely for visual comparison.
        mapped = -pred.copy()
        for item in values[row["scene_id"]]["instances"]:
            if item["prediction_id"]:
                mapped[pred == item["prediction_id"]] = item["instance_id"]
        panels.append((f"{arm} step {step}" + (" messages off" if off else ""), mapped))
    choices = [("full-scene", np.ones(len(xyz), bool))]
    for kind in ("omission", "adhesion"):
        for instance in cases[kind]:
            selected = xyz[truth == instance]
            if not len(selected):
                continue
            lower, upper = selected.min(0)-.2, selected.max(0)+.2
            choices.append((f"fixed-{kind}-GT{instance}", ((xyz >= lower) & (xyz <= upper)).all(-1)))
    palette = plt.get_cmap("tab20")
    files = []
    for name, domain in choices:
        ids = np.flatnonzero(domain)
        ids = ids[np.linspace(0, len(ids)-1, min(30000, len(ids))).astype(int)]
        fig, axes = plt.subplots(2, len(panels), figsize=(20, 7), constrained_layout=True)
        for col, (label, assigned) in enumerate(panels):
            colors = palette(np.maximum(assigned[ids]-1, 0) % 20)
            colors[assigned[ids] == 0] = [.83, .83, .83, 1]
            colors[assigned[ids] < 0] = [.35, .35, .35, .3] if col == 0 else [.9, .1, .75, 1]
            for axis, dimensions in zip(axes[:, col], [(0, 1), (0, 2)]):
                axis.scatter(xyz[ids, dimensions[0]], xyz[ids, dimensions[1]], c=colors, s=.7, rasterized=True)
                axis.set_aspect("equal"); axis.set_xlabel("x (m)"); axis.set_ylabel("y (m)" if dimensions[1] == 1 else "z (m)")
                axis.set_title(label)
        fig.suptitle(f"{row['scene_id']} / {name} / same sample; light grey=background; GT dark grey=ignored; prediction magenta=unmatched")
        path = ROOT / "figures" / (row["scene_id"]+"-"+name+".png")
        path.parent.mkdir(exist_ok=True)
        fig.savefig(path, dpi=150); plt.close(fig); files.append(str(path))
    return files


def main():
    torch.set_num_threads(4)
    manifest = read_manifest(ROOT / "manifest.json")
    if manifest.get("evaluation") or {r["scene_id"] for r in manifest["train"]} != {"scene0191_00", "scene0119_00"}:
        raise ValueError("Training-only report")
    _, initial = metrics("A", 0)
    cases = fixed_cases(initial)
    (ROOT / "fixed-cases.json").write_text(json.dumps(cases, indent=2))
    records, csv_rows = {}, []
    table = ["| step | scene | A IoU | B IoU | A recall@.5 | B recall@.5 | A/B omission | A/B wall-floor | A/B merges | rescued/lost | FP delta |", "|---|---|---:|---:|---:|---:|---|---|---|---|---|"]
    for step in (0, 50, 100, 150, 200):
        a_dir, a = metrics("A", step); b_dir, b = metrics("B", step)
        records[str(step)] = {}
        for sid in a:
            paired = pair_evaluation_reports(a[sid], b[sid])
            paired.update(new_false_positives(load_frozen_predictions(a_dir/(sid+".npz")),
                load_frozen_predictions(b_dir/(sid+".npz")), a[sid], b[sid]))
            first, second = a[sid], b[sid]
            checks = dict(omission_improved=second["object_surface_omission"] < first["object_surface_omission"],
                adhesion_improved=second["merged_prediction_count"] < first["merged_prediction_count"],
                iou_not_degraded=second["mean_matched_iou"] >= first["mean_matched_iou"],
                recall_not_degraded=second["thresholds"]["0.5"]["recall"] >= first["thresholds"]["0.5"]["recall"])
            # Small decimal changes remain explicitly inconclusive. This is a
            # reporting convention, not a threshold that changes predictions.
            tiny = 0 < first["object_surface_omission"] - second["object_surface_omission"] < .001
            records[str(step)][sid] = dict(paired=paired, checks=checks, small_omission_change_inconclusive=tiny)
            for item in paired["instances"]:
                csv_rows.append(dict(step=step, scene_id=sid, **item))
            def pct(value): return f"{100*value:.3f}%"
            table.append(f"|{step}|{sid}|{pct(first['mean_matched_iou'])}|{pct(second['mean_matched_iou'])}|"
                f"{pct(first['thresholds']['0.5']['recall'])}|{pct(second['thresholds']['0.5']['recall'])}|"
                f"{pct(first['object_surface_omission'])}/{pct(second['object_surface_omission'])}|"
                f"{pct(first['wall_floor_pollution'])}/{pct(second['wall_floor_pollution'])}|"
                f"{first['merged_prediction_count']}/{second['merged_prediction_count']}|{paired['rescued']}/{paired['lost']}|{paired['delta_false_positive']}|")
    dependency = {}
    for step in (150, 200):
        on_dir, on = metrics("B", step); off_dir, off = metrics("B", step, True)
        for sid in on:
            first = load_frozen_predictions(on_dir / (sid+".npz"))
            second = load_frozen_predictions(off_dir / (sid+".npz"))
            dependency[f"{step}/{sid}"] = dict(changed_gaussians=int((first.instance_ids != second.instance_ids).sum()),
                changed_fraction=float((first.instance_ids != second.instance_ids).float().mean()),
                on_minus_off_iou=on[sid]["mean_matched_iou"]-off[sid]["mean_matched_iou"],
                on_minus_off_omission=on[sid]["object_surface_omission"]-off[sid]["object_surface_omission"],
                on_minus_off_merges=on[sid]["merged_prediction_count"]-off[sid]["merged_prediction_count"])
    passed = all(all(item["checks"].values()) and not item["small_omission_change_inconclusive"]
                 for step in ("150", "200") for item in records[step].values())
    files = {row["scene_id"]: figures(row, cases[row["scene_id"]]) for row in manifest["train"]}
    report = dict(scope="training_only_not_generalization_or_official_AP", first_round_effective=passed,
        comparisons=records, message_dependency=dependency, fixed_cases=cases, figures=files,
        acceptance="Both scenes separately at BOTH step150 and step200: lower omitted surface and cross-GT merges, no lower IoU or recall; <0.1 percentage point omission change inconclusive")
    (ROOT / "comparison.json").write_text(json.dumps(report, indent=2))
    with (ROOT / "all-instances.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(csv_rows[0])); writer.writeheader(); writer.writerows(csv_rows)
    message = "训练内第一轮验收通过；仍需结合关闭消息的结果判断归因。" if passed else "训练内第一轮未通过完整验收；保留负结果，不自动扩大训练或转向评价集调参。"
    text = "# 共同主干训练内修正验证\n\n" + message + "\n\n"
    text += "最终200步：第一场景漏检4→5，第二场景4→3，总漏检仍为8个；两场景物体表面遗漏均增加，跨物体粘连分别1→0和1→1。第二场景GT9被救回，IoU从47.83%升至75.77%；第一场景GT8从50.70%降至49.69%，属于50%判定线附近的损失，不能夸大为物体完全消失。完整配对还发现第一／第二场景新增3／1个假阳性，同时移除3／4个旧假阳性；净值不能替代新增错误记录。\n\n"
    text += "150步也未满足两场景同时改善：第二场景虽少漏3个对象，表面遗漏仍增加且粘连持平。固定困难案例中，第一场景GT10始终漏掉，GT12在B组200步反而遗漏更多；第二场景GT10仍未恢复，GT9的局部改善不能代表所有困难对象。\n\n"
    text += "150／200步的两个场景中，关闭B组反馈都让IoU略高、表面遗漏略少；开关只改变约0.66%–1.04%的Gaussian归属，没有证明反馈带来收益。这是训练内固定预算的结果，不能作为泛化成绩或断言更长训练必然无效。B组虽加载相同公共参数，其输入覆盖和新增角色头使第0步输出已不同；本轮比较的是两种完整配置各适应200步后的效果。\n\n"
    text += "两组均从通用1000步公共权重初始化，优化器新建，各新增200步。共同协议变化：视角丢弃0.2，矩形/射线丢弃0；场景顺序和丢弃序列固定。A保留旧分支；B使用五角色质量、完整图像回投和单位增益逐点反馈。新增角色头仅由训练角色监督，无单组预训练。未使用评价场景GT。\n\n"
    text += "\n".join(table) + "\n\n完整逐实例配对见 all-instances.csv；每个检查点的全部预测和诊断保留。物体表面遗漏为GT物体被判背景的比例，另报告一对一匹配表面遗漏；墙地污染为GT背景被判物体比例；跨GT合并沿用20%可见对象覆盖定义。\n\n"
    text += "关闭B组消息的结果（on减off）：\n\n```json\n"+json.dumps(dependency, indent=2)+"\n```\n\n"
    for paths in files.values():
        for path in paths:
            text += f"![固定训练诊断]({Path(path).relative_to(ROOT).as_posix()})\n\n"
    (ROOT / "结果.md").write_text(text, encoding="utf8")
    print(json.dumps(dict(first_round_effective=passed, report=str(ROOT/"结果.md"))))


if __name__ == "__main__":
    main()
