"""Assemble the overnight report from whatever the night produced.

Reads the artifacts written by the nightly chain and writes RESULTS.md next to
them. Missing artifacts are reported as such rather than crashing, because this
runs unattended and the morning must always find a readable summary.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

BASE = Path("/root/autodl-tmp/outputs")


def load(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as error:  # noqa: BLE001 - the report must survive anything
        return {"__error__": f"{type(error).__name__}: {error}"}


def table(rows, columns):
    head = "| " + " | ".join(columns) + " |\n|" + "|".join(["---"] * len(columns)) + "|\n"
    return head + "".join("| " + " | ".join(str(row.get(c, "")) for c in columns) + " |\n"
                          for row in rows)


def main() -> int:
    out = BASE / "nightly"
    out.mkdir(parents=True, exist_ok=True)
    coverage = load(BASE / "mask-coverage.json")
    probe = load(out / "crop-probe.json")
    probe32 = load(out / "crop-probe-32.json")

    lines = ["# 夜间自动实验报告", ""]
    lines.append(f"生成时间：`{' '.join(str(__import__('datetime').datetime.now()).split()[:2])}`")
    lines.append("")

    lines.append("## 1. 覆盖检查（已完成的阶段 0）")
    if "rows" in coverage:
        lines.append(f"- 目标：{coverage.get('targets')} 个低支持 SAGA20 实例")
        lines.append(f"- 有 ≥0.5 检测掩码覆盖：**{coverage.get('covered_at_0_5')}** "
                     f"（{coverage.get('fraction_covered')}）")
        lines.append(f"- 覆盖且类别正确：{coverage.get('covered_and_class_match')}")
    else:
        lines.append(f"缺失：{coverage}")
    lines.append("")

    lines.append("## 2. 裁剪尺度 SAM 自动掩码探针（今晚核心）")
    if "rows" in probe:
        lines.append(f"- 处理目标：{probe.get('targets')}，其中可探针 {probe.get('probed')}，"
                     f"不可见 {probe.get('not_visible')}")
        lines.append(f"- 裁剪后覆盖率 ≥0.5：**{probe.get('covered_after')}** "
                     f"（修复率 {probe.get('repair_rate')}）")
        lines.append(f"- 覆盖率中位数：{probe.get('median_before')} → {probe.get('median_after')}")
        lines.append(f"- 提升后与 GT 的 IoU ≥0.25：**{probe.get('lift_hit25')}** "
                     f"（IoU 中位数 {probe.get('median_lift')}）")
        rows = [r for r in probe["rows"] if r.get("status") == "probed"]
        rows.sort(key=lambda r: -(r.get("lift_iou") or 0))
        lines.append("")
        lines.append("逐实例（按提升后 IoU 排序）：")
        lines.append("")
        lines.append(table(rows[:20], ["scene", "instance", "class_name", "support",
                                       "coverage_before", "coverage_after",
                                       "lift_iou", "lift_members"]))
    else:
        lines.append(f"缺失：{probe}")
    lines.append("")

    lines.append("## 3. 高采样复验（points_per_side=32）")
    if "rows" in probe32:
        lines.append(f"- 修复率 {probe32.get('repair_rate')}，IoU≥0.25 "
                     f"{probe32.get('lift_hit25')} 个，IoU 中位数 {probe32.get('median_lift')}")
    else:
        lines.append("未完成或缺失。")
    lines.append("")

    lines.append("## 4. 既有结论参考（不需要重查）")
    lines.append(table([
        {"项目": "B0（十阈值 mAP50:95）", "值": "4.8225%（AP50 12.29%，AP25 18.05%）"},
        {"项目": "SAGA20 内 GT 实例", "值": "467 个，82% 以背景告终"},
        {"项目": "<1500 支持的实例", "值": "28 个，B0 recall@25 = 0，100% 死在聚类"},
        {"项目": "v2 掩码驱动回收", "值": "187 新实例，2 个 ≥0.25，精度 ~1.6%"},
        {"项目": "v3 语义簇+裁剪SAM", "值": "1,340 新实例，1 个 ≥0.25，精度@0.10 5.15%"},
        {"项目": "导出阶段丢弃", "值": "1,942 个大簇(≥1500) + 72 个小簇，小簇中 0 个合格"},
    ], ["项目", "值"]))
    lines.append("")

    lines.append("## 5. 明早要做的判断")
    repair = probe.get("repair_rate") if "rows" in probe else None
    hits = probe.get("lift_hit25") if "rows" in probe else None
    if repair is None:
        lines.append("- 探针未产出，先看 `probe.log` 的报错再决定。")
    elif repair >= 0.5 and (hits or 0) >= 3:
        lines.append(f"- 修复率 {repair}、端到端命中 {hits} 个 → **裁剪尺度的 SAM 自动掩码可以补上检测缺口**。"
                     "下一步把它接成候选来源，在 20 个含低支持实例的场景上跑，再走合并与逐实例评价。")
    elif repair >= 0.5:
        lines.append(f"- 修复率 {repair} 但端到端只有 {hits} 个命中 → 掩码盖住了目标，**问题在三维提升**，"
                     "转支线 B（alpha 级 G2 + 整体性判据）。")
    else:
        lines.append(f"- 修复率只有 {repair} → 裁剪也救不回，长尾受限于重建/渲染本身，"
                     "收束为阴性结论，把量化证据整理给老师。")
    lines.append("")

    path = out / "RESULTS.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
