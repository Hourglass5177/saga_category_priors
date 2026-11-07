"""Figures for the prior-knowledge narrative: what the knowledge looks like and how far it works.

Three of the four figures read a saved result file. The SAM-V panel and the channel comparison
do not have a JSON anywhere -- those numbers live in two documents, so they are copied here with
the exact source section next to them. If either document is revised, this file must be revised
with it.

    priors v2          configs/baseline/metric-priors-train-v2.json      (size quantiles)
    channels            docs/类别尺寸知识评估.md  §二 表            (32-class top-1)
    smoothness          docs/长尾自动恢复.md      §特征表            (16-feature AUC)
    SAM-V               docs/审计材料.md          §4.3 表            (2D/3D probe)

    python tools/make_prior_figures.py --priors configs/baseline/metric-priors-train-v2.json \
        --output docs/figures
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
BLUE = "#3b6ea5"
RED = "#c0504d"
GREY = "#8c8c8c"
ORANGE = "#d9a441"

# docs/类别尺寸知识评估.md §二: top-1 over the 32-class vocabulary SAGA actually uses
CHANNELS = ["几何\n(尺寸+形状)", "语义通道", "几何\n+类别频次", "校准融合"]
OVERALL = [40.7, 43.9, 52.2, 61.5]
TAIL = [39.3, 17.9, 53.6, 42.9]

# docs/长尾自动恢复.md: AUC for separating a tail target's seed from ordinary candidates
FEATURES = [
    ("跨帧重观测次数", 0.626),
    ("局部形状 scattering", 0.595),
    ("尺寸似然", 0.542),
    ("SAM 自带 stability", 0.516),
    ("SAM 自带 predicted_iou", 0.505),
    ("连通性", 0.423),
    ("支持度（越大越像）", 0.302),
]

# docs/审计材料.md §4.3: SAM-V probes on 27 low-support instances
SAMV_2D = 14 / 27 * 100
SAMV_3D = 1 / 27 * 100
SAMV_SEED_NO_SIZE = 5 / 25 * 100
SAMV_SEED_SIZE = 11 / 25 * 100


def use_font() -> None:
    from matplotlib import font_manager

    if Path(FONT).is_file():
        font_manager.fontManager.addfont(FONT)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=FONT).get_name()
    plt.rcParams["axes.unicode_minus"] = False


def figure_prior_shape(priors_path: Path, output: Path) -> None:
    """The knowledge itself: how wide a class is along its longest axis."""
    payload = json.loads(priors_path.read_text(encoding="utf-8"))
    names = [str(name).lower() for name in payload["class_names"]]
    wanted = ["cup", "socket", "light switch", "remote", "key", "telephone", "vase",
              "lamp", "trash can", "book", "chair", "table"]
    rows = []
    for name in wanted:
        if name not in names:
            continue
        index = names.index(name)
        quantiles = np.asarray(payload["quantiles_log_dimensions"][index])
        low, mid, high = np.exp(quantiles[0]), np.exp(quantiles[1]), np.exp(quantiles[2])
        rows.append((name, low[0], mid[0], high[0]))
    rows.sort(key=lambda row: row[2])

    figure, axis = plt.subplots(figsize=(6.6, 3.6), dpi=200)
    for position, (name, low, mid, high) in enumerate(rows):
        axis.plot([low, high], [position, position], color=BLUE, linewidth=6, alpha=0.35,
                  solid_capstyle="round")
        axis.plot([mid], [position], "o", color=BLUE, markersize=6)
        axis.text(high * 1.06, position, f"{mid:.2f} m", va="center", fontsize=8, color="#333333")
    axis.set_yticks(range(len(rows)))
    axis.set_yticklabels([row[0] for row in rows], fontsize=9)
    axis.set_xscale("log")
    axis.set_xlabel("最长边（米，对数轴）")
    axis.set_title("每类物体一般有多大：5%–95% 区间（点=中位）", fontsize=11)
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="x", alpha=0.25)
    figure.tight_layout()
    figure.savefig(output / "fig_prior_shape.png")
    plt.close(figure)


def figure_channels(output: Path) -> None:
    """Does the knowledge work: same instances, four ways of naming them."""
    positions = np.arange(len(CHANNELS))
    width = 0.36
    figure, axis = plt.subplots(figsize=(6.6, 3.4), dpi=200)
    first = axis.bar(positions - width / 2, OVERALL, width, label="全部 467 个实例", color=GREY)
    second = axis.bar(positions + width / 2, TAIL, width, label="低支持 28 个（长尾）", color=RED)
    for bars in (first, second):
        for bar in bars:
            axis.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                      f"{bar.get_height():.1f}", ha="center", fontsize=8.5)
    axis.set_xticks(positions)
    axis.set_xticklabels(CHANNELS, fontsize=9)
    axis.set_ylabel("判类 top-1 (%)")
    axis.set_ylim(0, 72)
    axis.set_title("先验知识离线判类：几何在长尾上远胜语义", fontsize=11)
    axis.legend(frameon=False, fontsize=8.5)
    axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    figure.savefig(output / "fig_channels.png")
    plt.close(figure)


def figure_smoothness(output: Path) -> None:
    """Smoothness/shape signals: the best of them is barely above chance."""
    names = [row[0] for row in FEATURES][::-1]
    values = [row[1] for row in FEATURES][::-1]
    colours = [BLUE if value >= 0.55 else GREY for value in values]
    figure, axis = plt.subplots(figsize=(6.6, 3.2), dpi=200)
    bars = axis.barh(names, values, color=colours, height=0.6)
    for bar, value in zip(bars, values):
        axis.text(value + 0.008, bar.get_y() + bar.get_height() / 2, f"{value:.3f}",
                  va="center", fontsize=9)
    axis.axvline(0.5, color=RED, linestyle="--", linewidth=1)
    axis.text(0.508, len(names) - 0.75, "0.5 = 瞎猜", color=RED, fontsize=8.5)
    axis.set_xlim(0.25, 0.72)
    axis.set_xlabel("区分「长尾目标种子」与普通候选的 AUC")
    axis.set_title("平滑/形状类信号的真实判别力", fontsize=11)
    axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    figure.savefig(output / "fig_smoothness.png")
    plt.close(figure)


def figure_samv(output: Path) -> None:
    """SAM-V: strong in 2D, collapses when lifted to 3D, recoverable with a size constraint."""
    figure, axes = plt.subplots(1, 2, figsize=(9.0, 3.2), dpi=200)

    axis = axes[0]
    labels = ["SAM-V 二维\n(单点提示)", "同一掩码\n提到三维"]
    values = [SAMV_2D, SAMV_3D]
    bars = axis.bar(labels, values, color=[BLUE, RED], width=0.5)
    for bar, value, count in zip(bars, values, ["14/27", "1/27"]):
        axis.text(bar.get_x() + bar.get_width() / 2, value + 1.5,
                  f"{value:.0f}%\n{count}", ha="center", fontsize=9)
    axis.set_ylim(0, 68)
    axis.set_ylabel("IoU ≥ 0.25 的比例 (%)")
    axis.set_title("二维能分，提到三维就没了", fontsize=10)
    axis.spines[["top", "right"]].set_visible(False)

    axis = axes[1]
    labels = ["掩码种子\n固定半径", "掩码种子\n+ 类别尺寸约束"]
    values = [SAMV_SEED_NO_SIZE, SAMV_SEED_SIZE]
    bars = axis.bar(labels, values, color=[GREY, BLUE], width=0.5)
    for bar, value, count in zip(bars, values, ["5/25", "11/25"]):
        axis.text(bar.get_x() + bar.get_width() / 2, value + 1.5,
                  f"{value:.0f}%\n{count}", ha="center", fontsize=9)
    axis.set_ylim(0, 68)
    axis.set_title("但尺寸约束在「成型」这一步有效", fontsize=10)
    axis.spines[["top", "right"]].set_visible(False)

    figure.tight_layout()
    figure.savefig(output / "fig_samv.png")
    plt.close(figure)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--priors", type=Path,
                        default=Path("configs/baseline/metric-priors-train-v2.json"))
    parser.add_argument("--output", type=Path, default=Path("docs/figures"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    use_font()
    figure_prior_shape(args.priors, args.output)
    figure_channels(args.output)
    figure_smoothness(args.output)
    figure_samv(args.output)
    for name in ("fig_prior_shape", "fig_channels", "fig_smoothness", "fig_samv"):
        path = args.output / f"{name}.png"
        print(f"{path}  {path.stat().st_size // 1024} KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
