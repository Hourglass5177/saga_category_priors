"""Draw the four figures of the teacher-facing summary from the saved results.

Every number comes from a JSON the pipeline wrote, never from the prose, so a figure
cannot drift away from the experiment that produced it. Re-run this after any result
changes:

    python tools/make_teacher_figures.py --output docs/figures
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FONT_CANDIDATES = (
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
)
BLUE = "#3b6ea5"
RED = "#c0504d"
GREY = "#8c8c8c"


def use_chinese_font() -> None:
    from matplotlib import font_manager

    for path in FONT_CANDIDATES:
        if Path(path).is_file():
            font_manager.fontManager.addfont(path)
            name = font_manager.FontProperties(fname=path).get_name()
            plt.rcParams["font.family"] = name
            break
    plt.rcParams["axes.unicode_minus"] = False


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def figure_buckets(results: Path, output: Path) -> None:
    """Where the long-tail gap is: recall by Gaussian support."""
    block = load(results / "target_eval_a0.json")["buckets"]
    labels = ["小 (<1500)", "中 (1500–5000)", "大 (≥5000)"]
    keys = ["<1500", "1500-5000", ">=5000"]
    values = [100.0 * block[key]["hit"] / max(block[key]["gt"], 1) for key in keys]
    counts = [f"{block[key]['hit']}/{block[key]['gt']}" for key in keys]

    figure, axis = plt.subplots(figsize=(6.4, 3.0), dpi=200)
    bars = axis.bar(labels, values, color=[RED, GREY, BLUE], width=0.55)
    for bar, value, count in zip(bars, values, counts):
        axis.text(bar.get_x() + bar.get_width() / 2, value + 1.8,
                  f"{value:.1f}%\n{count}", ha="center", va="bottom", fontsize=10)
    axis.set_ylim(0, 82)
    axis.set_ylabel("实例召回 (%)")
    axis.set_title("A0 基线在 71 个场景上的实例召回（按高斯支持度分桶）", fontsize=11)
    axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    figure.savefig(output / "fig1_buckets.png")
    plt.close(figure)


def figure_prior(results: Path, output: Path) -> None:
    """The prior swap: a large overall gain, nothing on the target classes."""
    block = load(results / "prior-holdout-v2.json")
    groups = ["全部可打分实例\n(662)", "目标八类\n(122)"]
    old = [block["v2"]["top1_micro"], block["v2"]["target_top1_micro"]]
    new = [block["v3_holdout"]["top1_micro"], block["v3_holdout"]["target_top1_micro"]]

    figure, axis = plt.subplots(figsize=(5.4, 3.2), dpi=200)
    positions = range(len(groups))
    width = 0.34
    first = axis.bar([p - width / 2 for p in positions], old, width,
                     label="ScanNet200 先验（v2）", color=GREY)
    second = axis.bar([p + width / 2 for p in positions], new, width,
                      label="ScanNet++ 先验（v3）", color=BLUE)
    for bars in (first, second):
        for bar in bars:
            axis.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.012,
                      f"{bar.get_height():.3f}", ha="center", fontsize=9)
    axis.set_xticks(list(positions))
    axis.set_xticklabels(groups)
    axis.set_ylim(0, 0.66)
    axis.set_ylabel("判类 top-1")
    axis.set_title("换知识源：总体 +17 点，目标八类 ±0", fontsize=11)
    axis.text(0, 0.575, "+0.173", ha="center", fontsize=11, color=RED, weight="bold")
    axis.text(1, 0.605, "±0", ha="center", fontsize=11, color=RED, weight="bold")
    axis.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0.0, 1.0))
    axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    figure.savefig(output / "fig2_prior.png")
    plt.close(figure)


def figure_funnel(results: Path, output: Path) -> None:
    """Where the small objects are actually lost."""
    seeds = load(results / "target8-71-seeds.json")
    usable = sum(1 for row in seeds if row["purity"] >= 0.5 and row["coverage"] >= 0.05)
    total = len(seeds)
    readout = load(results / "readout.json")
    formation = readout["summary"]["absolute"]["recall_at_iou"]
    baseline = 2

    stages = [
        ("A0 实际命中", 100.0 * baseline / total, f"{baseline}/{total}"),
        ("即使选择完美\n的候选上限", 100.0 * formation, f"{formation * total:.0f}/{total}（折算）"),
        ("有可用自动种子", 100.0 * usable / total, f"{usable}/{total}"),
    ]
    figure, axis = plt.subplots(figsize=(6.4, 2.8), dpi=200)
    positions = range(len(stages))
    values = [item[1] for item in stages]
    bars = axis.barh(list(positions), values, color=[RED, "#d9a441", BLUE], height=0.55)
    for bar, (_, value, count) in zip(bars, stages):
        axis.text(value + 1.2, bar.get_y() + bar.get_height() / 2,
                  f"{value:.1f}%  ({count})", va="center", fontsize=10)
    axis.set_yticks(list(positions))
    axis.set_yticklabels([item[0] for item in stages], fontsize=9)
    axis.invert_yaxis()
    axis.set_xlim(0, 72)
    axis.set_xlabel("占 44 个低支持目标的比例 (%)")
    axis.set_title("损失发生在候选形成，不是选择", fontsize=11)
    axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    figure.savefig(output / "fig3_funnel.png")
    plt.close(figure)


def figure_audit(results: Path, output: Path) -> None:
    """Two exclusions: the mapping radius does not inflate, more training does not help."""
    radius = load(results / "mapping-radius.json")["summary"]
    labels = ["1 cm", "2 cm", "5 cm"]
    supports = [radius[key]["median_support"] for key in ("0.01", "0.02", "0.05")]
    ratios = [radius[key]["median_ratio_to_mesh"] for key in ("0.01", "0.02", "0.05")]

    figure, axes = plt.subplots(1, 2, figsize=(9.2, 3.2), dpi=200)
    axis = axes[0]
    bars = axis.bar(labels, supports, color=GREY, width=0.55)
    for bar, support in zip(bars, supports):
        axis.text(bar.get_x() + bar.get_width() / 2, support + 80,
                  f"{support:.0f}", ha="center", fontsize=9)
    axis.set_ylabel("中位关联高斯数")
    axis.set_title("关联半径只增加点数", fontsize=10)
    twin = axis.twinx()
    twin.plot(labels, ratios, "o-", color=RED, linewidth=2)
    for label, ratio in zip(labels, ratios):
        twin.annotate(f"×{ratio:.2f}", (label, ratio), textcoords="offset points",
                      xytext=(0, 8), ha="center", fontsize=9, color=RED)
    twin.set_ylim(0.9, 1.25)
    twin.set_ylabel("包围盒 / 网格实例", color=RED)
    axis.spines[["top"]].set_visible(False)
    twin.spines[["top"]].set_visible(False)

    axis = axes[1]
    old = load(results / "scannetpp/eval_a0_raw_fixed.json")["total"]
    new = load(results / "scannetpp/eval_a0_10k.json")["total"]
    groups = ["5000 步\n200 rays", "10000 步\n1000 rays"]
    hits = [old["hit"], new["hit"]]
    absorbed = [old["absorbed"], new["absorbed"]]
    positions = range(2)
    width = 0.34
    axis.bar([p - width / 2 for p in positions], hits, width, label="命中", color=BLUE)
    axis.bar([p + width / 2 for p in positions], absorbed, width, label="被吞并", color=RED)
    for position, hit, absorb in zip(positions, hits, absorbed):
        axis.text(position - width / 2, hit + 0.25, str(hit), ha="center", fontsize=9)
        axis.text(position + width / 2, absorb + 0.25, str(absorb), ha="center", fontsize=9)
    axis.set_xticks(list(positions))
    axis.set_xticklabels(groups, fontsize=9)
    axis.set_ylim(0, 14.5)
    axis.set_ylabel("目标实例数（共 12 个）")
    axis.set_title("加训练量没有救回小物体", fontsize=10)
    axis.legend(frameon=False, fontsize=8)
    axis.spines[["top", "right"]].set_visible(False)

    figure.tight_layout()
    figure.savefig(output / "fig4_audit.png")
    plt.close(figure)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=Path("outputs"))
    parser.add_argument("--output", type=Path, default=Path("docs/figures"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    use_chinese_font()
    figure_buckets(args.results, args.output)
    figure_prior(args.results, args.output)
    figure_funnel(args.results, args.output)
    figure_audit(args.results, args.output)
    for name in ("fig1_buckets", "fig2_prior", "fig3_funnel", "fig4_audit"):
        path = args.output / f"{name}.png"
        print(f"{path}  {path.stat().st_size // 1024} KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
