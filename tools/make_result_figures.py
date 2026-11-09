"""Three summary figures for the write-up.

Every number here is copied from an evaluation artifact, not recomputed:

* ``fig_result_progress.png``   -- 26 scenes, targets found per support bucket, three configs
                                   (``eval_old_6``+``eval_old_20``, ``eval_amg_6``+``eval_amg_20``,
                                   ``eval_tile_amg_26``);
* ``fig_precision_frontier.png``-- 6 scenes, precision against small-target recall for the four
                                   operating points (``eval_tile_amg_6``, ``eval_merged_6``,
                                   ``eval_tile2.5``, ``eval_tile3.5``);
* ``fig_prior_by_class.png``    -- class naming per class, semantic vs fused
                                   (``outputs/prior_class_eval.json``).

    python tools/make_result_figures.py --output-dir docs/figures
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
if Path(FONT_PATH).is_file():
    from matplotlib import font_manager

    font_manager.fontManager.addfont(FONT_PATH)
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=FONT_PATH).get_name()
plt.rcParams["axes.unicode_minus"] = False

# ---- numbers copied from the artifacts named above -------------------------------
# 26 scenes: (small hit / 44, mid hit / 43, large hit / 17)
PROGRESS = [
    ("原始管线\n(类别掩码特征)", 2, 5, 10, 0.35),
    ("换监督源\n(SAM 自动掩码)", 5, 22, 12, 0.27),
    ("换监督源 + 1.5m 分块", 17, 21, 14, 0.176),
]
TOTALS = (44, 43, 17)
# 6 scenes, all four measured on the same predictions
FRONTIER = [
    ("tile 1.5", 11, 0.187),
    ("tile 1.5 + 合并", 11, 0.207),
    ("tile 2.5", 6, 0.262),
    ("tile 3.5", 3, 0.346),
]


def result_progress(path: Path) -> None:
    labels = [row[0] for row in PROGRESS]
    buckets = ["小目标 (<1500)", "中目标 (1500-5000)", "大物体 (>=5000)"]
    colours = ["#4C72B0", "#DD8452", "#55A868"]
    width = 0.26
    x = np.arange(len(labels))
    figure, axes = plt.subplots(figsize=(9.2, 5.2))
    for index, (bucket, total, colour) in enumerate(zip(buckets, TOTALS, colours)):
        values = [row[index + 1] / total * 100 for row in PROGRESS]
        bars = axes.bar(x + (index - 1) * width, values, width, label=bucket, color=colour)
        for bar, row in zip(bars, PROGRESS):
            axes.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.2,
                      f"{row[index + 1]}/{total}", ha="center", fontsize=9)
    axes.set_xticks(x)
    axes.set_xticklabels(labels, fontsize=10)
    axes.set_ylabel("找到的目标占比 (%)")
    axes.set_title("26 个场景：每一步各自解决了一个瓶颈，合起来才有效", fontsize=12)
    axes.legend(fontsize=9)
    axes.set_ylim(0, 100)
    axes.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def precision_frontier(path: Path) -> None:
    figure, axes = plt.subplots(figsize=(7.4, 5.0))
    hits = [row[1] for row in FRONTIER]
    precision = [row[2] for row in FRONTIER]
    order = np.argsort(hits)
    axes.plot([hits[i] for i in order], [precision[i] for i in order],
              "--", color="#999999", zorder=1)
    for name, hit, value in FRONTIER:
        colour = "#C44E52" if name == "tile 1.5 + 合并" else "#4C72B0"
        axes.scatter(hit, value, s=110, color=colour, zorder=2)
        axes.annotate(f"{name}\n{hit}/21, 精度 {value:.3f}", (hit, value),
                      textcoords="offset points", xytext=(8, 8), fontsize=9)
    axes.set_xlabel("小目标命中数（6 场景，共 21 个）")
    axes.set_ylabel("精度（预测实例中匹配上真值的比例）")
    axes.set_title("精度是拿小目标召回换来的，没有免费的精度", fontsize=12)
    axes.grid(alpha=0.25)
    axes.set_xlim(1, 13)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def prior_by_class(path: Path, evaluation: Path) -> None:
    payload = json.loads(evaluation.read_text(encoding="utf-8"))
    per_class = payload["per_class"]
    items = [(name, value["n"], value["correct_semantic"], value["correct_fused"])
             for name, value in per_class.items() if value["n"] >= 3][:8]
    labels = [f"{name}\n(n={n})" for name, n, _, _ in items]
    semantic = [row[2] / row[1] * 100 for row in items]
    fused = [row[3] / row[1] * 100 for row in items]
    x = np.arange(len(items))
    figure, axes = plt.subplots(figsize=(9.4, 4.8))
    axes.bar(x - 0.2, semantic, 0.4, label="只用语义特征", color="#8C8C8C")
    axes.bar(x + 0.2, fused, 0.4, label="尺寸先验 + 融合", color="#C44E52")
    for position, (_, n, s, f) in enumerate(items):
        axes.text(position - 0.2, semantic[position] + 1.5, f"{s}", ha="center", fontsize=9)
        axes.text(position + 0.2, fused[position] + 1.5, f"{f}", ha="center", fontsize=9)
    axes.set_xticks(x)
    axes.set_xticklabels(labels, fontsize=9)
    axes.set_ylabel("类别判对的比例 (%)")
    axes.set_title(f"尺寸先验只在“尺寸有辨识度”的类别上有效（总计 {payload['correct_semantic']}"
                   f"/{payload['instances']} → {payload['correct_fused']}/{payload['instances']}）",
                   fontsize=11)
    axes.legend(fontsize=9)
    axes.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prior-eval", type=Path,
                        default=Path("/mnt/data/3dgs-research/project/work/scale/outputs/prior_class_eval.json"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    result_progress(args.output_dir / "fig_result_progress.png")
    precision_frontier(args.output_dir / "fig_precision_frontier.png")
    prior_by_class(args.output_dir / "fig_prior_by_class.png", args.prior_eval)
    print(json.dumps({"figures": 3}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
