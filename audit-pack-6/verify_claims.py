"""Recompute this round's claims from the evidence files.

    python verify_claims.py

Sixth round: the front of operating points produced by rescuing noise blobs, plus the
negative controls that motivated the pivot.
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

EVIDENCE = Path(__file__).resolve().parent / "evidence"
CHECKS: list[bool] = []


def load(name):
    return json.loads((EVIDENCE / name).read_text(encoding="utf-8"))


def claim(label, actual, expected):
    ok = actual == expected
    CHECKS.append(ok)
    print(f"[{'OK ' if ok else 'MISMATCH'}] {label}: 实际 {actual}，报告写 {expected}")


def loose(report):
    return sum(row["hit"] for row in report["buckets"].values())


def small(report, key):
    return report["buckets"]["<1500"].get(key, 0)


def main() -> int:
    print("=== 1. 前沿：三个工作点 ===")
    base, m100, m200 = load("eval_tile0.8_clip.json"), load("eval_strict_clip.json"), load("eval_tight_clip.json")
    claim("基线 严格", base["overall"].get("strict_hit", 0), 32)
    claim("基线 宽松", loose(base), 55)
    claim("基线 小目标宽松", small(base, "hit"), 21)
    claim("m100 严格", m100["overall"].get("strict_hit", 0), 38)
    claim("m100 精度", round(m100["overall"]["precision"], 3), 0.093)
    claim("m200 严格", m200["overall"].get("strict_hit", 0), 36)
    claim("m200 宽松", loose(m200), 60)
    claim("m200 精度", round(m200["overall"]["precision"], 3), 0.115)
    claim("m200 小目标严格", small(m200, "strict_hit"), 13)

    print()
    print("=== 2. 只救回、不重命名（类别由尺寸先验给）===")
    rescue_only = load("eval_rescue_r15_m80.json")
    claim("救回但先验定类 严格", rescue_only["overall"].get("strict_hit", 0), 32)
    claim("救回但先验定类 小目标宽松", small(rescue_only, "hit"), 28)

    print()
    print("=== 3. 间隔过滤是错的方向 ===")
    gap = load("eval_gap_clip.json")
    claim("有间隔 严格", gap["overall"].get("strict_hit", 0), 33)
    claim("有间隔 精度", round(gap["overall"]["precision"], 3), 0.106)
    claim("无间隔 严格更高", load("eval_rescue_clip.json")["overall"].get("strict_hit", 0) == 38, True)

    print()
    print("=== 4. 六种'改已有实例'的做法（阴性对照）===")
    claim("A 同类别合并 严格", load("eval_A.json")["overall"].get("strict_hit", 0), 16)
    claim("B 尺度仲裁 严格", load("eval_namingB.json")["overall"].get("strict_hit", 0), 22)
    claim("C 按类阈值 k=0.25 严格", load("eval_cck025.json")["overall"].get("strict_hit", 0), 23)
    claim("C 曲线单调下降",
          [load(f"eval_cck{k}.json")["overall"].get("strict_hit", 0) for k in ("025", "05", "075")] == [23, 18, 14],
          True)
    claim("D 类别尺度 class 严格", load("eval_csc_class.json")["overall"].get("strict_hit", 0), 25)
    claim("D 对比 global 严格", load("eval_csc_global.json")["overall"].get("strict_hit", 0), 25)

    print()
    print("=== 5. 结构先验的错配对照 ===")
    for mode, span, eta in (("fixed", 0.050, 0.001), ("class", 0.204, 0.009), ("shuffled", 0.168, 0.009)):
        report = load(f"struct_{mode}.json")
        median_span = statistics.median(row["span"] for row in report["scenes"])
        median_eta = statistics.median(row["eta2"] for row in report["scenes"])
        claim(f"结构 {mode} 中位跨度", round(median_span, 3), span)
        claim(f"结构 {mode} 中位 eta2", round(median_eta, 3), eta)

    print()
    print("=== 6. 命名来源（前一轮的基线，仍然成立）===")
    claim("sf_* 命名 严格", load("eval_s0_sf26.json")["overall"].get("strict_hit", 0), 7)
    claim("CLIP 命名 严格", load("eval_w10.json")["overall"].get("strict_hit", 0), 16)
    claim("CLIP 命名判对实例数", load("naming_clip_all26.json")["correct"], 107)

    total, passed = len(CHECKS), sum(CHECKS)
    print()
    print(f"核对 {total} 项，通过 {passed} 项")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
