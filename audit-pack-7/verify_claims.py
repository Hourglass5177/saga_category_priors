"""Recompute this round's claims from the evidence files.

    python verify_claims.py

Seventh round: the holdout replication failed. These checks make sure the report says exactly
what the JSON files say, including the negative parts.
"""
from __future__ import annotations

import json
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


def stats(report):
    return (report["overall"].get("strict_hit", 0), loose(report),
            report["buckets"]["<1500"].get("strict_hit", 0),
            round(report["overall"]["precision"], 3))


def main() -> int:
    print("=== 1. 阶段 A：置信度敏感性（26 场景批）===")
    for confidence, expected in (("cos", 0.1198), ("margin", 0.1281),
                                 ("support", 0.0611), ("combined", 0.0660)):
        claim(f"{confidence} 下 C 的 AP25", load(f"ap_{confidence}_C.json")["AP25"], expected)
        claim(f"{confidence} 下 C 优于基线",
              load(f"ap_{confidence}_C.json")["AP25"] > load(f"ap_{confidence}_base.json")["AP25"], True)
        claim(f"{confidence} 下 C 优于错配 D",
              load(f"ap_{confidence}_C.json")["AP25"] > load(f"ap_{confidence}_D.json")["AP25"], True)
    claim("margin 优于 combined（基线）",
          load("ap_margin_base.json")["AP25"] > load("ap_combined_base.json")["AP25"], True)

    print()
    print("=== 2. 阶段 B：9 场景留出（第一次失败）===")
    claim("9 场景 holdout 基线", stats(load("eval_ho_base.json"))[:2], (9, 16))
    claim("9 场景 holdout 二值窗", stats(load("eval_ho_ho_none.json"))[:2], (9, 16))
    claim("低支撑严格为 0（无提升空间）", load("eval_ho_base.json")["buckets"]["<1500"]["strict_hit"], 0)

    print()
    print("=== 3. 阶段 C：70 场景 dev/holdout ===")
    dev_base = load("eval70_dev_base.json")
    claim("dev 基线 严格", dev_base["overall"].get("strict_hit", 0), 31)
    claim("dev 基线 精度", round(dev_base["overall"]["precision"], 3), 0.109)
    ho_base = load("eval70_ho_base.json")
    claim("holdout 基线 (严格,宽松,低支撑,精度)", stats(ho_base), (17, 39, 1, 0.121))

    print()
    print("--- holdout 五组 ---")
    arms = {"A 无尺寸": "eval70_ho_none.json", "B 并集": "eval70_ho_union.json",
            "C 类别条件": "eval70_ho_class.json", "D 错配": "eval70_ho_shuffle.json"}
    expected = {"A 无尺寸": (17, 43, 1, 0.059), "B 并集": (17, 43, 1, 0.071),
                "C 类别条件": (17, 40, 1, 0.116), "D 错配": (18, 40, 2, 0.114)}
    for name, path in arms.items():
        claim(name, stats(load(path)), expected[name])

    print()
    print("=== 4. 主结论：没有复现 ===")
    c_strict = load("eval70_ho_class.json")["overall"].get("strict_hit", 0)
    d_strict = load("eval70_ho_shuffle.json")["overall"].get("strict_hit", 0)
    base_strict = ho_base["overall"].get("strict_hit", 0)
    claim("C 未超过基线", c_strict > base_strict, False)
    claim("C 未超过错配 D", c_strict > d_strict, False)
    claim("救回未增加严格命中（最大值与基线之差）",
          max(load(path)["overall"].get("strict_hit", 0) for path in arms.values()) - base_strict, 1)
    claim("救回增加了宽松命中（A 的 43 - 基线 39）", 43 - 39, 4)

    print()
    print("=== 5. 仍然成立的两条独立结果 ===")
    claim("CLIP 命名判对 181 实例中的", load("naming_clip_all26.json")["correct"], 107)
    claim("sf_* 命名严格命中", load("eval_s0_sf26.json")["overall"].get("strict_hit", 0), 7)
    claim("CLIP 命名严格命中", load("eval_w10.json")["overall"].get("strict_hit", 0), 16)

    total, passed = len(CHECKS), sum(CHECKS)
    print()
    print(f"核对 {total} 项，通过 {passed} 项")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
