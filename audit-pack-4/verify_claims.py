"""Recompute this round's claims from the evidence files.

    python verify_claims.py

Every check reads a JSON in ``evidence/`` and compares it with the number printed in the report.
The point is that the report's numbers are not taken on trust.
"""
from __future__ import annotations

import json
from pathlib import Path

EVIDENCE = Path(__file__).resolve().parent / "evidence"
CHECKS = []


def load(name):
    return json.loads((EVIDENCE / name).read_text(encoding="utf-8"))


def claim(label, actual, expected):
    ok = actual == expected
    CHECKS.append(ok)
    print(f"[{'OK ' if ok else 'MISMATCH'}] {label}: 实际 {actual}，报告写 {expected}")


def total_leaves(ev):
    return sum(row["hit"] for row in ev["buckets"].values())


def main() -> int:
    print("=== 1. A/B：语义通道训练前后 ===")
    amg, dual = load("eval_ab_amgfeat_a0.json"), load("eval_ab_dual_norm_a0.json")
    claim("AMG 宽松命中（scene0100_00）", total_leaves(amg), 2)
    claim("双掩码 宽松命中", total_leaves(dual), 2)
    claim("AMG 严格命中", amg["overall"].get("strict_hit", 0), 0)
    claim("双掩码 严格命中", dual["overall"].get("strict_hit", 0), 0)
    claim("AMG 精度", round(amg["overall"]["precision"], 3), 0.312)
    claim("双掩码 精度", round(dual["overall"]["precision"], 3), 0.532)

    print()
    print("=== 2. 主结果未受影响（26 场景，类别无关口径）===")
    tile = load("eval_tile_amg_26.json")
    claim("小目标", tile["buckets"]["<1500"]["hit"], 17)
    claim("中目标", tile["buckets"]["1500-5000"]["hit"], 21)
    claim("大物体", tile["buckets"][">=5000"]["hit"], 14)
    claim("精度", round(tile["overall"]["precision"], 3), 0.176)

    print()
    print("=== 3. 基线（6+20 场景）===")
    old6, old20 = load("eval_old_6.json"), load("eval_old_20.json")
    claim("基线 小目标", old6["buckets"]["<1500"]["hit"] + old20["buckets"]["<1500"]["hit"], 2)
    claim("基线 中目标", old6["buckets"]["1500-5000"]["hit"] + old20["buckets"]["1500-5000"]["hit"], 5)
    claim("基线 大物体", old6["buckets"][">=5000"]["hit"] + old20["buckets"][">=5000"]["hit"], 10)

    print()
    print("=== 4. 换监督源（AMG 特征，6+20 场景）===")
    amg6, amg20 = load("eval_amg_6.json"), load("eval_amg_20.json")
    claim("换监督源 小目标", amg6["buckets"]["<1500"]["hit"] + amg20["buckets"]["<1500"]["hit"], 5)
    claim("换监督源 中目标", amg6["buckets"]["1500-5000"]["hit"] + amg20["buckets"]["1500-5000"]["hit"], 22)

    print()
    print("=== 5. 特征可分性 ===")
    sep_old, sep_amg = load("sep_old_6.json"), load("sep_amg_6.json")
    claim("旧特征 分离", round(sep_old["separation_median"], 3), 0.608)
    claim("AMG 特征 分离", round(sep_amg["separation_median"], 3), 0.469)

    print()
    print("=== 6. 精度-召回前沿（6 场景）===")
    for name, expected in (("eval_merged_6.json", 0.207), ("eval_tile2.5.json", 0.262),
                           ("eval_tile3.5.json", 0.346)):
        claim(f"{name} 精度", round(load(name)["overall"]["precision"], 3), expected)

    print()
    print("=== 7. 已作废的判类数字（保留以便对照）===")
    naming = load("prior_class_eval.json")
    claim("判类样本数（低支持为 0）", naming["instances"], 110)
    claim("纯语义 判对", naming["correct_semantic"], 5)
    claim("融合先验 判对", naming["correct_fused"], 19)

    print()
    total, passed = len(CHECKS), sum(CHECKS)
    print(f"核对 {total} 项，通过 {passed} 项")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
