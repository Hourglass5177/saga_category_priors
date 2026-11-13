"""Recompute this round's claims from the evidence files.

    python verify_claims.py

Ninth round: real residual blocks, a fixed-budget comparison, and the pooled AUC that contradicts
the top-K result. The checks keep the report honest about both.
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


def main() -> int:
    print("=== 1. 真实残余块数据集 ===")
    dev, hold = load("residual_dev.json")["rows"], load("residual_hold.json")["rows"]
    pure = lambda rows: sum(1 for r in rows if r["purity"] >= 0.6 and r["in_vocab"])
    claim("dev 块数", len(dev), 17710)
    claim("dev 纯块", pure(dev), 1600)
    claim("holdout 块数", len(hold), 6245)
    claim("holdout 纯块", pure(hold), 822)
    claim("合计纯块", pure(dev) + pure(hold), 2422)

    print()
    print("=== 2. 固定预算四组（dev，每场景 20）===")
    arms = load("residual_arms.json")["arms"]
    claim("A 精度", round(arms["A"]["precision"], 3), 0.086)
    claim("B 精度", round(arms["B"]["precision"], 3), 0.099)
    claim("C 精度", round(arms["C"]["precision"], 3), 0.117)
    claim("C 置换 p", round(arms["C"]["permutation"]["p"], 3), 0.144)
    claim("C 未超过随机最大",
          arms["C"]["precision"] > arms["C"]["permutation"]["max"], False)

    print()
    print("=== 3. 全量 AUC（dev+holdout，纯诊断）===")
    pooled = load("residual_auc.json")
    claim("可用候选", pooled["blocks"], 11118)
    claim("正样本", pooled["positives"], 1115)
    claim("A AUC", pooled["arms"]["A"]["auc"], 0.5031)
    claim("B AUC", pooled["arms"]["B"]["auc"], 0.5047)
    claim("C AUC", pooled["arms"]["C"]["auc"], 0.5139)
    claim("D AUC", pooled["arms"]["D"]["auc"], 0.5192)
    claim("C 置换均值", pooled["arms"]["C"]["permutation"]["mean"], 0.5049)
    claim("C 低于随机最大值",
          pooled["arms"]["C"]["auc"] < pooled["arms"]["C"]["permutation"]["max"], True)

    print()
    print("=== 4. 仍然成立的三条 ===")
    claim("CLIP 命名判对（181 实例）", load("naming_clip_all26.json")["correct"], 107)
    claim("sf_* 命名严格命中", load("eval_s0_sf26.json")["overall"]["strict_hit"], 7)
    claim("CLIP 命名严格命中", load("eval_w10.json")["overall"]["strict_hit"], 16)

    total, passed = len(CHECKS), sum(CHECKS)
    print()
    print(f"核对 {total} 项，通过 {passed} 项")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
