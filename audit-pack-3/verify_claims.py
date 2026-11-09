"""Recompute every headline number in the report from the evidence files in this package.

Nothing here trusts the report: each claim is derived from a JSON in ``evidence/`` and compared
against the value printed in the report. Run it before reading the report, and the numbers you
see are the numbers the authors saw.

    python verify_claims.py
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE / "evidence"

CHECKS = []


def load(name):
    return json.loads((EVIDENCE / name).read_text(encoding="utf-8"))


def claim(label, actual, expected, note=""):
    ok = actual == expected
    CHECKS.append(ok)
    mark = "OK " if ok else "MISMATCH"
    print(f"[{mark}] {label}: 实际 {actual}，报告写 {expected} {note}")


def bucket(ev, name, field="hit"):
    return ev["buckets"][name].get(field, 0)


def main() -> int:
    print("=" * 78)
    print("1. 基线、换监督源、加分块（三个桶的命中数）")
    print("=" * 78)
    old6, old20 = load("eval_old_6.json"), load("eval_old_20.json")
    amg6, amg20 = load("eval_amg_6.json"), load("eval_amg_20.json")
    tile = load("eval_tile_amg_26.json")

    claim("基线 小目标", bucket(old6, "<1500") + bucket(old20, "<1500"), 2, "(2/44)")
    claim("基线 中目标", bucket(old6, "1500-5000") + bucket(old20, "1500-5000"), 5, "(5/43)")
    claim("基线 大物体", bucket(old6, ">=5000") + bucket(old20, ">=5000"), 10, "(10/17)")
    claim("换监督源 小目标", bucket(amg6, "<1500") + bucket(amg20, "<1500"), 5, "(5/44)")
    claim("换监督源 中目标", bucket(amg6, "1500-5000") + bucket(amg20, "1500-5000"), 22, "(22/43)")
    claim("分块后 小目标", bucket(tile, "<1500"), 17, "(17/44)")
    claim("分块后 中目标", bucket(tile, "1500-5000"), 21, "(21/43)")
    claim("分块后 大物体", bucket(tile, ">=5000"), 14, "(14/17)")
    claim("分块后 精度", round(tile["overall"]["precision"], 3), 0.176)

    print()
    print("=" * 78)
    print("2. 类别感知口径（严格命中）")
    print("=" * 78)
    strict_sem = load("eval_strict_semantic_6.json")
    strict_fus = load("eval_strict_fused_6.json")
    b3 = load("eval_b3.json")
    claim("语义类别 严格命中", strict_sem["overall"]["strict_hit"], 0)
    claim("融合先验 严格命中", strict_fus["overall"]["strict_hit"], 4)
    claim("B3 先验选择 严格命中", b3["overall"]["strict_hit"], 5)
    claim("宽松命中（融合）", sum(bucket(strict_fus, b) for b in ("<1500", "1500-5000", ">=5000")), 28)

    print()
    print("=" * 78)
    print("3. 类别判读")
    print("=" * 78)
    naming = load("prior_class_eval.json")
    claim("匹配实例总数", naming["instances"], 110)
    claim("纯语义 判对", naming["correct_semantic"], 5)
    claim("尺寸先验+融合 判对", naming["correct_fused"], 19)

    print()
    print("=" * 78)
    print("4. 特征可分性（分离越低越好）")
    print("=" * 78)
    sep_old, sep_amg = load("sep_old_6.json"), load("sep_amg_6.json")
    claim("旧特征 分离", round(sep_old["separation_median"], 3), 0.608)
    claim("新特征 分离", round(sep_amg["separation_median"], 3), 0.469)
    claim("旧特征 内聚", round(sep_old["cohesion_median"], 3), 0.786)

    print()
    print("=" * 78)
    print("5. 精度-召回前沿（6 场景）")
    print("=" * 78)
    for name, expected in (("eval_merged_6.json", 0.207), ("eval_tile2.5.json", 0.262),
                           ("eval_tile3.5.json", 0.346), ("eval_cm12.json", 0.258),
                           ("eval_cm16.json", 0.278)):
        ev = load(name)
        claim(f"{name} 精度", round(ev["overall"]["precision"], 3), expected)

    print()
    print("=" * 78)
    total, passed = len(CHECKS), sum(CHECKS)
    print(f"核对 {total} 项，通过 {passed} 项")
    print("=" * 78)
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
