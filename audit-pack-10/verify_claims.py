"""Recompute this round's claims from the evidence files.

    python verify_claims.py

Tenth round: oracle assembly upper bound, seven assembly attempts, and the granularity sweep.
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
    print("=== 1. Oracle 组装上限 ===")
    oracle = load("oracle_hold.json")
    claim("全部类别目标数", len(oracle["rows"]), 236)
    claim("unreachable", oracle["counts"].get("unreachable"), 170)
    claim("assembly", oracle["counts"].get("assembly"), 56)
    claim("ranking", oracle["counts"].get("ranking"), 10)
    eight = load("oracle_hold8.json")
    claim("八类目标数", len(eight["rows"]), 52)
    claim("八类 assembly", eight["counts"].get("assembly"), 14)

    print()
    print("=== 2. 碎片几何可行性 ===")
    feasibility = load("feasibility.json")
    claim("assembly 层样本", feasibility["targets"], 26)
    claim("最小间距中位", round(feasibility["min_gap_median"], 3), 0.037)
    claim("≤0.10 m 的目标数", feasibility["within_0.10"], 20)

    print()
    print("=== 3. 组装与类别评价（holdout）===")
    no_cap = load("asm3_hold.json")  # after the extent-unit fix; asm2 had the index bug
    claim("无上限 达标目标", no_cap["recovered_targets"], 34)
    claim("无上限 过尺寸校验", no_cap["recovered_after_size_check"], 21)
    claim("无上限 Oracle 重叠", no_cap["oracle_overlap"]["recovered_by_assembly"], 3)
    capped = load("asm5_10.json")
    claim("上限1.0 达标目标", capped["recovered_targets"], 35)
    claim("上限1.0 过尺寸校验", capped["recovered_after_size_check"], 24)
    claim("上限1.0 Oracle 重叠", capped["oracle_overlap"]["recovered_by_assembly"], 4)

    print()
    print("=== 4. 粒度扫描（目标/块）===")
    for tag, expected_blocks, expected_targets in (("A", 6777, 6), ("B", 11007, 6),
                                                   ("C", 21106, 6), ("D", 26535, 8)):
        rows = load(f"gran_{tag}.json")["rows"]
        pure25 = [r for r in rows if r["purity"] >= 0.6 and r["in_vocab"] and r["coverage"] >= 0.25]
        claim(f"{tag} 块数", len(rows), expected_blocks)
        claim(f"{tag} 覆盖率≥25% 目标", len({(r["scene"], r["gt_instance"]) for r in pure25}),
              expected_targets)

    total, passed = len(CHECKS), sum(CHECKS)
    print()
    print(f"核对 {total} 项，通过 {passed} 项")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
