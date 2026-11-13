"""Recompute this round's claims from the evidence files.

    python verify_claims.py

Eleventh round: host attribution, the corrected oracle, and the four release mechanisms.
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
    print("=== 1. 宿主归属（holdout）===")
    hold = load("host_hold.json")
    claim("目标数", len(hold["rows"]), 236)
    claim("噪声占比中位", round(float(sorted(r["noise"] for r in hold["rows"])[118]), 2), 0.13)
    majority = sum(1 for r in hold["rows"] if r["top_share"] >= 0.5)
    claim("宿主占多数的目标", majority, 141)
    eight = load("host_hold8.json")
    claim("八类目标数", len(eight["rows"]), 52)
    claim("八类宿主占多数", sum(1 for r in eight["rows"] if r["top_share"] >= 0.5), 34)

    print()
    print("=== 2. dev 复现同一分布 ===")
    dev = load("host_dev8.json")
    claim("dev 目标数", len(dev["rows"]), 135)
    claim("dev 宿主占多数", sum(1 for r in dev["rows"] if r["top_share"] >= 0.5), 93)

    print()
    print("=== 3. 修正后的 Oracle（真实 IoU）===")
    oracle = load("oracle_hold_v2.json")
    claim("unreachable", oracle["counts"].get("unreachable"), 170)
    claim("assembly", oracle["counts"].get("assembly"), 58)
    claim("ranking", oracle["counts"].get("ranking"), 8)

    print()
    print("=== 4. 宿主释放：四种机制的最佳结果 ===")
    book = load("release5_scene0353_02.json")
    claim("3cm 连通 book 损伤(3 位)", round(book["arms"]["A"]["damage"], 3), 0.183)
    claim("3cm 连通 book 恢复", book["arms"]["A"]["recovered"], 1)
    curvature = load("release8_scene0643_00_23.json")
    claim("曲率选择 恢复", curvature["arms"]["A"]["recovered"], 0)
    claim("曲率选择 损伤(2 位)", round(curvature["arms"]["A"]["damage"], 2), 0.27)
    anchored = load("release6_scene0643_00.json")
    claim("种子锚定 损伤(2 位)", round(anchored["arms"]["A"]["damage"], 2), 0.33)

    print()
    print("=== 5. 命名覆盖率修复 ===")
    named = load("host_naming5.json")
    claim("命名实例数", len(named["rows"]), 13)
    claim("拿到视角的实例", sum(1 for r in named["rows"] if r.get("clip_top1")), 11)

    total, passed = len(CHECKS), sum(CHECKS)
    print()
    print(f"核对 {total} 项，通过 {passed} 项")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
