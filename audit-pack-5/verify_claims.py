"""Recompute this round's claims straight from the evidence files.

    python verify_claims.py

Every line printed corresponds to a number that appears in the report. The point is that a
reader can check the tables without trusting the prose.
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


def main() -> int:
    print("=== 1. 命名来源替换（只换类别，不动实例）===")
    sf, clip = load("eval_s0_sf26.json"), load("eval_w10.json")
    claim("sf_* 严格命中", sf["overall"].get("strict_hit", 0), 7)
    claim("CLIP 严格命中", clip["overall"].get("strict_hit", 0), 16)
    claim("sf_* 宽松", loose(sf), 45)
    claim("CLIP 宽松（应与 sf_* 相同）", loose(clip), 45)
    claim("CLIP 精度（应与 sf_* 相同）", round(clip["overall"]["precision"], 3), 0.227)

    print()
    print("=== 2. 尺寸先验的边际贡献 ===")
    for name, expected in (("eval_w075.json", 16), ("eval_w05.json", 17), ("eval_w025.json", 16)):
        claim(f"{name} 严格", load(name)["overall"].get("strict_hit", 0), expected)
    claim("w=0.25 小目标严格", load("eval_w025.json")["buckets"]["<1500"].get("strict_hit", 0), 4)

    print()
    print("=== 3. 路线 A：同一类别假设合并 ===")
    merged = load("eval_A.json")
    claim("A 严格", merged["overall"].get("strict_hit", 0), 16)
    claim("A 宽松（比基线少 4）", loose(merged), 41)

    print()
    print("=== 4. 路线 B：尺度与仲裁 ===")
    fine, coarse, arb = load("eval_tile0.8_clip.json"), load("eval_tile3.0_clip.json"), load("eval_namingB.json")
    claim("0.8 m 严格", fine["overall"].get("strict_hit", 0), 32)
    claim("0.8 m 小目标严格", fine["buckets"]["<1500"].get("strict_hit", 0), 11)
    claim("3.0 m 严格", coarse["overall"].get("strict_hit", 0), 11)
    claim("B 仲裁 严格", arb["overall"].get("strict_hit", 0), 22)

    print()
    print("=== 5. 路线 C：按类别阈值（应单调下降）===")
    curve = [load(f"eval_cck{k}.json")["overall"].get("strict_hit", 0) for k in ("025", "05", "075")]
    claim("k=0.25 严格", curve[0], 23)
    claim("k=0.5 严格", curve[1], 18)
    claim("k=0.75 严格", curve[2], 14)
    claim("曲线单调下降", curve == sorted(curve, reverse=True), True)
    claim("全部低于固定阈值基线", max(curve) < 32, True)

    print()
    print("=== 6. 未受影响的既有结果（36→此处仍应成立）===")
    tile = load("eval_tile_amg_26.json")
    claim("主结果 小目标", tile["buckets"]["<1500"]["hit"], 17)
    claim("主结果 精度", round(tile["overall"]["precision"], 3), 0.176)

    print()
    print("=== 7. 命名明细 ===")
    naming = load("naming_clip_all26.json")
    claim("CLIP 判对实例数", naming["correct"], 107)
    claim("参与比对的实例数", naming["n"], 181)

    total, passed = len(CHECKS), sum(CHECKS)
    print()
    print(f"核对 {total} 项，通过 {passed} 项")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
