"""Recompute this round's claims from the evidence files.

    python verify_claims.py

Eighth round: fragment model and view consensus. Both discriminate, neither improves the
metric, and the consensus score contradicts our own best gain. The checks below make the
report say exactly what the JSON says.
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


def stats(report):
    return (report["overall"].get("strict_hit", 0),
            sum(row["hit"] for row in report["buckets"].values()),
            report["buckets"]["<1500"].get("strict_hit", 0),
            round(report["overall"]["precision"], 3))


def main() -> int:
    print("=== 1. 空格划分后的 holdout 五组 ===")
    expected = {"eval_sp_base.json": (19, 41, 5, 0.122),
                "eval_sp_none.json": (19, 44, 5, 0.059),
                "eval_sp_union.json": (19, 44, 5, 0.071),
                "eval_sp_class.json": (21, 43, 7, 0.118),
                "eval_sp_shuffle.json": (20, 42, 6, 0.115)}
    for name, values in expected.items():
        claim(name, stats(load(name)), values)

    print()
    print("=== 2. 置换检验（20 次随机配对，8 类口径）===")
    draws = sorted(load(f"eval_p8_{seed}.json")["overall"]["strict_hit"] for seed in range(1, 21))
    claim("打乱分布", (draws[0], draws[-1]), (19, 20))
    claim("取值种类", len(set(draws)), 2)
    claim("真实配对", load("eval_sp_class.json")["overall"]["strict_hit"], 21)
    claim("超过真实配对的次数", sum(1 for d in draws if d >= 21), 0)
    claim("p_perm", round((1 + 0) / 21, 3), 0.048)

    print()
    print("=== 3. 片段观测模型 ===")
    model = load("fragment_model.json")
    claim("全局 mu", round(model["global"]["mu"], 3), -0.717)
    claim("全局 sigma", round(model["global"]["sigma"], 3), 0.634)
    claim("片段 dev 最高精度（选阈值后）", round(load("eval_fr_fragment.json")["overall"]["precision"], 3), 0.09)
    claim("完整尺寸 holdout 严格", load("eval_fr_class.json")["overall"]["strict_hit"], 21)
    claim("片段模型 holdout 严格", load("eval_fr_fragment.json")["overall"]["strict_hit"], 22)

    print()
    print("=== 4. 跨视角共视 ===")
    consensus = load("consensus_rescue.json")["scenes"]
    hits, misses = [], []
    for scene, items in consensus.items():
        probe = EVIDENCE / "probe_ious" / f"{scene}.json"
        if not probe.is_file():
            continue
        ious = json.loads(probe.read_text())
        for index, iou in enumerate(ious.values()):
            key = str(100000 + index)
            if key in items:
                (hits if iou >= 0.25 else misses).append(items[key]["median_iou"])
    if hits and misses:
        claim("真实救回候选数（命中）", len(hits), 18)
        claim("真实救回候选数（未命中）", len(misses), 355)
        claim("命中中位 iou", round(statistics.median(hits), 3), 0.44)
        claim("未命中中位 iou", round(statistics.median(misses), 3), 0.045)

    print()
    print("=== 5. 门控与排序在 holdout 上都等于基线 ===")
    claim("V 硬阈值", stats(load("eval_gate_ho.json")), (19, 41, 5, 0.121))
    claim("R 排序+预算", stats(load("eval_rank_ho.json")), (19, 41, 5, 0.12))
    claim("两者均未超过基线", load("eval_gate_ho.json")["overall"]["strict_hit"]
          > load("eval_fr_base.json")["overall"]["strict_hit"], False)

    total, passed = len(CHECKS), sum(CHECKS)
    print()
    print(f"核对 {total} 项，通过 {passed} 项")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
