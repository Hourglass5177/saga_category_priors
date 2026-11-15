"""Verify the 2026-11-15 baseline-audit claims from the evidence JSONs."""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE / "evidence" / "evals"


def load(name):
    return json.loads((EVIDENCE / name).read_text(encoding="utf-8"))


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def main():
    hold = load("eval_base_clip_hold.json")
    seen = load("eval_base_clip_seen8.json")
    unseen = load("eval_base_clip_unseen15.json")
    ap_hold = load("apfix_base_clip_hold.json")
    ap_seen = load("apfix_base_clip_seen8.json")
    ap_unseen = load("apfix_base_clip_unseen15.json")
    check_file = load("check_base_clip.json")
    arm_class = load("eval_sp_class_clip.json")
    arm_shuffle = load("eval_sp_shuffle_clip.json")
    ap_class = load("apfix_class_clip.json")
    ap_shuffle = load("apfix_shuffle_clip.json")
    check_class = load("check_sp_class_clip_interim.json")
    check_shuffle = load("check_sp_shuffle_clip_interim.json")
    large08 = load("eval_large08_seen8_prelim.json")
    large15 = load("eval_large15_seen8_prelim.json")

    check(hold["overall"]["strict_hit"] == 26, hold["overall"])
    check(hold["overall"]["precision"] == 0.1224, hold["overall"])
    check(hold["buckets"]["<1500"]["strict_hit"] == 5, hold["buckets"]["<1500"])
    check(seen["overall"]["strict_hit"] == 14, seen["overall"])
    check(unseen["overall"]["strict_hit"] == 12, unseen["overall"])
    # the load-bearing claim: the clean unseen holdout has no small targets
    check(unseen["buckets"]["<1500"]["gt"] == 0, unseen["buckets"]["<1500"])
    check(seen["buckets"]["<1500"]["gt"] == 10, seen["buckets"]["<1500"])
    check(ap_hold["AP25"] == 0.0564, ap_hold)
    check(ap_hold["naming_coverage"] == 0.6318, ap_hold)
    check(ap_seen["naming_coverage"] < 0.10, ap_seen)
    check(ap_unseen["naming_coverage"] > 0.90, ap_unseen)
    check(check_file["totals"]["passed"] is True, check_file["totals"])
    check(check_file["totals"]["base_instances_changed"] == 0, check_file["totals"])
    check(arm_class["overall"]["strict_hit"] == 28, arm_class["overall"])
    check(arm_class["buckets"]["<1500"]["strict_hit"] == 7, arm_class["buckets"]["<1500"])
    check(arm_shuffle["overall"]["strict_hit"] == 27, arm_shuffle["overall"])
    check(ap_class["AP25"] == 0.029, ap_class)
    check(ap_shuffle["AP25"] == 0.0313, ap_shuffle)
    check(arm_class["overall"]["strict_hit"] - arm_shuffle["overall"]["strict_hit"] == 1,
          "C-D should be +1")
    check(check_class["totals"]["passed"] is True, check_class["totals"])
    check(check_shuffle["totals"]["passed"] is True, check_shuffle["totals"])
    # P1: 0.8 m itself passes the large-object hit guardrail on the correct holdout
    check(hold["buckets"][">=5000"]["hit"] == 16, hold["buckets"][">=5000"])
    check(hold["buckets"][">=5000"]["missed"] == 0, hold["buckets"][">=5000"])
    check(large08["buckets"][">=5000"]["hit"] == 6, large08["buckets"][">=5000"])
    check(large15["buckets"][">=5000"]["hit"] == 5, large15["buckets"][">=5000"])
    print(json.dumps({
        "hold23_strict": hold["overall"]["strict_hit"],
        "hold23_low_strict": hold["buckets"]["<1500"]["strict_hit"],
        "seen8_strict": seen["overall"]["strict_hit"],
        "unseen15_strict": unseen["overall"]["strict_hit"],
        "unseen15_small_gt": unseen["buckets"]["<1500"]["gt"],
        "AP25": ap_hold["AP25"],
        "C_strict": arm_class["overall"]["strict_hit"],
        "C_low_strict": arm_class["buckets"]["<1500"]["strict_hit"],
        "D_strict": arm_shuffle["overall"]["strict_hit"],
        "C_AP25": ap_class["AP25"],
        "D_AP25": ap_shuffle["AP25"],
        "large08_hit": large08["buckets"][">=5000"]["hit"],
        "large15_hit": large15["buckets"][">=5000"]["hit"],
        "large_hold_hit": hold["buckets"][">=5000"]["hit"],
        "check_passed": check_file["totals"]["passed"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
