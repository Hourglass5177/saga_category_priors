"""Verify the 2026-11-15 baseline-audit claims from the evidence JSONs."""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE / "evidence" / "evals"
FULL = HERE / "evidence" / "full-fixed" / "evals"
FULL_ROOT = HERE / "evidence" / "full-fixed"
P2A = HERE / "evidence" / "p2a" / "probes"
P2B = HERE / "evidence" / "p2b"
P2C = HERE / "evidence" / "p2c"


def load(name, root=None):
    return json.loads(((root or EVIDENCE) / name).read_text(encoding="utf-8"))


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
    full_base = load("eval_sp_base_clip.json", FULL)
    full_class = load("eval_sp_class_clip.json", FULL)
    full_shuffle = load("eval_sp_shuffle_clip.json", FULL)
    full_ap_base = load("apfix_base_clip.json", FULL)
    full_ap_class = load("apfix_class_clip.json", FULL)
    full_ap_shuffle = load("apfix_shuffle_clip.json", FULL)
    full_check = load("check_all70_clip.json", FULL)
    full_seen = load("eval_base_clip_seen8.json", FULL)
    full_unseen = load("eval_base_clip_unseen15.json", FULL)
    full_dev_base = load("eval_dev_base_clip.json", FULL)
    full_dev_class = load("eval_sp_class_clip_dev.json", FULL)
    full_dev_shuffle = load("eval_sp_shuffle_clip_dev.json", FULL)
    full_ap_dev_base = load("apfix_dev_base_clip.json", FULL)
    full_ap_dev_class = load("apfix_dev_class_clip.json", FULL)
    full_ap_dev_shuffle = load("apfix_dev_shuffle_clip.json", FULL)
    p2a = [load(name, P2A) for name in sorted(p2a_name.name for p2a_name in P2A.glob("*.json"))]
    p2b = [load(name, P2B) for name in sorted(p2b_name.name for p2b_name in P2B.glob("reassign_*.json"))]
    p2c = load("p2c_summary.json", P2C)
    full_threshold = load("thresholds_space.json", FULL_ROOT)
    full_status = load("target_status_hold.json", FULL)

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
    # corrected full candidate baseline (2026-11-17, after ALIAS/AP fixes)
    check(full_base["overall"]["strict_hit"] == 27, full_base["overall"])
    check(full_base["buckets"][">=5000"]["hit"] == 16, full_base["buckets"][">=5000"])
    check(full_base["buckets"][">=5000"]["strict_hit"] == 10, full_base["buckets"][">=5000"])
    check(full_base["buckets"]["<1500"]["strict_hit"] == 3, full_base["buckets"]["<1500"])
    check(full_base["overall"]["precision"] == 0.1224, full_base["overall"])
    check(full_class["overall"]["strict_hit"] == 29, full_class["overall"])
    check(full_class["buckets"]["<1500"]["strict_hit"] == 5, full_class["buckets"]["<1500"])
    check(full_shuffle["overall"]["strict_hit"] == 28, full_shuffle["overall"])
    check(full_ap_base["AP25"] == 0.1260, full_ap_base)
    check(full_ap_class["AP25"] == 0.1250, full_ap_class)
    check(full_ap_shuffle["AP25"] == 0.1266, full_ap_shuffle)
    check(full_ap_base["AP50"] == 0.0438, full_ap_base)
    check(full_ap_class["confidence_coverage"] == 0.9801, full_ap_class)
    check(full_ap_class["blob_predictions"] == 476, full_ap_class)
    check(full_check["totals"]["scenes"] == 70 and full_check["totals"]["passed"] is True,
          full_check["totals"])
    check(full_check["totals"]["base_instances_changed"] == 0, full_check["totals"])
    check(full_check["totals"]["instances"] == 12030, full_check["totals"])
    check(full_seen["overall"]["strict_hit"] == 13, full_seen["overall"])
    check(full_unseen["overall"]["strict_hit"] == 14, full_unseen["overall"])
    check(full_seen["buckets"]["<1500"]["gt"] == 10, full_seen["buckets"]["<1500"])
    check(full_unseen["buckets"]["<1500"]["gt"] == 0, full_unseen["buckets"]["<1500"])
    check(full_threshold["class_none"]["threshold"] == 0.4, full_threshold)
    check(full_threshold["class_none"]["feasible"] is False, full_threshold)
    check(full_status["n"] == 52 and full_status["hit"] == 41 and full_status["strict"] == 27,
          full_status)
    check(full_dev_base["overall"]["strict_hit"] == 46, full_dev_base["overall"])
    check(full_dev_class["overall"]["strict_hit"] == 48, full_dev_class["overall"])
    check(full_dev_shuffle["overall"]["strict_hit"] == 46, full_dev_shuffle["overall"])
    check(full_ap_dev_base["AP25"] == 0.0938, full_ap_dev_base)
    check(full_ap_dev_class["AP25"] == 0.0934, full_ap_dev_class)
    check(full_ap_dev_shuffle["AP25"] == 0.0940, full_ap_dev_shuffle)
    check(len(p2a) == 4, len(p2a))
    check(all(row["repro_labels_match"] is True for row in p2a), "repro labels must match")
    classes = sorted(row["classification"] for row in p2a)
    check(classes == ["assignment_competition", "host_center_dominant",
                      "host_center_dominant", "host_center_dominant"], classes)
    check(all(row["classification"] != "clustering_merge" for row in p2a), "no clustering merge")
    check(len(p2b) == 4, len(p2b))
    by_scene = {row["scene"]: row for row in p2b}
    check(all(item["claimed"] == 0 for item in by_scene["scene0050_00"]["margins"]),
          "cup should claim nothing")
    check(all(item["claimed"] == 0 for item in by_scene["scene0652_00"]["margins"]),
          "book should claim nothing")
    socket = by_scene["scene0356_02"]["margins"][0]
    check(socket["claimed"] == 1234 and socket["damage"] == 0.5746, socket)
    check(not any(item["recovery"] and item["damage"] <= 0.05
                  for row in p2b for item in row["margins"]), "P2b must have no working point")
    check(p2c["target8_holdout"] == {"n": 52, "hit": 41, "strict": 27,
                                     "strict_misses": 25, "hit_but_class_wrong": 14,
                                     "not_hit": 11}, p2c["target8_holdout"])
    check(p2c["coverage"]["not_hit_tested"] == 11, p2c["coverage"])
    check(p2c["coverage"]["not_hit_with_candidate_iou_ge_025"] == 0, p2c["coverage"])
    check(p2c["coverage"]["best_not_hit_iou"] == 0.125, p2c["coverage"])
    check(p2c["coverage"]["class_wrong_tested"] == 2, p2c["coverage"])
    check(p2c["coverage"]["class_wrong_untested"] == 12, p2c["coverage"])
    check(p2c["conclusion"]["strict_misses_with_mask_candidate_iou_ge_025"] == 0,
          p2c["conclusion"])
    check(p2c["conclusion"]["best_strict_miss_iou"] == 0.202, p2c["conclusion"])
    check(p2c["conclusion"]["only_iou_ge_025_candidate_is_already_strict"] is True,
          p2c["conclusion"])
    print(json.dumps({
        "interim_hold23_strict": hold["overall"]["strict_hit"],
        "interim_hold23_low": hold["buckets"]["<1500"]["strict_hit"],
        "interim_AP25": ap_hold["AP25"],
        "interim_C_strict": arm_class["overall"]["strict_hit"],
        "interim_D_strict": arm_shuffle["overall"]["strict_hit"],
        "full_base_strict": full_base["overall"]["strict_hit"],
        "full_base_low": full_base["buckets"]["<1500"]["strict_hit"],
        "full_base_precision": full_base["overall"]["precision"],
        "full_C_strict": full_class["overall"]["strict_hit"],
        "full_C_low": full_class["buckets"]["<1500"]["strict_hit"],
        "full_D_strict": full_shuffle["overall"]["strict_hit"],
        "full_AP25": full_ap_base["AP25"],
        "full_C_AP25": full_ap_class["AP25"],
        "full_D_AP25": full_ap_shuffle["AP25"],
        "full_AP50": full_ap_base["AP50"],
        "full_large_hit": full_base["buckets"][">=5000"]["hit"],
        "full_large_strict": full_base["buckets"][">=5000"]["strict_hit"],
        "full_check_passed": full_check["totals"]["passed"],
        "threshold_t": full_threshold["class_none"]["threshold"],
        "threshold_feasible": full_threshold["class_none"]["feasible"],
        "strict_misses": full_status["n"] - full_status["strict"],
        "dev_base_strict": full_dev_base["overall"]["strict_hit"],
        "dev_C_strict": full_dev_class["overall"]["strict_hit"],
        "dev_D_strict": full_dev_shuffle["overall"]["strict_hit"],
        "dev_AP25": full_ap_dev_base["AP25"],
        "dev_C_AP25": full_ap_dev_class["AP25"],
        "dev_D_AP25": full_ap_dev_shuffle["AP25"],
        "p2a_classes": [row["classification"] for row in p2a],
        "p2b_working_points": sum(1 for row in p2b for item in row["margins"]
                                  if item["recovery"] and item["damage"] <= 0.05),
        "p2c_strict_misses_with_candidate": p2c["conclusion"]["strict_misses_with_mask_candidate_iou_ge_025"],
        "check_passed": check_file["totals"]["passed"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
