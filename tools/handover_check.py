"""Recompute the numbers quoted in the handover ledger, so docs and evidence cannot drift apart.

    python tools/handover_check.py            # checks the local evidence files
    python tools/handover_check.py --offline  # skip the L40 HEAD comparison

Exits non-zero if any number disagrees with docs/全史与结论账本-2026-11-15.md.
Every value here is read from `audit-pack-*/evidence/*.json`; nothing is hard-coded from memory
except the expected column, which is the whole point of the check.
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PACK8 = REPO / "audit-pack-8" / "evidence"
PACK9 = REPO / "audit-pack-9" / "evidence"
PACK11 = REPO / "audit-pack-11" / "evidence"

# label -> (evidence file, extractor name, expected value, tolerance)
EXPECTED = [
    ("holdout 基线 严格", "eval_sp_base.json", "strict", 19, 0),
    ("holdout 基线 宽松", "eval_sp_base.json", "loose", 41, 0),
    ("holdout 基线 低支撑", "eval_sp_base.json", "low", 5, 0),
    ("holdout 基线 精度", "eval_sp_base.json", "precision", 0.122, 0.0015),
    ("holdout C 严格", "eval_sp_class.json", "strict", 21, 0),
    ("holdout C 低支撑", "eval_sp_class.json", "low", 7, 0),
    ("holdout C 精度", "eval_sp_class.json", "precision", 0.118, 0.0015),
    ("holdout 置换最大", "eval_sp_shuffle.json", "strict", 20, 0),
    ("片段模型 holdout 严格", "eval_fr_fragment.json", "strict", 22, 0),
    ("片段模型 holdout 精度", "eval_fr_fragment.json", "precision", 0.090, 0.0015),
    ("AP25 基线", "apfix_base.json", "AP25", 0.0734, 0.0002),
    ("AP25 C", "apfix_class.json", "AP25", 0.0741, 0.0002),
    ("残余块判定 候选数", "residual_auc.json", "blocks", 11118, 0),
    ("残余块判定 正样本", "residual_auc.json", "positives", 1115, 0),
    ("残余块 AUC A", "residual_auc.json", "auc_A", 0.5031, 0.0002),
    ("残余块 AUC C", "residual_auc.json", "auc_C", 0.5139, 0.0002),
    ("残余块 C 置换均值", "residual_auc.json", "perm_C_mean", 0.5049, 0.0002),
    ("Oracle unreachable", "oracle_hold_v2.json", "unreachable", 170, 0),
    ("Oracle assembly", "oracle_hold_v2.json", "assembly", 58, 0),
    ("Oracle ranking", "oracle_hold_v2.json", "ranking", 8, 0),
    ("宿主归属 目标数", "host_hold.json", "host_n", 236, 0),
    ("宿主归属 宿主占多数", "host_hold.json", "host_majority", 141, 0),
    ("宿主归属 噪声中位", "host_hold.json", "noise_median", 0.132, 0.0015),
    ("宿主归属 宿主中位", "host_hold.json", "top_median", 0.561, 0.0015),
    ("八类 目标数", "host_hold8.json", "host_n", 52, 0),
    ("八类 宿主占多数", "host_hold8.json", "host_majority", 34, 0),
    ("释放 book 损伤", "release5_scene0353_02.json", "release_damage", 0.183, 0.0015),
    ("释放 book 恢复", "release5_scene0353_02.json", "release_recovered", 1, 0),
    ("共视 holdout 场景数", "consensus_ho.json", "consensus_scenes", 23, 0),
]

FOLDERS = {"eval_sp_base.json": PACK8, "eval_sp_class.json": PACK8,
           "eval_sp_shuffle.json": PACK8, "eval_fr_fragment.json": PACK8,
           "apfix_base.json": PACK8, "apfix_class.json": PACK8,
           "consensus_ho.json": PACK8,
           "residual_auc.json": PACK9,
           "oracle_hold_v2.json": PACK11, "host_hold.json": PACK11,
           "host_hold8.json": PACK11, "release5_scene0353_02.json": PACK11}


def load(name: str, base: Path | None = None) -> dict | None:
    folder = (base / name) if base is not None else (FOLDERS[name] / name)
    if not folder.is_file():
        return None
    return json.loads(folder.read_text(encoding="utf-8"))


def extract(name: str, key: str, base: Path | None = None):
    payload = load(name, base)
    if payload is None:
        return None
    if key in ("strict", "loose", "low", "precision"):
        buckets = payload.get("buckets", {})
        overall = payload.get("overall", {})
        if key == "loose":
            return sum(row["hit"] for row in buckets.values())
        if key == "low":
            return buckets.get("<1500", {}).get("strict_hit")
        if key == "strict":
            return overall.get("strict_hit")
        return overall.get("precision")
    if key.startswith("auc_"):
        return payload["arms"][key[-1]]["auc"]
    if key == "perm_C_mean":
        return payload["arms"]["C"]["permutation"]["mean"]
    if key in ("unreachable", "assembly", "ranking"):
        return payload["counts"].get(key)
    if key in ("host_n", "host_majority", "noise_median", "top_median"):
        rows = payload["rows"]
        if key == "host_n":
            return len(rows)
        if key == "host_majority":
            return sum(1 for row in rows if row["top_share"] >= 0.5)
        column = "noise" if key == "noise_median" else "top_share"
        return round(statistics.median([row[column] for row in rows]), 3)
    if key in ("release_damage", "release_recovered"):
        arm = payload["arms"]["A"]
        return arm["damage"] if key == "release_damage" else arm["recovered"]
    if key == "consensus_scenes":
        return len(payload["scenes"])
    return payload.get(key)


def compare(base: Path | None = None) -> list[str]:
    problems = []
    for label, name, key, expected, tol in EXPECTED:
        actual = extract(name, key, base)
        if actual is None:
            problems.append(f"[SKIP] {label}: 证据文件缺失（{name}）")
            continue
        ok = abs(float(actual) - float(expected)) <= tol
        mark = "OK  " if ok else "FAIL"
        print(f"[{mark}] {label}: 实际 {actual}，账本 {expected}")
        if not ok:
            problems.append(f"{label}: 实际 {actual} ≠ 账本 {expected}")
    return problems


def git_facts() -> None:
    def run(*args):
        try:
            return subprocess.run(args, cwd=REPO, capture_output=True, text=True,
                                  timeout=30).stdout.strip()
        except Exception as exc:                      # noqa: BLE001 - report, never crash
            return f"<失败: {exc}>"

    print()
    print("本地仓库：", run("git", "rev-parse", "--short", "HEAD"), run("git", "branch", "--show-current"))
    dirty = run("git", "status", "--short")
    print("未提交：", dirty if dirty else "无")


def remote_head() -> None:
    try:
        result = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "l40",
             "cd /mnt/data/3dgs-research/project/work/scale/saga && git rev-parse --short HEAD"],
            capture_output=True, text=True, timeout=45)
        head = result.stdout.strip()
        print("L40 HEAD：", head if head else f"<无输出，stderr={result.stderr.strip()[:80]}>")
    except Exception as exc:                          # noqa: BLE001
        print("L40 HEAD：", f"<不可达: {exc}>")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--offline", action="store_true", help="skip the L40 check")
    args = parser.parse_args()

    problems = compare()
    git_facts()
    if not args.offline:
        remote_head()

    hard = [p for p in problems if not p.startswith("[SKIP]")]
    skipped = [p for p in problems if p.startswith("[SKIP]")]
    print()
    print(f"核对 {len(EXPECTED)} 项：通过 {len(EXPECTED) - len(problems)}，"
          f"不一致 {len(hard)}，跳过 {len(skipped)}")
    for line in hard:
        print("  -", line)
    for line in skipped:
        print("  -", line)
    return 0 if not hard else 1


if __name__ == "__main__":
    raise SystemExit(main())
