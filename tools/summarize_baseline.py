"""Summarise the CLIP-named baseline and the five rescue arms.

Reads the JSON files written by run_baseline_fix.sh and prints a markdown table.
The point is to keep hit, strict, low-support strict, precision and AP in separate
columns: the 2026-11-15 audit repeatedly conflated them (14->12 was hit, not
strict; 11/21 and 11/44 were different denominators).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def arm_row(root: Path, tag: str) -> dict | None:
    evaluation = load(root / "evals" / f"eval_sp_{tag}_clip.json")
    if evaluation is None:
        return None
    buckets = evaluation.get("buckets", {})
    overall = evaluation.get("overall", {})
    ap = load(root / "evals" / f"apfix_{tag}_clip.json") or {}
    return {
        "arm": tag,
        "strict": int(overall.get("strict_hit", 0)),
        "loose": int(sum(int(value.get("hit", 0)) for value in buckets.values())),
        "low_strict": int((buckets.get("<1500") or {}).get("strict_hit", 0)),
        "precision": float(overall.get("precision", 0.0)),
        "ap25": ap.get("AP25"),
        "ap50": ap.get("AP50"),
        "naming_coverage": ap.get("naming_coverage"),
        "gt": int(overall.get("instances", 0)),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    root = args.root
    arms = [row for tag in ("base", "none", "union", "class", "shuffle")
            if (row := arm_row(root, tag)) is not None]
    base = next((row for row in arms if row["arm"] == "base"), None)
    for row in arms:
        row["delta_strict"] = (row["strict"] - base["strict"]) if base else None
        row["delta_precision"] = (round(row["precision"] - base["precision"], 4)
                                  if base else None)
    perm = load(root / "evals" / "perm_hold_clip.json")
    if perm:
        draws = [int(value) for value in perm.get("draws", [])]
        perm["draws_n"] = len(draws)
        perm["draws_std"] = round(float(np.std(draws)), 4) if draws else None
        perm["variance_ok"] = bool(draws) and len(set(draws)) > 1
    checks = {}
    for path in sorted((root / "evals").glob("check_*.json")):
        data = load(path)
        if data:
            checks[path.stem] = data.get("totals", {})
    dev = {}
    for tag, name in (("base", "eval_dev_base_clip.json"),
                      ("class", "eval_sp_class_clip_dev.json"),
                      ("shuffle", "eval_sp_shuffle_clip_dev.json")):
        data = load(root / "evals" / name)
        if data is None:
            continue
        overall = data.get("overall", {})
        buckets = data.get("buckets", {})
        ap = load(root / "evals" / f"apfix_dev_{tag}_clip.json") or {}
        dev[tag] = {"strict": overall.get("strict_hit"),
                    "loose": sum(int(value.get("hit", 0)) for value in buckets.values()),
                    "low_strict": (buckets.get("<1500") or {}).get("strict_hit"),
                    "precision": overall.get("precision"),
                    "ap25": ap.get("AP25"), "ap50": ap.get("AP50"),
                    "naming_coverage": ap.get("naming_coverage")}
    summary = {"root": str(root), "arms": arms, "perm": perm, "checks": checks, "dev": dev}
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                               encoding="utf-8")

    print("| arm | strict | Δstrict | loose | low strict | precision | Δprec | AP25 | AP50 | naming cov |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in arms:
        print(f"| {row['arm']} | {row['strict']} | "
              f"{row['delta_strict'] if row['delta_strict'] is not None else '-'} | "
              f"{row['loose']} | {row['low_strict']} | {row['precision']:.4f} | "
              f"{row['delta_precision'] if row['delta_precision'] is not None else '-'} | "
              f"{row['ap25'] if row['ap25'] is not None else '-'} | "
              f"{row['ap50'] if row['ap50'] is not None else '-'} | "
              f"{row['naming_coverage'] if row['naming_coverage'] is not None else '-'} |")
    if perm:
        print(f"\npermutation: true={perm.get('true_hits')} mean={perm.get('mean')} "
              f"max={perm.get('max')} p={perm.get('p_perm')} "
              f"draws={perm.get('draws_n')} std={perm.get('draws_std')} "
              f"variance_ok={perm.get('variance_ok')}")
    if dev:
        print("\ndev sanity:")
        for tag, values in dev.items():
            print(f"  {tag}: {values}")
    failed = [name for name, totals in checks.items() if not totals.get("passed", False)]
    print(f"\nchecks: {len(checks)} run, {len(failed)} failed"
          + (f" -> {failed}" if failed else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
