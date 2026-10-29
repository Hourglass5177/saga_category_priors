"""Recompute the tail numbers on the audited denominator only.

The audit drops instances whose ground truth is not measurable (too few visible
pixels / too few usable frames) and instances a human marked as `gt_suspect` after
looking at the review sheet. What is left is the denominator the paper numbers
should use.

    python tools/eval_tail_clean.py --audit gt-audit.json --grow grow/grow-masks.json \
        --labels review-labels.json --output tail-clean.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--grow", type=Path, required=True)
    parser.add_argument("--labels", type=Path, default=None,
                        help="JSON mapping 'scene__instance' to a review label")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    audit = json.loads(args.audit.read_text(encoding="utf-8"))
    grow = json.loads(args.grow.read_text(encoding="utf-8"))
    labels = json.loads(args.labels.read_text(encoding="utf-8")) if args.labels and args.labels.is_file() else {}
    lifted = {(row["scene"], row["instance"]): row for row in grow["rows"] if row.get("status") == "ok"}

    rows = []
    for row in audit["rows"]:
        key = f"{row['scene']}__{row['instance']}"
        raw = labels.get(key, "unreviewed")
        # Accept either a plain label string or the review-sheet object.
        label = raw.get("label", "unreviewed") if isinstance(raw, dict) else raw
        entry = {"scene": row["scene"], "instance": row["instance"],
                 "class_name": row["class_name"], "support": row["support"],
                 "measurable": bool(row.get("measurable")),
                 "review": label,
                 "iou_2d": row.get("best_mask_iou", 0.0),
                 "iou_3d": lifted.get((row["scene"], row["instance"]), {}).get("iou")}
        rows.append(entry)

    def summarise(subset):
        two_d = sum(1 for row in subset if row["iou_2d"] >= 0.25)
        three_d = sum(1 for row in subset if (row["iou_3d"] or 0.0) >= 0.25)
        return {"n": len(subset), "hit2d": two_d, "hit3d": three_d,
                "rate2d": round(two_d / len(subset), 3) if subset else 0.0,
                "rate3d": round(three_d / len(subset), 3) if subset else 0.0}

    measurable = [row for row in rows if row["measurable"]]
    clean = [row for row in measurable if row["review"] not in ("gt_suspect", "uncertain")]
    payload = {"all": summarise(rows), "measurable": summarise(measurable),
               "clean": summarise(clean),
               "dropped_unmeasurable": [f"{r['scene']}__{r['instance']}" for r in rows if not r["measurable"]],
               "dropped_gt_suspect": [f"{r['scene']}__{r['instance']}" for r in rows if r["review"] == "gt_suspect"],
               "reviewed": {label: sum(1 for row in rows if row["review"] == label)
                            for label in set(row["review"] for row in rows)},
               "rows": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    for name in ("all", "measurable", "clean"):
        block = payload[name]
        print(f"{name:11s} n={block['n']:2d}  2D hit {block['hit2d']:2d} ({block['rate2d']:.0%})  "
              f"3D hit {block['hit3d']:2d} ({block['rate3d']:.0%})")
    print("dropped(unmeasurable):", payload["dropped_unmeasurable"])
    print("dropped(gt_suspect) :", payload["dropped_gt_suspect"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
