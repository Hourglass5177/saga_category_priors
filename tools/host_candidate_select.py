#!/usr/bin/env python3
"""no-GT candidate selection by cross-view consensus and geometry.

Selection uses only candidate fields available without GT:
frame/host/centroid/extent/seed_auc/positive_seeds/cut_points.
`best_target/iou/damage` are evaluation-only and never read by select_groups().
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def cluster(rows, radius=0.25):
    groups = []
    for row in rows:
        c = np.asarray(row["centroid"], dtype=float)
        chosen = None
        for group in groups:
            if group["host"] != row["host"]:
                continue
            if np.linalg.norm(c - np.asarray(group["centroid"])) < radius:
                chosen = group
                break
        if chosen is None:
            groups.append({"host": row["host"], "centroid": c.tolist(), "rows": [row]})
        else:
            chosen["rows"].append(row)
    for group in groups:
        rs = group["rows"]
        group["frames"] = len({r["frame"] for r in rs})
        group["median_auc"] = float(np.median([r["seed_auc"] for r in rs]))
        group["median_extent"] = float(np.median([r["extent_m"] for r in rs]))
        group["median_support"] = float(np.median([r["positive_seeds"] for r in rs]))
        group["median_cut"] = float(np.median([r["cut_points"] for r in rs]))
        group["representative"] = max(rs, key=lambda r: (r["seed_auc"], r["positive_seeds"]))
    return groups


def select_groups(groups, min_frames=4, min_auc=0.85, min_extent=0.2,
                  max_extent=0.8, min_support=10, max_support=5000):
    selected = []
    for group in groups:
        if group["frames"] < min_frames:
            continue
        if group["median_auc"] < min_auc:
            continue
        if not (min_extent <= group["median_extent"] <= max_extent):
            continue
        if not (min_support <= group["median_support"] <= max_support):
            continue
        selected.append(group)
    return selected


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-frames", type=int, default=4)
    parser.add_argument("--min-auc", type=float, default=0.85)
    parser.add_argument("--min-extent", type=float, default=0.2)
    parser.add_argument("--max-extent", type=float, default=0.8)
    parser.add_argument("--min-support", type=int, default=10)
    parser.add_argument("--max-support", type=int, default=5000)
    parser.add_argument("--require-sources", choices=("any", "both"), default="any")
    parser.add_argument("--top-k", type=int, default=1,
                        help="no-GT top-k candidates per group")
    args = parser.parse_args()

    rows = json.loads(args.ledger.read_text(encoding="utf-8"))["rows"]
    groups = cluster(rows)
    if args.require_sources == "both":
        for group in groups:
            sources = {str(r.get("source", "unknown")) for r in group["rows"]}
            group["has_both_sources"] = {"full", "crop"}.issubset(sources)
    selected = select_groups(
        groups, args.min_frames, args.min_auc, args.min_extent,
        args.max_extent, args.min_support, args.max_support,
    )
    if args.require_sources == "both":
        selected = [g for g in selected if g.get("has_both_sources")]
    # evaluation-only: fields below are never read by select_groups
    hits, selected_rows = [], []
    for group in selected:
        candidates = sorted(group["rows"], key=lambda r: (r.get("seed_auc", 0), r.get("positive_seeds", 0)), reverse=True)
        # no-GT NMS inside the group: keep diverse centroids
        keep = []
        for row in candidates:
            if all(np.linalg.norm(np.asarray(row["centroid"]) - np.asarray(q["centroid"])) >= 0.10 for q in keep):
                keep.append(row)
        for best in keep[: args.top_k]:
            target = best.get("best_target")
            iou = float(best.get("iou", 0.0) or 0.0)
            selected_rows.append({
                "host": group["host"],
                "frames": group["frames"],
                "sources": sorted({str(r.get("source", "unknown")) for r in group["rows"]}),
                "median_auc": round(group["median_auc"], 4),
                "median_extent": round(group["median_extent"], 4),
                "median_support": int(group["median_support"]),
                "median_cut": int(group["median_cut"]),
                "frame": best["frame"], "mask_id": best.get("mask_id"),
                "eval_target": target, "eval_iou": iou,
                "eval_damage": best.get("damage"),
                "hit": bool(target is not None and iou >= 0.25 and best.get("damage", 1) <= 0.05),
            })
            if target is not None and iou >= 0.25 and best.get("damage", 1) <= 0.05 and target not in hits:
                hits.append(target)
    payload = {
        "groups": len(groups),
        "selected": len(selected_rows),
        "hits": hits,
        "false_selected": sum(not row["hit"] for row in selected_rows),
        "selected_rows": selected_rows,
        "rule": {
            "min_frames": args.min_frames, "min_auc": args.min_auc,
            "min_extent": args.min_extent, "max_extent": args.max_extent,
            "min_support": args.min_support, "max_support": args.max_support,
            "require_sources": args.require_sources, "top_k": args.top_k,
        },
        "note": "no-GT selection; eval_target/iou/damage used only after selection",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ("groups", "selected", "hits", "false_selected")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
