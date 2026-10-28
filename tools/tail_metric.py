"""Dedicated long-tail metric for SAGA predictions.

The teacher asked for a small-object metric that is reported separately from the
overall numbers: tail labels are few and small, so an averaged AP hides them.

Two ingredients are combined here:

* per-instance outcomes from ``tools/long_tail_trace.py`` (support, best IoU at
  every pipeline level, death cause);
* per-class AP from ``tools/eval_b0.py``.

Support is the axis that actually separates outcomes in this project; class
frequency is reported alongside but never merged with it.

    python tools/tail_metric.py --trace trace-instances.csv \
        --evaluation evaluation.json --strata category_priors/evaluation_strata.json \
        --output tail-metric.json --label B0
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

BUCKETS = ((0, 100, "<100"), (100, 500, "100-500"), (500, 1500, "500-1500"),
           (1500, 10**12, ">=1500"))
DEFAULT_STRATA = Path(__file__).resolve().parents[1] / "category_priors/evaluation_strata.json"


def bucket_of(count: int) -> str:
    for low, high, name in BUCKETS:
        if low <= count < high:
            return name
    return BUCKETS[-1][2]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path)
    parser.add_argument("--strata", type=Path, default=DEFAULT_STRATA)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--label", default="B0")
    parser.add_argument("--scope", choices=("saga20", "all"), default="saga20")
    args = parser.parse_args()

    strata = json.loads(args.strata.read_text(encoding="utf-8"))
    tail_classes = set(strata["tail_classes"]["names"])
    counts = strata["training_instance_counts"]
    ranked = sorted(counts, key=lambda name: counts[name], reverse=True)
    head = set(ranked[: len(tail_classes)])
    common = set(counts) - head - tail_classes

    taxonomy = json.loads((Path(__file__).resolve().parents[1] /
                           "category_priors/default_taxonomy.json").read_text(encoding="utf-8"))
    canonical = [c.lower() for c in taxonomy["canonical_classes"]]

    rows = list(csv.DictReader(args.trace.open(encoding="utf-8")))
    for row in rows:
        index = int(row["category"])
        row["class_name"] = canonical[index] if 0 <= index < len(canonical) else None
        row["support"] = int(row["gaussians"])
        row["final_iou"] = float(row["iou_exported_prediction"])
        row["death"] = row["death"]
    scoped = [r for r in rows if r["class_name"]] if args.scope == "saga20" else rows

    def summarise(subset: list[dict]) -> dict:
        n = len(subset)
        if not n:
            return {"instances": 0}
        return {
            "instances": n,
            "recall_25": round(sum(1 for r in subset if r["final_iou"] >= 0.25) / n, 4),
            "recall_50": round(sum(1 for r in subset if r["final_iou"] >= 0.50) / n, 4),
            "no_instance_at_all": round(sum(1 for r in subset if r["final_iou"] < 0.10) / n, 4),
            "died_at_clustering": round(sum(1 for r in subset
                                           if r["death"] == "global_full_assignment") / n, 4),
            "died_at_export": round(sum(1 for r in subset
                                        if r["death"] == "exported_prediction") / n, 4),
            "median_support": int(sorted(r["support"] for r in subset)[n // 2]),
        }

    report = {"label": args.label, "scope": args.scope, "instances": len(scoped),
              "by_support": {name: summarise([r for r in scoped if bucket_of(r["support"]) == name])
                             for _, _, name in BUCKETS},
              "by_frequency": {
                  "head": summarise([r for r in scoped if r["class_name"] in head]),
                  "common": summarise([r for r in scoped if r["class_name"] in common]),
                  "tail": summarise([r for r in scoped if r["class_name"] in tail_classes])},
              "death_counts": dict(Counter(r["death"] for r in scoped).most_common())}

    if args.evaluation and args.evaluation.is_file():
        evaluation = json.loads(args.evaluation.read_text(encoding="utf-8"))
        per_class = evaluation["per_class"]
        sample = next(iter(per_class.values()), {})
        key = next((k for k in ("ap_50_90", "historical_ap_50_95", "ap_mean") if k in sample), None)
        if key:
            means = {c: per_class[c][key] for c in per_class if per_class[c].get(key) is not None}
            report["ap"] = {
                "metric": key,
                "overall": round(sum(means.values()) / len(means), 4) if means else None,
                "tail_classes": round(sum(means[c] for c in tail_classes if c in means)
                                      / max(len([c for c in tail_classes if c in means]), 1), 4),
                "per_class": {c: round(v, 4) for c, v in sorted(means.items())}}

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"{args.label} ({args.scope}, n={len(scoped)})")
    print("  support    n   recall@25  recall@50  no-instance  died-cluster  died-export")
    for _, _, name in BUCKETS:
        value = report["by_support"][name]
        if not value.get("instances"):
            continue
        print(f"  {name:9s} {value['instances']:4d}   {value['recall_25']:.3f}      "
              f"{value['recall_50']:.3f}      {value['no_instance_at_all']:.3f}        "
              f"{value['died_at_clustering']:.3f}         {value['died_at_export']:.3f}")
    for name in ("head", "common", "tail"):
        value = report["by_frequency"][name]
        if value.get("instances"):
            print(f"  {name:9s} {value['instances']:4d}   {value['recall_25']:.3f}      "
                  f"{value['recall_50']:.3f}      {value['no_instance_at_all']:.3f}        "
                  f"{value['died_at_clustering']:.3f}         {value['died_at_export']:.3f}")
    if "ap" in report:
        print(f"  AP {report['ap']['metric']}: overall={report['ap']['overall']} "
              f"tail={report['ap']['tail_classes']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
