"""Head / common / tail breakdown of a ScanNet200-SAGA20 evaluation.

Reads the ``per_class`` block of an evaluation report and the project's strata
file, then prints mean AP per frequency stratum. Tail is the seven classes the
strata file already declares; head and common split the rest by training count.

    python tools/strata_report.py --evaluation evaluation.json \
        --strata configs/baseline/evaluation-strata.json --json out.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

DEFAULT_STRATA = Path(__file__).resolve().parents[1] / "category_priors/evaluation_strata.json"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--strata", type=Path, default=DEFAULT_STRATA)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--label", default="")
    args = parser.parse_args()

    evaluation = json.loads(args.evaluation.read_text(encoding="utf-8"))
    strata = json.loads(args.strata.read_text(encoding="utf-8"))
    counts = strata["training_instance_counts"]
    tail = set(strata["tail_classes"]["names"])
    ranked = sorted(counts, key=lambda name: counts[name], reverse=True)
    head = set(ranked[: len(tail)])
    common = set(counts) - head - tail

    per_class = evaluation["per_class"]
    sample = next(iter(per_class.values()), {})
    ap_key = next((key for key in ("ap_50_90", "historical_ap_50_95", "ap_mean")
                   if key in sample), None)
    if ap_key is None:
        raise ValueError(f"no mean-AP key in per_class: {sorted(sample)}")
    result = {}
    for name, members in (("head", head), ("common", common), ("tail", tail)):
        values = [per_class[c][ap_key] for c in sorted(members)
                  if c in per_class and per_class[c].get(ap_key) is not None]
        gt = sum(per_class[c]["gt_instances"] for c in sorted(members)
                 if c in per_class)
        result[name] = {"classes": sorted(members), "evaluable": len(values),
                        "gt_instances": gt,
                        "ap_50_90": round(sum(values) / len(values), 4) if values else None}
    payload = {"label": args.label, "metric": ap_key, "strata": result,
               "overall_ap": evaluation["aggregate"].get(ap_key.replace("ap_", "map_")),
               "per_class": {c: per_class[c].get(ap_key) for c in per_class}}
    line = "  ".join(f"{k}={v['ap_50_90']}" for k, v in result.items())
    print(f"{args.label or args.evaluation.name}: overall={payload['overall_ap']}  {line}")
    for name, value in result.items():
        print(f"  {name:7s} n={value['evaluable']:2d} gt={value['gt_instances']:4d} {value['classes']}")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
