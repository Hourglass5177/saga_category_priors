"""Compare the size-conditioned arms against B0 on every metric that matters.

Three questions, in order:

1. did the long tail gain anything (``eval_tail_instances`` by support bucket)?
2. did the head pay for it (``eval_b0`` ten-threshold AP)?
3. was the gain produced by the *class* prior or merely by loosening the branch
   (A2 versus the class-agnostic A1)?

    python tools/compare_tail_arms.py \
        --b0 outputs/b0-20261029 --a1 outputs/tail-A1 --a2 outputs/tail-A2 \
        --gt outputs/b0-20261029/gt --saga-root ... --scenes configs/baseline/phase1-scenes.json \
        --output outputs/tail-comparison.json
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

SAGA = Path(__file__).resolve().parents[1]


def run(command: list[str]) -> str:
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode:
        raise SystemExit(f"command failed: {' '.join(command)}\n{result.stdout}\n{result.stderr}")
    return result.stdout


def tail_metrics(name: str, outputs: Path, args) -> dict:
    report = args.output.parent / f"tail-{name}.json"
    run([sys.executable, str(SAGA / "tools/eval_tail_instances.py"),
         "--predictions", str(outputs), "--gt", str(args.gt),
         "--saga-root", str(args.saga_root), "--scenes", str(args.scenes),
         "--output", str(report), "--label", name])
    return json.loads(report.read_text(encoding="utf-8"))


def ap(name: str, outputs: Path, args) -> dict:
    report = args.output.parent / f"ap-{name}.json"
    run([sys.executable, str(SAGA / "tools/eval_b0.py"),
         "--outputs", str(outputs), "--gt", str(args.gt),
         "--saga-root", str(args.saga_root), "--scenes", str(args.scenes),
         "--report", str(report)])
    payload = json.loads(report.read_text(encoding="utf-8"))
    aggregate = payload.get("aggregate", payload)
    return {key: aggregate.get(key) for key in
            ("historical_map_50_95", "map_50_95", "map_50", "map_25")}


def instance_counts(outputs: Path, scenes: list[str]) -> dict:
    total = 0
    for scene in scenes:
        path = outputs / scene / "output.json"
        if path.is_file():
            total += len(json.loads(path.read_text(encoding="utf-8"))["instances"])
    return {"instances": total}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--b0", type=Path, required=True)
    parser.add_argument("--a1", type=Path, required=True)
    parser.add_argument("--a2", type=Path, required=True)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--saga-root", type=Path, required=True)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
    payload = {"scenes": len(scenes)}
    for name, outputs in (("B0", args.b0), ("A1", args.a1), ("A2", args.a2)):
        tail = tail_metrics(name, outputs, args)
        payload[name] = {
            "tail": {bucket: tail["by_support"][bucket] for bucket in tail["by_support"]},
            "all": tail["all"],
            "ap": ap(name, outputs, args),
            "counts": instance_counts(outputs, scenes),
        }

    a2 = payload["A2"]["tail"]
    a1 = payload["A1"]["tail"]
    b0 = payload["B0"]["tail"]
    low = ("<100", "100-500", "500-1500")
    gained_a2 = sum(a2[bucket].get("recall_25", 0) * a2[bucket].get("instances", 0)
                    for bucket in low if bucket in a2)
    gained_a1 = sum(a1[bucket].get("recall_25", 0) * a1[bucket].get("instances", 0)
                    for bucket in low if bucket in a1)
    gained_b0 = sum(b0[bucket].get("recall_25", 0) * b0[bucket].get("instances", 0)
                    for bucket in low if bucket in b0)
    payload["summary"] = {
        "low_support_hits": {"B0": round(gained_b0, 2), "A1": round(gained_a1, 2),
                             "A2": round(gained_a2, 2)},
        "class_prior_gain_over_uniform": round(gained_a2 - gained_a1, 2),
        "ap_delta_A2_vs_B0": round(
            (payload["A2"]["ap"]["historical_map_50_95"] or 0.0)
            - (payload["B0"]["ap"]["historical_map_50_95"] or 0.0), 5),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload["summary"], ensure_ascii=False))
    for name in ("B0", "A1", "A2"):
        ap_block = payload[name]["ap"]
        print(f"{name}: instances={payload[name]['counts']['instances']} "
              f"AP10={ap_block.get('historical_map_50_95')} "
              f"low-buckets={ {b: payload[name]['tail'].get(b, {}).get('recall_25') for b in low} }")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
