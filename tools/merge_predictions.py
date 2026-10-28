"""Merge recovered instance candidates into a B0 prediction.

Recovered candidates come from single 2D masks, so the same object can be found
from several seeds. Candidates are deduplicated by member overlap, dropped when
they mostly repeat an existing B0 instance, and finally renumbered so that
``point_labels`` and ``instances`` stay consistent.

    python tools/merge_predictions.py --b0 output.json --recovery recovery/<scene>.json \
        --output merged/<scene>/output.json --report merged/<scene>/merge.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from category_priors.prediction_contract import normalize_prediction  # noqa: E402

OVERLAP_DROP = 0.5


def overlap(a: np.ndarray, b: np.ndarray) -> float:
    if not len(a) or not len(b):
        return 0.0
    return len(np.intersect1d(a, b)) / len(np.union1d(a, b))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--b0", type=Path, required=True)
    parser.add_argument("--recovery", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()

    b0 = json.loads(args.b0.read_text(encoding="utf-8"))
    labels = np.asarray(b0["point_labels"], dtype=np.int64)
    instances = {int(k): v for k, v in b0["instances"].items()}
    existing = {int(k): np.flatnonzero(labels == int(k)) for k in instances}

    payload = json.loads(args.recovery.read_text(encoding="utf-8"))
    candidates = sorted(payload["candidates"], key=lambda c: len(c["members"]), reverse=True)

    added, used = [], []
    dropped_existing = dropped_duplicate = 0
    next_id = max(instances, default=-1) + 1
    for candidate in candidates:
        members = np.asarray(candidate["members"], dtype=np.int64)
        if not len(members):
            continue
        if any(overlap(members, value) > OVERLAP_DROP for value in existing.values()):
            dropped_existing += 1
            continue
        if any(overlap(members, value) > OVERLAP_DROP for value in used):
            dropped_duplicate += 1
            continue
        used.append(members)
        instance_id = next_id
        next_id += 1
        labels[members] = instance_id
        instances[instance_id] = {
            "class": candidate["class"],
            "score": float(candidate.get("inside_ratio", 0.5)),
            "bbox": [],
            "recovered": True,
            "seed_view": candidate.get("seed_view"),
            "support_views": candidate.get("support_views", []),
        }
        added.append({"instance_id": instance_id, "class": candidate["class"],
                      "members": int(len(members)),
                      "seed_view": candidate.get("seed_view"),
                      "support_views": candidate.get("support_views", [])})

    merged = dict(b0)
    # The evaluator contracts declared instances into contiguous ids before
    # scoring; appending high ids without renumbering makes every recovered
    # instance invisible to it, so normalise exactly like postprocess does.
    contracted = normalize_prediction(labels, instances)
    merged["point_labels"] = contracted.point_labels.tolist()
    merged["instances"] = contracted.instances
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(merged), encoding="utf-8")

    report = {"scene": payload.get("scene"), "b0_instances": len(b0["instances"]),
              "candidates": len(candidates), "added": len(added),
              "dropped_existing": dropped_existing,
              "dropped_duplicate": dropped_duplicate,
              "new_instances": added}
    if args.report:
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("scene", "b0_instances", "candidates", "added")},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
