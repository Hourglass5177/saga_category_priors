"""Does the ScanNet++ prior actually name ScanNet++ objects better than the ScanNet one?

This is the question the whole prior swap exists to answer, and it can be asked without
reconstructing anything: every ScanNet++ instance already carries a metric oriented
bounding box, so class identification can be measured directly on the annotation.

Two things have to be right for the answer to mean anything:

* **no leakage** -- the evaluation scenes must be excluded when fitting the prior being
  evaluated, otherwise v3 is scored on its own training data;
* **one ruler** -- both priors are restricted to the classes they share, and both are
  scored with the same rule (which class the box looks most like), so the comparison is
  between priors and not between candidate lists.

    python tools/prior_holdout.py --holdout-scenes scratch/E/shortlist.json \
        --output outputs/prior-holdout.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.scannetpp_priors import (RAW_TO_CANONICAL, build_priors,  # noqa: E402
                                    collect_samples)

TARGET_CLASSES = ("cup", "socket", "phone", "speaker", "switch", "book", "lamp", "trash can")


def load_holdout(path: Path) -> set[str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    scenes = payload.get("recommended") or [item["sid"] for item in payload.get("scenes", [])]
    if not scenes:
        raise SystemExit("holdout file lists no scenes")
    return set(scenes)


def evaluate(prior_path: Path, rows: list[dict], classes: list[str]) -> dict:
    """Top-1 accuracy of one prior on the held-out instances."""
    from category_priors.class_posterior import gaussian_logpdf, load_fusion_priors

    prior = load_fusion_priors(prior_path)
    column = {}
    for name, index in zip(prior.candidates, prior.prior_columns):
        column.setdefault(name, index)
    usable = [name for name in classes if name in column]
    if not usable:
        raise SystemExit(f"{prior_path} shares none of the candidate classes")
    hits = 0
    per_class: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "hit": 0})
    for row in rows:
        dims = np.asarray(row["dimensions"], dtype=np.float64)
        scores = gaussian_logpdf(np.log(np.maximum(dims, 1e-4)), prior.mean, prior.covariance)
        best = usable[int(np.argmax([scores[column[name]] for name in usable]))]
        per_class[row["class"]]["n"] += 1
        if best == row["class"]:
            hits += 1
            per_class[row["class"]]["hit"] += 1
    return {
        "prior": str(prior_path),
        "candidates": usable,
        "instances": len(rows),
        "top1": round(hits / max(len(rows), 1), 4),
        "per_class": {name: dict(values) for name, values in sorted(per_class.items())},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-root", type=Path,
                        default=Path("/mnt/3dgs-archive/scannetpp_raw"))
    parser.add_argument("--holdout-scenes", type=Path, required=True)
    parser.add_argument("--v2", type=Path,
                        default=Path("configs/baseline/metric-priors-train-v2.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-samples", type=int, default=10)
    args = parser.parse_args()

    holdout = load_holdout(args.holdout_scenes)
    samples, _, _, files = collect_samples(args.raw_root, max_axis=20.0, min_axis=0.005)
    if not samples:
        raise SystemExit("no annotated instances found")

    # held-out scene instances: read the same files, keep only the held-out ones
    rows = []
    for path in sorted(args.raw_root.glob("data/*/scans/segments_anno.json")):
        sid = path.parents[1].name
        if sid not in holdout:
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        for group in payload.get("segGroups", []):
            label = str(group.get("label", "")).strip().lower()
            canonical = RAW_TO_CANONICAL.get(label)
            axes = (group.get("obb") or {}).get("axesLengths")
            if canonical is None or not axes or len(axes) != 3:
                continue
            dims = np.sort(np.asarray(axes, dtype=np.float64))[::-1]
            if not np.isfinite(dims).all() or dims[2] < 0.005 or dims[0] > 20.0:
                continue
            rows.append({"scene": sid, "class": canonical, "dimensions": dims.tolist()})
    if not rows:
        raise SystemExit("the held-out scenes produced no instances")

    # refit the ScanNet++ prior without the held-out scenes
    train_samples = {}
    for name, values in samples.items():
        train_samples[name] = values
    kept = defaultdict(list)
    for path in sorted(args.raw_root.glob("data/*/scans/segments_anno.json")):
        sid = path.parents[1].name
        if sid in holdout:
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        for group in payload.get("segGroups", []):
            label = str(group.get("label", "")).strip().lower()
            canonical = RAW_TO_CANONICAL.get(label)
            axes = (group.get("obb") or {}).get("axesLengths")
            if canonical is None or not axes or len(axes) != 3:
                continue
            dims = np.sort(np.asarray(axes, dtype=np.float64))[::-1]
            if not np.isfinite(dims).all() or dims[2] < 0.005 or dims[0] > 20.0:
                continue
            kept[canonical].append(dims)
    required = {row["class"] for row in rows}
    missing = sorted(required - set(kept))
    if missing:
        raise SystemExit(f"held-out classes absent from the fit: {missing}")

    holdout_prior = build_priors(kept, shrinkage=0.1, reliability_k=20.0,
                                 min_samples=args.min_samples, low=0.01, high=0.99,
                                 source={"dataset": "scannetpp", "held_out": sorted(holdout)})
    tmp = args.output.parent
    tmp.mkdir(parents=True, exist_ok=True)
    holdout_path = tmp / "priors-v3-holdout.json"
    holdout_path.write_text(json.dumps(holdout_prior), encoding="utf-8")

    from category_priors.class_posterior import ALIAS, load_fusion_priors
    v2 = load_fusion_priors(args.v2)
    v3 = load_fusion_priors(holdout_path)
    shared = [name for name in v2.candidates if name in set(v3.candidates)]
    if not shared:
        raise SystemExit("the two priors share no candidate class")

    report = {
        "holdout_scenes": sorted(holdout),
        "holdout_instances": len(rows),
        "annotation_files_used_for_fit": files,
        "shared_candidates": shared,
        "target_classes": {
            name: sum(1 for row in rows if row["class"] in {ALIAS.get(name, name), name})
            for name in TARGET_CLASSES
        },
        "v2": evaluate(args.v2, rows, shared),
        "v3_holdout": evaluate(holdout_path, rows, shared),
    }
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("holdout_instances", "shared_candidates")},
                     ensure_ascii=False))
    for arm in ("v2", "v3_holdout"):
        print(f"{arm}: top1 {report[arm]['top1']:.3f} over {report[arm]['instances']} instances")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
