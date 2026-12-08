"""Rescore the teacher pipeline's small-class instances with the category size prior.

The teacher's ``other_classes`` branch (B1) recovers some small objects but also exports
many junk clusters of small classes (book: 82 predictions for 20 GT; AP25 fell from
0.047 to 0.006 against B0). "Is this the size of a book?" is exactly what a category
size prior can answer, and the answer only concerns instances *declared* as a small
class, so large-object predictions are untouched by construction.

For every exported instance whose class is one of ``--classes`` (default: the teacher's
small classes that exist in SAGA20), the robust extents of its Gaussians are compared
with the class's log-dimension Gaussian from ``metric-priors-train-v2.json`` (ScanNet
train). The squared Mahalanobis distance ``d2`` gives a weight

    w = 1                          if d2 <= chi2_3(0.95)   (inside the 95% region)
    w = exp(-(d2 - chi2_3(0.95)) / 2)   otherwise

and ``score' = score * w``. An instance whose rescored ``score'`` falls below the
pipeline's own ``label_threshold`` (0.3 in ``postprocess.py``) is dropped, exactly as the
pipeline drops instances whose class vote is below that threshold. No new threshold is
tuned.

Modes (one variable at a time):

``prior``     the instance's declared class's own prior (treatment)
``shuffle``   class <-> prior pairing permuted over the SAGA20 classes (``--seed``);
              tests whether the *correct* pairing matters
``agnostic``  one pooled prior fitted on the samples of all ``--classes``; tests whether
              "small-object-sized" alone explains the effect
``none``      copy (sanity: must reproduce the input metrics exactly)

    python tools/prior_rescore.py --predictions <b1-seed42> --saga-root <scannet-saga> \
        --scenes configs/baseline/phase1-scenes.json --mode prior --output <out>/prior
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from category_priors.size_prior import (CHI2_3_95, LABEL_THRESHOLD, PLY,  # noqa: E402,F401
                                        TEACHER_SMALL_CLASSES, PriorTable, mahalanobis2,
                                        rescore_scene, robust_extents, weight_from_d2)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--saga-root", type=Path, required=True)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--priors", type=Path,
                        default=ROOT / "configs/baseline/metric-priors-train-v2.json")
    parser.add_argument("--mode", choices=("prior", "shuffle", "agnostic", "none"),
                        required=True)
    parser.add_argument("--classes", nargs="+", default=list(TEACHER_SMALL_CLASSES))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from category_priors.evaluator import load_ply_xyz

    classes = tuple(name.lower() for name in args.classes)
    priors = None if args.mode == "none" else PriorTable(args.priors, classes, args.mode,
                                                          args.seed)
    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
    args.output.mkdir(parents=True, exist_ok=True)
    all_records, missing = [], []
    for scene in scenes:
        source = args.predictions / scene / "output.json"
        ply = args.saga_root / scene / PLY
        if not (source.is_file() and ply.is_file()):
            missing.append(scene)
            continue
        output = json.loads(source.read_text(encoding="utf-8"))
        target = args.output / scene
        target.mkdir(parents=True, exist_ok=True)
        if priors is None:
            shutil.copyfile(source, target / "output.json")
            continue
        rescored, records = rescore_scene(output, load_ply_xyz(ply), priors, classes)
        (target / "output.json").write_text(json.dumps(rescored), encoding="utf-8")
        all_records.extend({"scene": scene, **record} for record in records)

    summary = {
        "mode": args.mode, "seed": args.seed, "classes": list(classes),
        "label_threshold": LABEL_THRESHOLD, "chi2_95": CHI2_3_95,
        "predictions": str(args.predictions), "priors": str(args.priors),
        "scenes_missing": missing,
        "classes_without_prior": getattr(priors, "missing", []),
        "pairing": getattr(priors, "pairing", None),
        "pooled_samples": getattr(priors, "pooled_samples", None),
        "rescored": len(all_records),
        "dropped": sum(record["dropped"] for record in all_records),
        "dropped_by_class": {name: sum(r["dropped"] for r in all_records if r["class"] == name)
                             for name in classes},
        "rescored_by_class": {name: sum(r["class"] == name for r in all_records)
                              for name in classes},
        "records": all_records,
    }
    (args.output / "rescore_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({key: summary[key] for key in
                      ("mode", "seed", "rescored", "dropped", "dropped_by_class",
                       "classes_without_prior", "scenes_missing")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
