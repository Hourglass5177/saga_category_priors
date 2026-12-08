"""Replay the teacher pipeline's export step offline with a different class decision (CPU).

``postprocess.py`` ends with ``finalize_prediction``: an instance's class is the argmax of
its 32-class vote ratios (votes / all votes incl. background) and it is exported only if
that ratio is >= ``label_threshold`` (0.3) and the class is one of SAGA20. The stage trace
keeps everything this step needs (``final_internal_labels``, ``vote_ratios_32``), so the
step can be replayed without a GPU:

``--merge-synonyms``  add the votes of prompt synonyms to their SAGA20 class before the
                      argmax (flower, foliage -> plant; lighting -> lamp). Without it an
                      instance voted "flower" is dropped because "flower" is not SAGA20.
``--low-threshold t`` export instances whose ratio is in [t, label_threshold) as well.
                      They rank below every instance the pipeline already exports (scores
                      < 0.3), so per-class AP cannot fall; precision can.
``--uncertain-gate``  only for those low-score instances: keep them only if the class size
                      prior accepts their Gaussian extents (``prior``), with the shuffled
                      (``shuffle``) or class-agnostic (``agnostic``) control.

With no option the replay must reproduce ``output.json`` exactly (checked with --verify).

    python tools/refinalize.py --run <run>/b0 --saga-root <run>/saga_root --scenes s.json \
        --output-root <out> --merge-synonyms --low-threshold 0.1 --uncertain-gate prior \
        --prior-path configs/baseline/metric-priors-train-v2.json --gate range --tau 3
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

PLY = "output_models/point_cloud/iteration_30000/scene_point_cloud.ply"
SYNONYMS = {"flower": "plant", "foliage": "plant", "lighting": "lamp"}


def merge_synonym_votes(ratios: np.ndarray, classes: tuple[str, ...]) -> np.ndarray:
    merged = np.asarray(ratios, dtype=np.float64).copy()
    for alias, target in SYNONYMS.items():
        if alias in classes and target in classes:
            merged[classes.index(target)] += merged[classes.index(alias)]
            merged[classes.index(alias)] = 0.0
    return merged


def refinalize_scene(scene: str, args, priors, classes: tuple[str, ...], saga20: tuple[str, ...]):
    from category_priors.evaluator import load_ply_xyz
    from category_priors.prediction_finalization import (finalize_prediction,
                                                         prediction_output_payload)
    from category_priors.size_prior import robust_extents

    trace = np.load(args.run / scene / "stage_trace.npz")
    meta = json.loads((args.run / scene / "stage_trace.json").read_text(encoding="utf-8"))
    original = json.loads((args.run / scene / "output.json").read_text(encoding="utf-8"))
    labels = trace["final_internal_labels"]
    xyz = load_ply_xyz(args.saga_root / scene / PLY).astype(np.float32)
    ratios = {int(k): np.asarray(v, dtype=np.float64) for k, v in meta["vote_ratios_32"].items()}
    if args.merge_synonyms:
        ratios = {k: merge_synonym_votes(v, classes) for k, v in ratios.items()}
    threshold = args.label_threshold if args.low_threshold is None else args.low_threshold
    finalized = finalize_prediction(
        point_labels=labels, xyz_scene=xyz,
        is_big_gaussian=np.asarray(original["is_big_gaussian"], dtype=bool),
        vote_ratios_by_raw=ratios, class_names=classes, selected_classes=saga20,
        label_threshold=threshold)
    output = prediction_output_payload(
        finalized, is_big_gaussian=np.asarray(original["is_big_gaussian"], dtype=bool),
        is_transparent_gaussian=np.asarray(original["is_transparent_gaissian"], dtype=bool))
    records = []
    if args.uncertain_gate != "none":
        point_labels = np.asarray(output["point_labels"], dtype=np.int64)
        kept = {}
        for key, entry in output["instances"].items():
            name = str(entry["class"]).lower()
            if float(entry["score"]) >= args.label_threshold or name not in priors.table:
                kept[key] = entry
                continue
            extents = robust_extents(xyz[point_labels == int(key)].astype(np.float64))
            weight, distance = priors.weight(name, extents)
            record = {"id": int(key), "class": name, "score": round(float(entry["score"]), 4),
                      "extents_m": [round(float(v), 4) for v in extents],
                      "distance": None if distance is None else round(float(distance), 3),
                      "weight": round(float(weight), 4), "dropped": weight < 0.5}
            records.append(record)
            if not record["dropped"]:
                kept[key] = entry
        output["instances"] = kept
    low = sum(float(e["score"]) < args.label_threshold for e in output["instances"].values())
    return output, original, records, low


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--saga-root", type=Path, required=True)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--label-threshold", type=float, default=0.3)
    parser.add_argument("--merge-synonyms", action="store_true")
    parser.add_argument("--low-threshold", type=float, default=None)
    parser.add_argument("--uncertain-gate", choices=("none", "prior", "shuffle", "agnostic"),
                        default="none")
    parser.add_argument("--prior-path", type=Path, default=None)
    parser.add_argument("--gate", choices=("chi2", "range"), default="range")
    parser.add_argument("--tau", type=float, default=3.0)
    parser.add_argument("--prior-seed", type=int, default=0)
    parser.add_argument("--verify", action="store_true",
                        help="assert the replay equals output.json (use with no options)")
    args = parser.parse_args()

    from category_priors.candidate_bank import SAGA20_CLASSES
    from category_priors.size_prior import DEFAULT_PRIOR_PATH, PriorTable
    from postprocess import DEFAULT_CLASSES

    classes = tuple(DEFAULT_CLASSES)
    saga20 = tuple(SAGA20_CLASSES)
    priors = None
    if args.uncertain_gate != "none":
        priors = PriorTable(args.prior_path or DEFAULT_PRIOR_PATH,
                            tuple(name.lower() for name in saga20), args.uncertain_gate,
                            args.prior_seed, gate=args.gate, tau=args.tau)
    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
    if args.only:
        scenes = [s for s in scenes if s in set(args.only)]
    summary = {"options": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
               "pairing": getattr(priors, "pairing", None), "scenes": {}}
    for scene in scenes:
        output, original, records, low = refinalize_scene(scene, args, priors, classes, saga20)
        if args.verify:
            same = (output["point_labels"] == original["point_labels"]
                    and output["instances"] == original["instances"])
            if not same:
                raise SystemExit(f"{scene}: replay differs from output.json")
        target = args.output_root / scene / "output.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(output), encoding="utf-8")
        summary["scenes"][scene] = {"instances": len(output["instances"]),
                                    "original": len(original["instances"]),
                                    "low_score": low, "gate_dropped": sum(r["dropped"] for r in records),
                                    "gate_records": records}
        print(f"{scene}: {len(original['instances'])} -> {len(output['instances'])} "
              f"(low {low}, gate dropped {sum(r['dropped'] for r in records)})", flush=True)
    (args.output_root / "refinalize_summary.json").write_text(json.dumps(summary, indent=1),
                                                             encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
