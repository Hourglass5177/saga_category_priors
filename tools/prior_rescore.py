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
import math
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from category_priors.class_posterior import ALIAS  # noqa: E402

TEACHER_SMALL_CLASSES = ("book", "cup", "phone", "socket", "switch")
LABEL_THRESHOLD = 0.3  # postprocess.py --label_threshold default
CHI2_3_95 = 7.814727903251178  # scipy.stats.chi2.ppf(0.95, 3)
PLY = "output_models/point_cloud/iteration_30000/scene_point_cloud.ply"


def robust_extents(points: np.ndarray, low: float = 2.0, high: float = 98.0) -> np.ndarray:
    """Descending PCA extents from the 2-98th percentiles, Gaussian floaters ignored.

    A single far floater both stretches the extent and tilts the PCA axes, so points
    farther from the median than the 98th-percentile distance are dropped before the
    axes are estimated.
    """
    if len(points) < 4:
        span = points.max(axis=0) - points.min(axis=0) if len(points) else np.zeros(3)
        return np.sort(span)[::-1]
    distance = np.linalg.norm(points - np.median(points, axis=0), axis=1)
    core = points[distance <= np.percentile(distance, high)]
    if len(core) < 4:
        core = points
    centred = core - core.mean(axis=0)
    _, vectors = np.linalg.eigh(np.cov(centred.T))
    local = centred @ vectors
    extents = np.percentile(local, high, axis=0) - np.percentile(local, low, axis=0)
    return np.sort(extents)[::-1]


def mahalanobis2(log_dims: np.ndarray, mean: np.ndarray, covariance: np.ndarray) -> float:
    difference = log_dims - mean
    return float(difference @ np.linalg.pinv(covariance) @ difference)


def weight_from_d2(d2: float) -> float:
    return 1.0 if d2 <= CHI2_3_95 else math.exp(-0.5 * (d2 - CHI2_3_95))


class PriorTable:
    """Per-SAGA-class (mean, covariance) of log descending extents, in metres."""

    def __init__(self, path: Path, classes: tuple[str, ...], mode: str, seed: int):
        payload = json.loads(path.read_text(encoding="utf-8"))
        names = [str(name).lower() for name in payload["class_names"]]
        means = np.asarray(payload["log_dimensions_mean"], dtype=np.float64)
        covs = np.asarray(payload["log_dimensions_cov"], dtype=np.float64)
        valid = np.asarray(payload.get("variance_valid", [True] * len(names)), dtype=bool)

        from category_priors.taxonomy import load_taxonomy

        self.saga = [name.lower() for name in load_taxonomy().canonical_classes]
        table: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for saga_name in self.saga:
            prior_name = ALIAS.get(saga_name, saga_name)
            if prior_name in names and valid[names.index(prior_name)]:
                position = names.index(prior_name)
                table[saga_name] = (means[position], covs[position])
        self.missing = sorted(set(classes) - set(table))

        if mode == "shuffle":
            keys = sorted(table)
            rng = np.random.default_rng(seed)
            permuted = list(keys)
            while any(a == b for a, b in zip(keys, permuted)):
                rng.shuffle(permuted)
            table = {key: table[other] for key, other in zip(keys, permuted)}
            self.pairing = dict(zip(keys, permuted))
        elif mode == "agnostic":
            wanted = {ALIAS.get(name, name) for name in classes}
            logs = [np.log(np.sort(np.maximum(np.asarray(row["dimensions_m"], float), 1e-4))[::-1])
                    for row in payload["samples"] if str(row["class_name"]).lower() in wanted]
            logs = np.asarray(logs)
            pooled = (logs.mean(axis=0), np.cov(logs.T))
            table = {key: pooled for key in table}
            self.pooled_samples = int(len(logs))
        self.table = table

    def weight(self, class_name: str, extents: np.ndarray) -> tuple[float, float | None]:
        entry = self.table.get(class_name)
        if entry is None:
            return 1.0, None
        d2 = mahalanobis2(np.log(np.maximum(extents, 1e-4)), *entry)
        return weight_from_d2(d2), d2


def rescore_scene(output: dict, xyz: np.ndarray, priors: PriorTable | None,
                  classes: tuple[str, ...]) -> tuple[dict, list[dict]]:
    labels = np.asarray(output["point_labels"], dtype=np.int64)
    instances = output.get("instances", {})
    kept, records = {}, []
    for key, entry in instances.items():
        class_name = str(entry.get("class", "")).strip().lower()
        if priors is None or class_name not in classes or int(key) < 0:
            kept[key] = entry
            continue
        members = np.flatnonzero(labels == int(key))
        extents = robust_extents(xyz[members])
        w, d2 = priors.weight(class_name, extents)
        new_score = float(entry["score"]) * w
        record = {"id": int(key), "class": class_name, "support": int(len(members)),
                  "extents_m": [round(float(v), 4) for v in extents],
                  "d2": None if d2 is None else round(d2, 3), "weight": round(w, 4),
                  "score": float(entry["score"]), "new_score": round(new_score, 6),
                  "dropped": new_score < LABEL_THRESHOLD}
        records.append(record)
        if not record["dropped"]:
            kept[key] = {**entry, "score": new_score}
    result = dict(output)
    result["instances"] = kept
    return result, records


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
