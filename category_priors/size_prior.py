"""Category size prior for the teacher pipeline's small classes.

"Is this the size of a book?" -- the robust PCA extents of an instance's Gaussians are
compared with the class's log-dimension Gaussian (``metric-priors-train-v2.json``, ScanNet
train). The squared Mahalanobis distance ``d2`` gives a weight

    w = 1                               if d2 <= chi2_3(0.95)
    w = exp(-(d2 - chi2_3(0.95)) / 2)   otherwise

used in two places (no new threshold; ``label_threshold`` is the pipeline's own 0.3):

* ``gate_branch_cluster`` -- inside the other_classes branch, a cluster whose weight is
  below ``label_threshold`` could not survive export even with a perfect vote
  (score <= 1), so it is not created and its points stay with the main partition;
* ``rescore_scene`` -- before export, a small-class instance's score becomes
  ``score * w`` and is dropped below ``label_threshold`` (offline A2 rule).

Coordinates are assumed to be metres (ScanNet / prepared ScanNet++ scenes).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from category_priors.class_posterior import ALIAS

DEFAULT_PRIOR_PATH = Path(__file__).resolve().parents[1] / "configs/baseline/metric-priors-train-v2.json"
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
                  classes: tuple[str, ...],
                  label_threshold: float = LABEL_THRESHOLD) -> tuple[dict, list[dict]]:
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
                  "dropped": new_score < label_threshold}
        records.append(record)
        if not record["dropped"]:
            kept[key] = {**entry, "score": new_score}
    result = dict(output)
    result["instances"] = kept
    return result, records


def gate_branch_cluster(priors: PriorTable | None, class_name: str, xyz: np.ndarray,
                        classes: tuple[str, ...] = TEACHER_SMALL_CLASSES,
                        label_threshold: float = LABEL_THRESHOLD) -> dict | None:
    """Judge one other_classes cluster before it becomes an instance.

    Returns ``None`` when the class is not a prior class or has no prior (cluster kept,
    nothing recorded),
    otherwise a record whose ``dropped`` is ``weight < label_threshold``.
    """
    class_name = class_name.strip().lower()
    if priors is None or class_name not in classes or class_name not in priors.table:
        return None
    extents = robust_extents(np.asarray(xyz, dtype=np.float64))
    w, d2 = priors.weight(class_name, extents)
    return {"class": class_name, "support": int(len(xyz)),
            "extents_m": [round(float(v), 4) for v in extents],
            "d2": None if d2 is None else round(d2, 3), "weight": round(w, 4),
            "dropped": w < label_threshold}
