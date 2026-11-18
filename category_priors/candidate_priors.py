"""Category-prior candidate scoring for the lab baseline.

This module is deliberately a scorer, not a gate that silently changes outputs.
It loads the ScanNet metric prior table, applies the class aliases used by the
existing class-posterior code, and returns size/shape scores for every candidate
in the pre-filter ledger.  No GT, no lab output labels, no AP.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

# Same alias policy as category_priors.class_posterior.
ALIASES = {
    "socket": "power outlet",
    "phone": "telephone",
    "vase": "container",
    "key": "decoration",
    "switch": "light switch",
    "painting": "picture",
    "sofa": "couch",
    "foliage": "plant",
    "flower": "plant",
}

DEFAULT_FRACTIONS = (0.3, 0.4, 0.5, 0.6, 0.75, 0.9, 1.0)


def _logsumexp(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64)
    top = float(np.max(values))
    return top + float(np.log(np.exp(values - top).mean()))


def _gaussian_logpdf_diag(values: np.ndarray, mean: np.ndarray, std: np.ndarray) -> float:
    std = np.maximum(np.asarray(std, dtype=np.float64), 1e-6)
    z = (np.asarray(values, dtype=np.float64) - mean) / std
    return float(-0.5 * np.sum(z * z + np.log(2.0 * math.pi * std * std)))


@dataclass(frozen=True)
class SizePriorRow:
    requested_class: str
    prior_class: str | None
    count: int
    mean_desc: tuple[float, float, float] | None
    std_desc: tuple[float, float, float] | None
    available: bool

    @property
    def strength(self) -> float:
        return min(1.0, self.count / 10.0) if self.available else 0.0


@dataclass(frozen=True)
class SizePriorTable:
    rows: dict[str, SizePriorRow]
    global_mean: np.ndarray
    global_std: np.ndarray

    def for_class(self, name: str) -> SizePriorRow:
        key = str(name).strip().lower()
        if key in self.rows:
            return self.rows[key]
        prior_name = ALIASES.get(key)
        if prior_name and prior_name in self.rows:
            return self.rows[prior_name]
        return SizePriorRow(key, None, 0, None, None, False)


def load_size_prior(path: str | Path) -> SizePriorTable:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    names = [str(name).strip().lower() for name in payload["class_names"]]
    means = np.asarray(payload["log_dimensions_mean"], dtype=np.float64)
    stds = np.asarray(payload["log_dimensions_std"], dtype=np.float64)
    counts = np.asarray(payload.get("counts", [0] * len(names)), dtype=np.int64)
    rows: dict[str, SizePriorRow] = {}
    valid = []
    for index, name in enumerate(names):
        count = int(counts[index])
        available = bool(count > 0 and np.isfinite(means[index]).all() and np.isfinite(stds[index]).all())
        row = SizePriorRow(
            requested_class=name,
            prior_class=name if available else None,
            count=count,
            mean_desc=tuple(float(v) for v in means[index]) if available else None,
            std_desc=tuple(float(v) for v in stds[index]) if available else None,
            available=available,
        )
        rows[name] = row
        if available:
            valid.append(index)
    if not valid:
        raise ValueError("prior table has no usable class rows")
    global_mean = np.median(means[valid], axis=0)
    global_std = np.median(stds[valid], axis=0)
    return SizePriorTable(rows=rows, global_mean=global_mean, global_std=global_std)


def truncated_size_loglik(
    extents_m: Sequence[float],
    prior: SizePriorRow,
    fractions: Sequence[float] = DEFAULT_FRACTIONS,
    *,
    fallback: bool = True,
) -> tuple[float, str]:
    """log p(observed extents | class), marginalising unknown visible fraction.

    Extents are sorted descending to match the prior table's dimension order.
    A partial candidate is allowed to support a larger class; the score is not
    a whole-object box threshold.
    """
    values = np.sort(np.asarray(extents_m, dtype=np.float64))[::-1]
    if values.shape != (3,) or not np.isfinite(values).all() or np.any(values <= 0):
        return float("-inf"), "invalid_extents"
    if prior.available:
        mean = np.asarray(prior.mean_desc, dtype=np.float64)
        std = np.asarray(prior.std_desc, dtype=np.float64)
        source = prior.prior_class or "prior"
    elif fallback:
        table_placeholder = getattr(prior, "_global", None)
        if table_placeholder is None:
            return float("-inf"), "missing_prior"
        mean, std = table_placeholder
        source = "global"
    else:
        return float("-inf"), "missing_prior"
    log_dims = np.log(np.maximum(values, 1e-4))
    terms = []
    for fraction in fractions:
        shifted = log_dims - np.log(float(fraction))
        terms.append(
            _gaussian_logpdf_diag(shifted, mean, std) - 3.0 * np.log(float(fraction))
        )
    return _logsumexp(np.asarray(terms)), source


def size_score(
    extents_m: Sequence[float],
    table: SizePriorTable,
    class_name: str,
) -> dict:
    prior = table.for_class(class_name)
    if not prior.available:
        # Use a class-agnostic fallback for classes absent from the table.
        values = np.sort(np.asarray(extents_m, dtype=np.float64))[::-1]
        if values.shape != (3,) or not np.isfinite(values).all() or np.any(values <= 0):
            return {"available": False, "loglik": None, "source": "invalid", "strength": 0.0}
        mean, std = table.global_mean, table.global_std
        log_dims = np.log(np.maximum(values, 1e-4))
        terms = [
            _gaussian_logpdf_diag(log_dims - np.log(float(f)), mean, std)
            - 3.0 * np.log(float(f))
            for f in DEFAULT_FRACTIONS
        ]
        return {
            "available": False,
            "loglik": _logsumexp(np.asarray(terms)),
            "source": "global",
            "strength": 0.0,
            "prior_class": None,
            "prior_count": 0,
        }
    loglik, source = truncated_size_loglik(extents_m, prior)
    return {
        "available": True,
        "loglik": float(loglik),
        "source": source,
        "strength": prior.strength,
        "prior_class": prior.prior_class,
        "prior_count": prior.count,
    }


def shape_features(pca_ratios: Sequence[float]) -> dict:
    """Return finite, class-agnostic shape descriptors.

    The values are evidence for ranking, not a hard objectness test.  A planar
    book and a volumetric cup both have valid shape; the scorer must not prefer
    one globally.
    """
    ratios = np.asarray(pca_ratios, dtype=np.float64).reshape(-1)
    if len(ratios) < 2 or not np.isfinite(ratios).all():
        return {"valid": False, "ratio_mid": 0.0, "ratio_min": 0.0, "volume_ratio": 0.0}
    ratios = np.clip(ratios, 1e-6, 1.0)
    return {
        "valid": True,
        "ratio_mid": float(ratios[0]),
        "ratio_min": float(ratios[1]),
        "volume_ratio": float(ratios[0] * ratios[1]),
    }


def score_candidates(
    candidates: Iterable[Mapping],
    table: SizePriorTable,
    *,
    include_shape: bool = False,
    include_2d: bool = False,
) -> list[dict]:
    rows = []
    for candidate in candidates:
        row = dict(candidate)
        size = size_score(row.get("extents_m", []), table, str(row.get("class", "")))
        row["size_score"] = size
        shape = shape_features(row.get("pca_ratios", []))
        row["shape_score"] = shape
        score = 0.0
        # Size is the primary teacher signal; shape/2D remain additive evidence.
        if size.get("loglik") is not None and math.isfinite(float(size["loglik"])):
            score += float(size["loglik"]) * max(0.25, float(size.get("strength", 0.0)))
        if include_shape:
            score += 2.0 * math.log(max(shape.get("ratio_min", 1e-6), 1e-6))
        if include_2d:
            coverage = float(row.get("class_mask_coverage", 0.0) or 0.0)
            score += 2.0 * coverage
        row["candidate_score"] = float(score)
        rows.append(row)
    return rows


def rank_candidates(rows: Sequence[Mapping], key: str = "candidate_score") -> list[dict]:
    return sorted((dict(row) for row in rows), key=lambda row: float(row.get(key, 0.0)), reverse=True)


__all__ = [
    "SizePriorRow",
    "SizePriorTable",
    "load_size_prior",
    "truncated_size_loglik",
    "size_score",
    "shape_features",
    "score_candidates",
    "rank_candidates",
]
