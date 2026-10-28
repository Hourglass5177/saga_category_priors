"""Calibrate fixed SAM observations and fuse their measured contributions.

Calibration records contain one physical object's observation, six measured
features, and TP/FN/FP/TN counts. Counts stay compressed: each observation adds
at most two weighted outcomes per model. Within each truth class, every object
has total weight one and its eligible observations have equal weight.

The two likelihoods are P(SAM=1 | truth=1) and P(SAM=1 | truth=0).
They are not foreground posteriors. This module does not change G2.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


OBSERVATION_FEATURES = (
    "projected_area_fraction",
    "crop_scale",
    "mask_source_area_ratio",
    "touches_boundary",
    "alternative_area_spread",
    "sam_quality",
)
PROBABILITY_EPSILON = 1e-4


def _features(value: Mapping[str, float] | Sequence[float]) -> np.ndarray:
    if isinstance(value, Mapping):
        value = [value[name] for name in OBSERVATION_FEATURES]
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (len(OBSERVATION_FEATURES),) or not np.isfinite(array).all():
        raise ValueError("features must contain six finite measured values")
    return array


def _category(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("category must be a string or None")
    return value.strip() or None


def _record(value: Mapping[str, Any]) -> dict[str, Any]:
    object_id = value.get("object_id")
    if not isinstance(object_id, str) or not object_id.strip():
        raise ValueError("object_id must identify a physical object")
    counts = np.asarray([value[name] for name in ("tp", "fn", "fp", "tn")], dtype=float)
    if not np.isfinite(counts).all() or np.any(counts < 0):
        raise ValueError("tp/fn/fp/tn must be finite nonnegative counts")
    if counts.sum() <= 0:
        raise ValueError("observation must contain at least one labeled sample")
    return {
        "object_id": object_id,
        "features": _features(value["features"]),
        "category": _category(value.get("category")),
        "counts": counts,
    }


@dataclass(frozen=True)
class _ConstantLikelihood:
    probability: float

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        p = np.full(len(x), self.probability, dtype=np.float64)
        return np.column_stack((1.0 - p, p))


def _weighted_outcomes(records: list[dict[str, Any]], truth: int):
    """Return record indices, binary outcomes, weights and object weight totals."""
    pair = (0, 1) if truth else (2, 3)
    eligible = [
        i for i, record in enumerate(records)
        if record["counts"][list(pair)].sum() > 0
    ]
    per_object = Counter(records[i]["object_id"] for i in eligible)
    indices, outcomes, weights = [], [], []
    for i in eligible:
        record = records[i]
        positive, negative = record["counts"][list(pair)]
        denominator = (positive + negative) * per_object[record["object_id"]]
        for outcome, count in ((1, positive), (0, negative)):
            if count > 0:
                indices.append(i)
                outcomes.append(outcome)
                weights.append(count / denominator)
    return (
        np.asarray(indices, dtype=np.int64),
        np.asarray(outcomes, dtype=np.int64),
        np.asarray(weights, dtype=np.float64),
        {object_id: 1.0 for object_id in sorted(per_object)},
    )


class ObservationCorrectionModel:
    """Two L2 logistic likelihood models with optional category-only biases.

    ``features`` follows ``OBSERVATION_FEATURES`` or is a mapping with those keys.
    ``scene_id`` and other record metadata are ignored by the model. Object IDs
    must be unique across scenes. Training/evaluation splits belong to the caller.

    A category model also fits the generic pair on exactly the same records.
    Missing and unseen categories use that generic pair, without extrapolating
    an arbitrary category bias. Constant outcomes use a Beta(1, 1) smoothed
    likelihood on the object-balanced weights; an empty truth class gives 0.5.
    """

    def __init__(self, *, include_category: bool = False):
        self.include_category = bool(include_category)

    @staticmethod
    def _fit_head(x, outcomes, weights):
        if len(np.unique(outcomes)) < 2:
            positive = float(weights[outcomes == 1].sum())
            return _ConstantLikelihood((positive + 1.0) / (float(weights.sum()) + 2.0))
        from sklearn.linear_model import LogisticRegression

        model = LogisticRegression(C=1.0, penalty="l2", solver="lbfgs", max_iter=1000)
        model.fit(x, outcomes, sample_weight=weights)
        return model

    def _category_columns(self, categories):
        columns = np.zeros((len(categories), len(self.categories_)), dtype=np.float64)
        lookup = {category: i for i, category in enumerate(self.categories_)}
        for row, category in enumerate(categories):
            if category in lookup:
                columns[row, lookup[category]] = 1.0
        return columns

    def fit(self, records: Iterable[Mapping[str, Any]]) -> "ObservationCorrectionModel":
        from sklearn.preprocessing import StandardScaler

        data = [_record(record) for record in records]
        if not data:
            raise ValueError("at least one calibration observation is required")
        x = np.stack([record["features"] for record in data])
        object_counts = Counter(record["object_id"] for record in data)
        observation_weights = np.asarray([
            1.0 / object_counts[record["object_id"]] for record in data
        ])
        # Scaling uses training observations only, with the same object balance.
        # Center before the weighted fit so exactly constant columns retain
        # zero variance even when repeated observations have fractional weights.
        origin = x[0].copy()
        self.scaler_ = StandardScaler().fit(x - origin, sample_weight=observation_weights)
        self.scaler_.mean_ += origin
        x = self.scaler_.transform(x)
        self.categories_ = tuple(sorted({
            record["category"] for record in data if record["category"] is not None
        }))
        x_category = np.column_stack((
            x, self._category_columns([record["category"] for record in data]),
        ))
        self.generic_heads_ = {}
        self.category_heads_ = {}
        self.training_weight_summary_ = {}
        for name, truth in (("t", 1), ("f", 0)):
            indices, outcomes, weights, totals = _weighted_outcomes(data, truth)
            self.generic_heads_[name] = self._fit_head(x[indices], outcomes, weights)
            if self.include_category and self.categories_:
                self.category_heads_[name] = self._fit_head(
                    x_category[indices], outcomes, weights,
                )
            self.training_weight_summary_[name] = {
                "object_total_weights": totals,
                "observation_count": len(set(indices.tolist())),
                "compressed_row_count": len(indices),
                "positive_weight": float(weights[outcomes == 1].sum()),
                "negative_weight": float(weights[outcomes == 0].sum()),
            }
        self.training_observation_count_ = len(data)
        return self

    def predict(self, features, category=None) -> dict[str, Any]:
        """Return scalar ``t/f`` for one row, or arrays for an N-by-6 batch."""
        if not hasattr(self, "generic_heads_"):
            raise ValueError("fit the correction model before prediction")
        if isinstance(features, Mapping):
            x, single = _features(features)[None, :], True
        else:
            array = np.asarray(features, dtype=np.float64)
            single = array.ndim == 1
            if single:
                x = _features(array)[None, :]
            elif array.ndim == 2 and array.shape[1] == len(OBSERVATION_FEATURES):
                if not np.isfinite(array).all():
                    raise ValueError("features must contain finite measured values")
                x = array
            else:
                raise ValueError("features must have shape (6,) or (N, 6)")
        if category is None or isinstance(category, str):
            categories = [_category(category)] * len(x)
        else:
            categories = [_category(value) for value in category]
            if len(categories) != len(x):
                raise ValueError("one category per observation is required")
        x = self.scaler_.transform(x)
        use_category = np.asarray([
            bool(self.category_heads_) and value in self.categories_
            for value in categories
        ], dtype=bool)
        result = {}
        for name in ("t", "f"):
            probability = self.generic_heads_[name].predict_proba(x)[:, 1]
            if use_category.any():
                augmented = np.column_stack((x, self._category_columns(categories)))
                probability[use_category] = self.category_heads_[name].predict_proba(
                    augmented[use_category],
                )[:, 1]
            result[name] = float(probability[0]) if single else probability
        result["used_category"] = bool(use_category[0]) if single else use_category
        return result

    def save(self, path: str | Path) -> None:
        import joblib

        if not hasattr(self, "generic_heads_"):
            raise ValueError("fit the correction model before saving")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str | Path) -> "ObservationCorrectionModel":
        """Load a trusted local joblib artifact."""
        import joblib

        model = joblib.load(path)
        if not isinstance(model, cls) or not hasattr(model, "generic_heads_"):
            raise ValueError("artifact is not a fitted observation correction model")
        return model


@dataclass(frozen=True)
class CorrectedFusionResult:
    members: np.ndarray
    confirmed_target: np.ndarray
    negative: np.ndarray
    unknown: np.ndarray
    score: np.ndarray
    valid_inside: np.ndarray
    valid_contribution: np.ndarray
    valid_view_count: np.ndarray
    camera_uids: tuple[str, ...]

    @property
    def abstained(self) -> np.ndarray:
        return self.unknown


def _boolean_mask(value, name: str, shape=None):
    result = np.asarray(value)
    if result.dtype != np.bool_ or result.ndim != 1 or (
        shape is not None and result.shape != shape
    ):
        raise ValueError(f"{name} must be a one-dimensional boolean mask")
    return result


def _probabilities(value, shape, name):
    array = np.asarray(value, dtype=np.float64)
    if array.ndim == 0:
        array = np.full(shape, float(array))
    if array.shape != shape or not np.isfinite(array).all() or np.any(
        (array < 0) | (array > 1)
    ):
        raise ValueError(f"{name} must be probabilities with scalar or (N,) shape")
    return np.clip(array, PROBABILITY_EPSILON, 1.0 - PROBABILITY_EPSILON)


def fuse_corrected_observations(
    observations: Iterable[Mapping[str, Any]],
    current_members: np.ndarray,
    *,
    min_inside: float = 0.5,
    conflict_mask: np.ndarray | None = None,
) -> CorrectedFusionResult:
    """Fuse fixed per-camera contributions; never turn abstention into removal.

    Each observation has camera_uid, positive_mass, negative_mass, t and f.
    Repeated camera_uid values raise ValueError, including rejected observations:
    a crop/alternative from one camera is not independent additional evidence.
    Rates may be scalars or per-Gaussian arrays. Contributions must be finite,
    nonnegative arrays in the same Gaussian order as current_members.

    t <= f abstains. Zero evidence, exactly balanced scores, insufficient positive
    support, and caller-supplied object conflicts preserve current membership.
    Opposing views otherwise combine by their log likelihoods, not a hard veto.
    """
    current = _boolean_mask(current_members, "current_members")
    if not np.isfinite(min_inside) or min_inside < 0:
        raise ValueError("min_inside must be finite and nonnegative")
    conflict = (
        np.zeros(current.shape, dtype=bool) if conflict_mask is None
        else _boolean_mask(conflict_mask, "conflict_mask", current.shape)
    )
    score = np.zeros(current.shape, dtype=np.float64)
    score_magnitude = np.zeros_like(score)
    inside = np.zeros_like(score)
    contribution = np.zeros_like(score)
    view_count = np.zeros(current.shape, dtype=np.int64)
    cameras = []
    seen = set()
    for observation in observations:
        camera_uid = observation.get("camera_uid")
        if not isinstance(camera_uid, str) or not camera_uid:
            raise ValueError("camera_uid must be a nonempty stable camera identity")
        if camera_uid in seen:
            raise ValueError(f"duplicate camera_uid: {camera_uid}")
        seen.add(camera_uid)
        cameras.append(camera_uid)
        masses = []
        for name in ("positive_mass", "negative_mass"):
            mass = np.asarray(observation[name], dtype=np.float64)
            if mass.shape != current.shape or not np.isfinite(mass).all() or np.any(mass < 0):
                raise ValueError(f"{name} must be a finite nonnegative (N,) array")
            masses.append(mass)
        positive, negative = masses
        t = _probabilities(observation["t"], current.shape, "t")
        f = _probabilities(observation["f"], current.shape, "f")
        valid = (t > f) & ((positive + negative) > 0)
        positive_score = positive[valid] * np.log(t[valid] / f[valid])
        negative_score = negative[valid] * np.log((1.0 - f[valid]) / (1.0 - t[valid]))
        score[valid] += positive_score - negative_score
        score_magnitude[valid] += positive_score + negative_score
        inside[valid] += positive[valid]
        contribution[valid] += positive[valid] + negative[valid]
        view_count[valid] += 1
    # Roundoff in complementary rates (e.g. 0.8 and 0.2) must not remove a member
    # whose positive and negative evidence exactly balance.
    tolerance = 32 * np.finfo(np.float64).eps * np.maximum(score_magnitude, 1.0)
    score[np.abs(score) <= tolerance] = 0.0
    observed = contribution > 0
    confirmed = observed & (inside >= min_inside) & (score > 0) & ~conflict
    negative = observed & (score < 0) & ~conflict
    unknown = ~(confirmed | negative)
    members = current.copy()
    members[confirmed] = True
    members[negative] = False
    return CorrectedFusionResult(
        members, confirmed, negative, unknown, score, inside, contribution,
        view_count, tuple(cameras),
    )
