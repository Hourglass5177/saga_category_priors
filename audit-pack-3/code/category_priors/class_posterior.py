"""Class posterior from geometry, semantics and training frequency -- with truncation.

Two measurements motivate this module:

* the geometry channel (size + shape from the v2 priors) identifies a class at 40.7%
  in the pipeline's 32-class vocabulary and at 39.3% on low-support instances, while
  the semantic channel gets 43.9% overall but only 17.9% on low support;
* a calibrated log-linear fusion of the two plus a frequency term reaches 61.5%
  (60.9% under scene-grouped cross-validation).

The catch: the size priors describe *complete* objects, while a candidate carved out
of a reconstruction often covers only a fraction of one. Feeding a fragment's box to
a whole-object prior biases the answer toward small classes -- measured directly, a
cup fragment was classified as ``trash can`` and another as ``lamp``.

So the geometry term marginalises over an unknown observation fraction ``s``:

    p(obs | c) = Σ_s p_true(obs / s | c) · p(s)

with the Jacobian ``s^-3`` of the scaling. A fragment then still supports a large
class, which is exactly what the whole-object prior could not express.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CLASSES_32 = ("chair", "table", "plant", "flower", "foliage", "tv", "painting", "sofa",
              "cabinet", "bed", "wall", "floor", "ceiling", "person", "socket", "remote",
              "key", "book", "lighting", "switch", "door", "window", "lamp", "speaker",
              "computer", "fan", "refrigerator", "robot", "cup", "vase", "phone", "trash can")

ALIAS = {
    "tv": "tv", "painting": "picture", "sofa": "couch", "socket": "power outlet",
    "lighting": "lamp", "switch": "light switch", "computer": "computer tower",
    "phone": "telephone", "foliage": "plant", "flower": "plant", "plant": "plant",
    "vase": "container", "robot": "machine", "key": "decoration",
    "remote": "remote", "speaker": "speaker", "cup": "cup", "lamp": "lamp",
    "trash can": "trash can", "book": "book", "door": "door", "window": "window",
    "wall": "wall", "floor": "floor", "ceiling": "ceiling", "person": "person",
    "chair": "chair", "table": "table", "cabinet": "cabinet", "bed": "bed",
    "fan": "fan", "refrigerator": "refrigerator",
}

DEFAULT_WEIGHT = 0.75
DEFAULT_TEMPERATURE = 0.1
DEFAULT_FREQUENCY_POWER = 0.5
DEFAULT_FRACTIONS = (0.3, 0.4, 0.5, 0.6, 0.75, 0.9, 1.0)


@dataclass
class FusionPriors:
    names: list[str]
    prior_columns: list[int]
    semantic_columns: list[int]
    mean: np.ndarray
    covariance: np.ndarray
    frequency: np.ndarray
    weight: float = DEFAULT_WEIGHT
    temperature: float = DEFAULT_TEMPERATURE
    frequency_power: float = DEFAULT_FREQUENCY_POWER
    fractions: tuple[float, ...] = DEFAULT_FRACTIONS

    @property
    def candidates(self) -> list[str]:
        return [self.names[position] for position in self.prior_columns]


def gaussian_logpdf(vector: np.ndarray, mean: np.ndarray, covariance: np.ndarray) -> np.ndarray:
    difference = vector[None, :] - mean
    inverse = np.linalg.pinv(covariance)
    exponent = np.einsum("ci,cij,cj->c", difference, inverse, difference)
    sign, logdet = np.linalg.slogdet(covariance)
    logdet = np.where(sign > 0, logdet, np.inf)
    return -0.5 * (exponent + logdet + vector.size * np.log(2 * np.pi))


def load_fusion_priors(path: str | Path, *, weight: float = DEFAULT_WEIGHT,
                       temperature: float = DEFAULT_TEMPERATURE,
                       frequency_power: float = DEFAULT_FREQUENCY_POWER) -> FusionPriors:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    names = [str(name).lower() for name in payload["class_names"]]
    index = {name: position for position, name in enumerate(names)}
    pairs = []
    for position, class_name in enumerate(CLASSES_32):
        prior = index.get(ALIAS.get(class_name.lower(), class_name.lower()))
        if prior is not None:
            pairs.append((position, prior))
    prior_columns = [prior for _, prior in pairs]
    counts = np.asarray(payload.get("counts", np.ones(len(names))), dtype=np.float64)
    frequency = np.log(np.maximum(counts, 1.0) / counts.sum())[prior_columns]
    return FusionPriors(
        names=names,
        prior_columns=prior_columns,
        semantic_columns=[position for position, _ in pairs],
        mean=np.asarray(payload["log_dimensions_mean"], dtype=np.float64),
        covariance=np.asarray(payload["log_dimensions_cov"], dtype=np.float64),
        frequency=frequency,
        weight=weight,
        temperature=temperature,
        frequency_power=frequency_power,
    )


def truncation_loglik(log_dims: np.ndarray, priors: FusionPriors,
                      fractions: tuple[float, ...] | None = None) -> np.ndarray:
    """log p(observed extents | class), marginalising the observation fraction."""
    fractions = fractions or priors.fractions
    terms = []
    for fraction in fractions:
        shifted = log_dims - np.log(fraction)
        terms.append(gaussian_logpdf(shifted, priors.mean, priors.covariance)
                     - 3.0 * np.log(fraction))
    stacked = np.stack(terms, axis=0)
    top = stacked.max(axis=0)
    return top + np.log(np.exp(stacked - top).mean(axis=0))


def class_posterior(dims_m, semantic_prototype: np.ndarray, label_features: np.ndarray,
                    priors: FusionPriors, *, truncation: bool = True
                    ) -> tuple[str, np.ndarray]:
    """Return the most likely SAGA class and the full score vector over candidates."""
    extents = np.sort(np.asarray(dims_m, dtype=np.float64))[::-1]
    log_dims = np.log(np.maximum(extents, 1e-4))
    if truncation:
        geometry = truncation_loglik(log_dims, priors)[priors.prior_columns]
    else:
        geometry = gaussian_logpdf(log_dims, priors.mean, priors.covariance)[priors.prior_columns]
    table = label_features / np.maximum(np.linalg.norm(label_features, axis=1, keepdims=True), 1e-8)
    prototype = np.asarray(semantic_prototype, dtype=np.float64)
    prototype = prototype / max(np.linalg.norm(prototype), 1e-8)
    similarity = (table @ prototype)[priors.semantic_columns]
    scores = (priors.weight * geometry
              + (1.0 - priors.weight) * similarity / max(priors.temperature, 1e-6)
              + priors.frequency_power * priors.frequency)
    best = int(np.argmax(scores))
    return priors.candidates[best], scores
