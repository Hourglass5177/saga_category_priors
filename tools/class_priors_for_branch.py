"""Per-class numbers that drive the size-conditioned small-object branch.

The teacher's branch used one global similarity threshold (0.7) and one global
minimum cluster size (5) for eight hand-picked classes. Two things are wrong with
that once the branch is meant to carry the long tail:

* the semantic head is scaled very differently per class -- measured cosines put
  the 99.5th percentile at 0.98 for ``book`` but 0.41 for ``speaker``, so 0.7
  selects almost nothing for some classes and everything for others;
* how many Gaussians an object *should* have is a physical quantity. With the
  scene's Gaussian density and the class's metric size from 1,086 training scans
  we can predict how many sampled points it will contribute, and turn that into a
  per-class ``min_cluster_size`` instead of a constant.

Everything here is pure numpy/torch-free arithmetic so it can be unit tested.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np


def load_class_priors(path: Path, taxonomy_path: Path) -> dict[str, dict]:
    """Metric size of every canonical class, keyed by canonical lowercase name."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    taxonomy = json.loads(Path(taxonomy_path).read_text(encoding="utf-8"))
    inverse = {canonical.lower(): raw for raw, canonical in
               taxonomy["dataset_mappings"]["scannet200"].items()}
    names = [name.lower() for name in payload["class_names"]]
    index = {name: position for position, name in enumerate(names)}
    table: dict[str, dict] = {}
    for canonical, raw in inverse.items():
        position = index.get(raw)
        if position is None or not payload["valid"][position]:
            continue
        mean = np.asarray(payload["log_dimensions_mean"][position], dtype=float)
        std = np.asarray(payload["log_dimensions_std"][position], dtype=float)
        dimensions = np.exp(mean)
        table[canonical] = {
            "mean": mean,
            "std": std,
            "volume_m3": float(np.prod(dimensions)),
            "diagonal_m": float(np.linalg.norm(dimensions)),
        }
    return table


def scene_density(count: int, low: np.ndarray, high: np.ndarray) -> float:
    """Gaussians per cubic metre, the bridge from metric size to sample count."""
    extent = np.maximum(np.asarray(high, dtype=float) - np.asarray(low, dtype=float), 1e-3)
    volume = float(np.prod(extent))
    return float(count) / max(volume, 1e-6)


def class_threshold(similarity: np.ndarray, quantile: float = 0.995, floor: float = 0.3) -> float:
    """Similarity cut for one class inside one scene, never below ``floor``."""
    if len(similarity) == 0:
        return float(floor)
    return float(max(floor, np.quantile(similarity, quantile)))


def expected_gaussians(prior: dict, density: float) -> float:
    return float(prior["volume_m3"]) * float(density)


def class_min_cluster_size(expected_sample_count: float, low: int = 3, high: int = 10,
                           scale: float = 0.5) -> int:
    """Per-class minimum cluster size, clamped so no class is stricter than global.

    ``high`` equals the global ``--min_cluster_size`` on purpose: a large class may
    never become *harder* to form than it is today, which is what protects the
    objects the baseline already gets right.
    """
    value = float(scale) * max(float(expected_sample_count), 0.0)
    rounded = int(math.floor(value + 0.5))
    return int(min(max(rounded, int(low)), int(high)))


def expected_sample_count(object_gaussians: float, selected: int, sample_count: int) -> float:
    """How many of the branch's sampled points an object of this class should give."""
    if selected <= 0:
        return 0.0
    return float(object_gaussians) * float(min(selected, sample_count)) / float(selected)
