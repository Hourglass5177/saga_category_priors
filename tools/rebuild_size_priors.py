"""Rebuild the metric size priors with joint shape statistics and reliability.

The first prior file stored only ``log_dimensions_mean`` and ``log_dimensions_std``
per class, i.e. three marginal distributions. That cannot express shape: a book
is flat, a rail is thin, and neither fact survives when the three axes are treated
independently. Measured on the 48 development scenes, a size-only classifier
reaches top-1 = 4.7% over 197 classes, and the 5-95% interval of a cup spans 5x.

The file already carries the 11,829 per-instance measurements the marginals were
built from, so the joint statistics can be recovered without rescanning anything.
This tool writes a *v2* file that keeps every v1 field untouched (consumers read
``log_dimensions_mean``/``std``/``valid``/``counts``) and adds:

* ``log_dimensions_cov``  -- shrunk 3x3 covariance, so shape is representable;
* ``log_ratios_mean/std/cov`` -- scale-free shape descriptors (d2/d1, d3/d1);
* ``quantiles``           -- empirical 5/50/95 per axis;
* ``reliability``         -- n/(n+k), for shrinking thin classes to the pooled prior;
* ``observation_strata``  -- per-class means inside vertex-count strata, so the
  effect of incomplete observation can be tested instead of assumed.

    python tools/rebuild_size_priors.py --input configs/baseline/metric-priors-train.json \
        --output configs/baseline/metric-priors-train-v2.json
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

DIMENSION_FLOOR_M = 1e-4


def _log_dimensions(dimensions: np.ndarray) -> np.ndarray:
    return np.log(np.maximum(np.asarray(dimensions, dtype=np.float64), DIMENSION_FLOOR_M))


def _shrunk_covariance(samples: np.ndarray, shrinkage: float) -> np.ndarray:
    if len(samples) < 2:
        return np.eye(samples.shape[1])
    covariance = np.cov(samples.T, bias=False)
    covariance = np.atleast_2d(covariance)
    diagonal = np.diag(np.diag(covariance))
    shrunk = (1.0 - shrinkage) * covariance + shrinkage * diagonal
    return shrunk + np.eye(shrunk.shape[0]) * 1e-8


def build_priors(payload: dict, *, shrinkage: float = 0.1, reliability_k: float = 20.0,
                 min_samples: int = 3, strata_count: int = 3) -> dict:
    """Return a v2 payload derived from a v1 payload that still has ``samples``."""
    samples = payload.get("samples")
    if not samples:
        raise ValueError("input priors carry no per-instance samples")
    names = [str(name).lower() for name in payload["class_names"]]
    index = {name: position for position, name in enumerate(names)}
    class_count = len(names)

    buckets: list[list[np.ndarray]] = [[] for _ in range(class_count)]
    vertices: list[float] = []
    for record in samples:
        position = index.get(str(record["class_name"]).lower())
        if position is None:
            continue
        buckets[position].append(_log_dimensions(record["dimensions_m"]))
        vertices.append(float(record.get("mesh_vertices", 0)))
    vertices_array = np.asarray(vertices, dtype=np.float64)
    cuts = [float(np.quantile(vertices_array, q)) for q in
            np.linspace(0, 1, strata_count + 1)[1:-1]] if len(vertices_array) else []

    log_covariance = np.tile(np.eye(3), (class_count, 1, 1)).astype(np.float64)
    ratios_mean = np.zeros((class_count, 2), dtype=np.float64)
    ratios_std = np.ones((class_count, 2), dtype=np.float64)
    ratios_cov = np.tile(np.eye(2), (class_count, 1, 1)).astype(np.float64)
    quantiles = np.zeros((class_count, 3, 3), dtype=np.float64)
    reliability = np.zeros(class_count, dtype=np.float64)
    strata = np.full((class_count, strata_count, 3), np.nan, dtype=np.float64)
    counts = np.zeros(class_count, dtype=np.int64)
    valid = np.asarray(payload.get("valid", np.ones(class_count, dtype=bool)), dtype=bool).copy()
    condition_numbers = np.zeros(class_count, dtype=np.float64)

    strata_records: list[list[list[np.ndarray]]] = [[[] for _ in range(strata_count)]
                                                    for _ in range(class_count)]
    for record in samples:
        position = index.get(str(record["class_name"]).lower())
        if position is None:
            continue
        vertex_count = float(record.get("mesh_vertices", 0))
        stratum = int(np.searchsorted(cuts, vertex_count, side="right")) if cuts else 0
        stratum = min(stratum, strata_count - 1)
        strata_records[position][stratum].append(_log_dimensions(record["dimensions_m"]))

    for position in range(class_count):
        block = buckets[position]
        counts[position] = len(block)
        if len(block) < min_samples:
            valid[position] = False
            reliability[position] = float(len(block)) / (len(block) + reliability_k) if block else 0.0
            continue
        matrix = np.stack(block)
        covariance = _shrunk_covariance(matrix, shrinkage)
        log_covariance[position] = covariance
        condition_numbers[position] = float(np.linalg.cond(covariance))
        quantiles[position] = np.quantile(matrix, [0.05, 0.5, 0.95], axis=0).T
        ratio = np.stack([matrix[:, 1] - matrix[:, 0], matrix[:, 2] - matrix[:, 0]], axis=1)
        ratios_mean[position] = ratio.mean(axis=0)
        ratios_std[position] = np.maximum(ratio.std(axis=0, ddof=1) if len(ratio) > 1 else 1.0, 1e-3)
        ratios_cov[position] = _shrunk_covariance(ratio, shrinkage)
        reliability[position] = float(len(block)) / (len(block) + reliability_k)
        for stratum in range(strata_count):
            entries = strata_records[position][stratum]
            if len(entries) >= 5:
                strata[position, stratum] = np.stack(entries).mean(axis=0)

    result = dict(payload)
    result["schema"] = f"{payload.get('schema', 'saga-metric-priors')}-v2"
    result["log_dimensions_cov"] = log_covariance.tolist()
    result["log_ratios_mean"] = ratios_mean.tolist()
    result["log_ratios_std"] = ratios_std.tolist()
    result["log_ratios_cov"] = ratios_cov.tolist()
    result["quantiles_log_dimensions"] = quantiles.tolist()
    result["reliability"] = reliability.tolist()
    result["valid"] = valid.tolist()
    result["counts"] = counts.tolist()
    result["observation_strata"] = {"vertex_cuts": cuts, "log_dimensions_mean": strata.tolist()}
    result["v2_diagnostics"] = {
        "instances_used": int(counts.sum()),
        "classes_below_min_samples": int((counts < min_samples).sum()),
        "max_condition_number": float(condition_numbers.max()) if condition_numbers.any() else 0.0,
        "median_condition_number": float(np.median(condition_numbers[condition_numbers > 0]))
        if (condition_numbers > 0).any() else 0.0,
        "shrinkage": shrinkage,
        "reliability_k": reliability_k,
        "dimension_floor_m": DIMENSION_FLOOR_M,
    }
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shrinkage", type=float, default=0.1)
    parser.add_argument("--reliability-k", type=float, default=20.0)
    parser.add_argument("--min-samples", type=int, default=3)
    args = parser.parse_args()

    payload = json.loads(args.input.read_text(encoding="utf-8"))
    rebuilt = build_priors(payload, shrinkage=args.shrinkage,
                           reliability_k=args.reliability_k,
                           min_samples=args.min_samples)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rebuilt, ensure_ascii=False), encoding="utf-8")
    diagnostics = rebuilt["v2_diagnostics"]
    print(json.dumps({"output": str(args.output), **diagnostics}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
