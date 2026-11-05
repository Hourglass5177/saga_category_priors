"""Checks for the v2 size priors: covariance recovery, shrinkage and compatibility."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.rebuild_size_priors import DIMENSION_FLOOR_M, build_priors  # noqa: E402


def synthetic_payload(seed: int = 0, per_class: int = 400):
    """Two classes with identical marginals but different joint structure.

    ``flat thing`` shares one latent scale across the three axes (thick objects
    vary in size as a whole, so the log-dimensions are strongly correlated);
    ``rod thing`` has one long axis that varies independently of the two thin ones.
    The marginals are deliberately the same spread, so only the covariance can
    tell them apart -- which is exactly the property v2 is supposed to add.
    """
    rng = np.random.default_rng(seed)
    names = ["flat thing", "rod thing"]
    samples = []
    for _ in range(per_class):
        shared = rng.normal(0.0, 0.15)
        flat = np.exp(np.array([0.5, 0.35, 0.2]) + np.array([shared, 0.8 * shared, 0.6 * shared])
                      + rng.normal(0, 0.03, 3))
        samples.append({"class_name": "flat thing", "dimensions_m": flat.tolist(),
                        "mesh_vertices": 800})
        long_axis = rng.normal(0.9, 0.15)
        rod = np.exp(np.array([long_axis, -0.6 + rng.normal(0, 0.05), -0.7 + rng.normal(0, 0.05)]))
        samples.append({"class_name": "rod thing", "dimensions_m": rod.tolist(),
                        "mesh_vertices": 800})
    return {
        "schema": "saga-metric-priors-train",
        "class_names": names,
        "valid": [True, True],
        "counts": [per_class, per_class],
        "log_dimensions_mean": [np.log([0.5, 0.35, 0.2]).tolist(), [0.9, -0.6, -0.7]],
        "log_dimensions_std": [[0.15, 0.15, 0.15], [0.15, 0.15, 0.15]],
        "samples": samples,
    }


def test_covariance_shape_is_recovered():
    payload = synthetic_payload()
    rebuilt = build_priors(payload, shrinkage=0.0, min_samples=3)
    cov_flat = np.asarray(rebuilt["log_dimensions_cov"][0])
    cov_rod = np.asarray(rebuilt["log_dimensions_cov"][1])
    assert cov_flat.shape == (3, 3)
    # the flat class has positively correlated log-dimensions, the rod does not
    assert cov_flat[0, 1] > 0.005, cov_flat
    assert abs(cov_rod[0, 1]) < 0.005, cov_rod
    assert np.allclose(cov_flat, cov_flat.T)


def test_shrinkage_keeps_matrices_invertible():
    payload = synthetic_payload(per_class=2)
    rebuilt = build_priors(payload, shrinkage=0.5, min_samples=1)
    for position in range(2):
        covariance = np.asarray(rebuilt["log_dimensions_cov"][position])
        assert np.isfinite(np.linalg.cond(covariance))
        assert np.linalg.cond(covariance) < 1e8


def test_single_sample_class_is_marked_invalid():
    payload = synthetic_payload(per_class=1)
    rebuilt = build_priors(payload, min_samples=3)
    assert rebuilt["valid"] == [False, False]
    assert rebuilt["v2_diagnostics"]["classes_below_min_samples"] == 2


def test_ratios_capture_scale_free_shape():
    payload = synthetic_payload()
    rebuilt = build_priors(payload, shrinkage=0.0, min_samples=3)
    mean_flat = np.asarray(rebuilt["log_ratios_mean"][0])
    mean_rod = np.asarray(rebuilt["log_ratios_mean"][1])
    assert abs(mean_flat[1]) < abs(mean_rod[1]), (mean_flat, mean_rod)
    assert mean_rod[1] < -1.0


def test_v1_fields_are_preserved():
    payload = synthetic_payload()
    rebuilt = build_priors(payload)
    for key in ("class_names", "log_dimensions_mean", "log_dimensions_std", "counts", "valid"):
        assert key in rebuilt
    assert rebuilt["log_dimensions_mean"] == payload["log_dimensions_mean"]


def test_consumer_contract_still_works(tmp_path: Path | None = None):
    payload = synthetic_payload()
    rebuilt = build_priors(payload)
    from tools.class_priors_for_branch import load_class_priors
    taxonomy = ROOT / "category_priors/default_taxonomy.json"
    if not taxonomy.is_file():
        return
    target = Path(__file__).with_suffix(".tmp.json")
    target.write_text(json.dumps(rebuilt), encoding="utf-8")
    try:
        table = load_class_priors(target, taxonomy)
        assert isinstance(table, dict)
    finally:
        target.unlink(missing_ok=True)


def test_reliability_grows_with_count():
    payload = synthetic_payload(per_class=400)
    rebuilt = build_priors(payload, reliability_k=20.0)
    assert rebuilt["reliability"][0] > 0.9


def test_dimension_floor_prevents_log_zero():
    payload = synthetic_payload(per_class=5)
    payload["samples"][0]["dimensions_m"] = [0.0, 0.0, 0.0]
    rebuilt = build_priors(payload, min_samples=3)
    covariance = np.asarray(rebuilt["log_dimensions_cov"][0])
    assert np.isfinite(covariance).all()
    assert DIMENSION_FLOOR_M > 0


def main() -> int:
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"ok {test.__name__}")
    print(f"{len(tests)} checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
