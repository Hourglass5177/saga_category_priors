"""Unit tests for the class-conditional small-object branch parameters."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from class_priors_for_branch import (  # noqa: E402
    class_min_cluster_size, class_threshold, expected_gaussians,
    expected_sample_count, scene_density,
)


def test_min_cluster_size_is_monotonic_and_clamped():
    values = [class_min_cluster_size(n) for n in (0, 2, 6, 12, 40)]
    assert values == sorted(values)
    assert values[0] == 3 and values[-1] == 10
    assert all(3 <= value <= 10 for value in values)


def test_min_cluster_size_scales_with_expected_samples():
    assert class_min_cluster_size(4) == 3          # 0.5 * 4 = 2 -> floor at 3
    assert class_min_cluster_size(12) == 6         # 0.5 * 12 = 6
    assert class_min_cluster_size(100) == 10       # capped at the global value


def test_threshold_uses_quantile_and_floor():
    similarity = np.linspace(-0.2, 0.9, 1000)
    high = class_threshold(similarity, quantile=0.995)
    assert high > 0.7
    tiny = class_threshold(np.array([0.01, 0.02]), quantile=0.995)
    assert tiny == 0.3


def test_density_and_expected_gaussians_are_consistent():
    low, high = np.zeros(3), np.array([2.0, 2.0, 2.0])
    density = scene_density(8000, low, high)
    assert abs(density - 1000.0) < 1e-6
    prior = {"volume_m3": 0.008}
    assert abs(expected_gaussians(prior, density) - 8.0) < 1e-6


def test_expected_sample_count_keeps_ratio():
    # All selected points are used when the pool is smaller than the sample budget.
    assert expected_sample_count(8, 4000, 5000) == 8.0
    # A larger pool means the object contributes only its share of the sample.
    assert expected_sample_count(8, 8000, 5000) == 5.0
    assert expected_sample_count(8, 8000, 5000) < expected_sample_count(8, 4000, 5000)
    assert expected_sample_count(8, 0, 5000) == 0.0


if __name__ == "__main__":
    test_min_cluster_size_is_monotonic_and_clamped()
    test_min_cluster_size_scales_with_expected_samples()
    test_threshold_uses_quantile_and_floor()
    test_density_and_expected_gaussians_are_consistent()
    test_expected_sample_count_keeps_ratio()
    print("class_priors_for_branch: all checks passed")
