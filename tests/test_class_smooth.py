"""Checks for class-conditioned structure smoothing.

The mechanism has one claim to verify: a thin rod and a flat table are told apart by the
local structure score, and that difference is what keeps a fixed neighbourhood from mixing
them. A synthetic scene supplies both (a 30 x 30 grid with a rod resting on it) plus the
prediction that names the two instances, so no PLY, GT or GPU is involved.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.class_smooth import (class_structure, local_structure, neighbours_of,  # noqa: E402
                                point_classes, smooth_features, smoothing_weights)

K = 16
ROD = 300


def plane_and_rod():
    """A flat grid, a thin rod resting on it, and the prediction that names both."""
    rng = np.random.default_rng(0)
    axis = np.arange(30) * 0.05
    grid = np.stack(np.meshgrid(axis, axis, np.zeros(1)), axis=-1).reshape(-1, 3)
    grid[:, 2] += rng.normal(0.0, 0.001, len(grid))
    length = np.linspace(0.0, 1.45, ROD)
    angle = rng.uniform(0.0, 2.0 * np.pi, len(length))
    rod = np.column_stack([length, 0.72 + 0.004 * np.cos(angle),
                           0.004 + 0.004 * np.sin(angle)])
    xyz = np.concatenate([grid, rod])
    labels = np.r_[np.zeros(len(grid), np.int64), np.ones(len(rod), np.int64)]
    return xyz, labels, {"0": {"class": "table"}, "1": {"class": "handle"}}, len(grid)


def scene_state():
    """Structure, class names and the per-Gaussian prototype of the synthetic scene."""
    xyz, labels, instances, plane_size = plane_and_rod()
    neighbours = neighbours_of(xyz, K)
    structure = local_structure(xyz, neighbours)
    codes, names = point_classes(labels, instances)
    prototypes = class_structure(structure, codes, names)
    prototype = np.where(codes >= 0, prototypes[np.maximum(codes, 0)], np.nan)
    return xyz, plane_size, neighbours, structure, names, prototype


def one_hot_features(plane_size: int, rod_size: int) -> np.ndarray:
    """The grid carries one direction, the rod another."""
    features = np.zeros((plane_size + rod_size, 4))
    features[:plane_size, 0] = 1.0
    features[plane_size:, 1] = 1.0
    return features


def test_rod_structure_differs_from_plane():
    xyz, plane_size, _, structure, names, _ = scene_state()
    plane, rod = structure[:plane_size], structure[plane_size:]
    assert np.median(plane) < 0.5
    assert np.median(rod) > 0.75
    assert np.median(rod) - np.median(plane) > 0.3
    codes, _ = point_classes(np.r_[np.zeros(plane_size, np.int64), np.ones(ROD, np.int64)],
                             {"0": {"class": "table"}, "1": {"class": "handle"}})
    prototypes = class_structure(structure, codes, names)
    assert prototypes[names.index("table")] < prototypes[names.index("handle")] - 0.3


def test_large_sigma_turns_class_smoothing_into_generic():
    xyz, plane_size, neighbours, structure, _, prototype = scene_state()
    features = one_hot_features(plane_size, len(xyz) - plane_size)
    classed = smooth_features(features, structure, neighbours, prototype, "class", 1e6)
    generic = smooth_features(features, structure, neighbours, prototype, "generic", 0.5)
    assert np.allclose(classed, generic, atol=1e-6)


def test_none_returns_the_input():
    xyz, _, neighbours, structure, _, prototype = scene_state()
    features = np.random.default_rng(1).normal(size=(len(xyz), 4))
    result = smooth_features(features, structure, neighbours, prototype, "none", 0.5)
    assert np.array_equal(result, features.astype(np.float32))


def test_weights_sum_to_one():
    structure = np.asarray([0.0, 0.5, 1.0, 1.0])
    neighbours = np.asarray([[0, 1, 2, 3], [1, 2, 3, 0]])
    prototype = np.asarray([0.0, np.nan])
    for mode in ("generic", "class"):
        weights = smoothing_weights(neighbours, structure, prototype, mode, 0.5)
        assert np.allclose(weights.sum(axis=1), 1.0)
        assert (weights >= 0).all()
    # a centre outside every predicted class keeps the class-agnostic neighbourhood
    assert np.allclose(
        smoothing_weights(neighbours, structure, prototype, "class", 0.5)[1], 0.25)


def test_weights_follow_the_class_structure():
    structure = np.asarray([0.0, 1.0])          # one flat, one thin Gaussian
    neighbours = np.asarray([[0, 1]])           # both in the same neighbourhood
    flat = smoothing_weights(neighbours, structure, np.asarray([0.0]), "class", 0.25)
    assert flat[0, 1] < 0.01 * flat[0, 0]
    thin = smoothing_weights(neighbours, structure, np.asarray([1.0]), "class", 0.25)
    assert thin[0, 0] < 0.01 * thin[0, 1]


def test_class_mode_keeps_the_rod_feature():
    xyz, plane_size, neighbours, structure, _, prototype = scene_state()
    features = one_hot_features(plane_size, len(xyz) - plane_size)
    generic = smooth_features(features, structure, neighbours, prototype, "generic", 0.1)
    classed = smooth_features(features, structure, neighbours, prototype, "class", 0.1)
    # crossing the contact would dilute the rod's own direction; the class weight resists it
    assert classed[plane_size:, 1].mean() > generic[plane_size:, 1].mean() + 0.01
    assert classed[:plane_size, 0].mean() > generic[:plane_size, 0].mean() + 0.01


def main() -> int:
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"ok {test.__name__}")
    print(f"{len(tests)} checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
