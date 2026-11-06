"""Behaviour checks for the shared recovery primitives, on synthetic point clouds.

Everything here is driven through ``tools.recovery_core``, which is where
``auto_tail_recovery`` now gets its connectivity, growth and merge policies from:
a synthetic cloud makes each rule observable instead of inferred from a scene.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.recovery_core import (add_only, class_radius, components_ratio, grow,  # noqa: E402
                                 protected_split)


def identity_features(count: int, dims: int = 2) -> np.ndarray:
    """All Gaussians share one normalized feature, so growth is purely geometric."""
    features = np.zeros((count, dims), dtype=np.float64)
    features[:, 0] = 1.0
    return features


def dense_block(rng: np.random.Generator, centre, edge: float = 0.1,
                count: int = 2000) -> np.ndarray:
    """A cloud dense enough that every 2 cm voxel of its extent is occupied."""
    return np.asarray(centre, dtype=np.float64) + rng.uniform(-edge / 2, edge / 2, (count, 3))


def grid_box(size, spacing: float, origin=(0.0, 0.0, 0.0)) -> np.ndarray:
    """A filled rectangular grid; dense enough for exact voxel connectivity.

    The spacing has to stay well below the 2 cm voxel, otherwise two neighbouring
    points can fall two voxels apart and a perfectly filled box looks shattered.
    """
    axes = [np.arange(0.0, length + spacing / 2, spacing) for length in size]
    mesh = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    return mesh + np.asarray(origin, dtype=np.float64)


def test_grow_follows_feature_similarity_inside_the_radius():
    """The seed expands over feature-alike neighbours inside the radius only."""
    from scipy.spatial import cKDTree

    xs = np.arange(21) * 0.05
    axis = np.column_stack([xs, np.zeros_like(xs), np.zeros_like(xs)])
    # one neighbour 2 cm off the axis with an orthogonal feature: spatially inside
    # the radius, so only the feature test can reject it
    distractor = np.asarray([[0.10, 0.02, 0.0], [0.15, -0.02, 0.0]])
    xyz = np.vstack([axis, distractor])
    features = np.vstack([np.tile([1.0, 0.0], (len(axis), 1)), np.tile([0.0, 1.0], (2, 1))])
    tree = cKDTree(xyz)

    grown = grow(xyz, features, np.asarray([0]), radius=0.31, threshold=0.85, tree=tree,
                 step=0.06)

    # x = 0.00 ... 0.30 are within 0.31 m of the seed; 0.35 and beyond are not, and
    # the two off-axis points are rejected by the feature test
    assert grown.tolist() == list(range(7)), grown
    assert 20 not in grown.tolist()


def test_components_ratio_separates_two_blocks():
    """Two disconnected blobs score ~0.5, one blob 1.0, a shattered cloud ~0."""
    rng = np.random.default_rng(11)
    left = dense_block(rng, (0.0, 0.0, 0.0))
    right = dense_block(rng, (0.6, 0.0, 0.0))

    assert abs(components_ratio(left) - 1.0) < 1e-9
    combined = components_ratio(np.vstack([left, right]))
    assert abs(combined - 0.5) < 0.02, combined

    lattice = np.stack(np.meshgrid(*([np.arange(4) * 0.1] * 3), indexing="ij"), -1).reshape(-1, 3)
    assert components_ratio(lattice) < 0.05, components_ratio(lattice)


def fake_priors(means: dict[str, np.ndarray], semantic_columns=(28, 30)) -> SimpleNamespace:
    """The subset of ``FusionPriors`` that ``class_radius`` reads."""
    names = list(means)
    return SimpleNamespace(
        candidates=names,
        prior_columns=list(range(len(names))),
        semantic_columns=list(semantic_columns)[: len(names)],
        mean=np.asarray([means[name] for name in names], dtype=np.float64),
    )


def semantic_table(class_position: int = 28) -> tuple[np.ndarray, np.ndarray]:
    """A semantic prototype and a label table that only pick ``class_position``."""
    semantic = np.zeros((6, 32), dtype=np.float64)
    semantic[:, class_position] = 1.0
    label_features = np.zeros((32, 32), dtype=np.float64)
    label_features[class_position, 0] = 1.0
    return semantic, label_features


def test_class_radius_is_half_the_matched_class_diagonal():
    semantic, label_features = semantic_table(28)
    means = {"cup": np.log([0.17, 0.13, 0.10]), "trash can": np.log([0.56, 0.42, 0.31])}
    priors = fake_priors(means)

    radius = class_radius(semantic, np.arange(len(semantic)), label_features, priors)

    expected = 0.5 * float(np.linalg.norm([0.17, 0.13, 0.10]))
    assert np.isclose(radius, expected), (radius, expected)
    assert 0.08 <= radius <= 1.0


def test_class_radius_is_clipped_and_has_a_fallback():
    semantic, label_features = semantic_table(28)
    members = np.arange(len(semantic))
    huge = fake_priors({"huge thing": np.log([5.0, 4.0, 3.0])})
    tiny = fake_priors({"tiny thing": np.log([0.02, 0.02, 0.02])})

    assert class_radius(semantic, members, label_features, huge) == 1.0
    assert class_radius(semantic, members, label_features, tiny) == 0.08
    assert class_radius(semantic, members, label_features, None) == 0.3


def test_add_only_keeps_background_members():
    labels = np.asarray([-1, 0, 0, 1, -1, -1], dtype=np.int64)
    members = np.asarray([0, 1, 2, 3, 4, 5], dtype=np.int64)
    assert add_only(members, labels).tolist() == [0, 4, 5]


def neck_host(rng: np.random.Generator):
    """A host that is two blocks joined only by a thin neck.

    Removing the neck leaves two half-sized components, which is exactly the
    situation the protected split has to refuse.
    """
    left = dense_block(rng, (0.2, 0.1, 0.1), edge=0.2, count=4000)
    right = dense_block(rng, (0.8, 0.1, 0.1), edge=0.2, count=4000)
    neck = dense_block(rng, (0.5, 0.1, 0.1), edge=0.02, count=600)
    neck[:, 0] = rng.uniform(0.31, 0.69, len(neck))
    host = np.vstack([left, right, neck])
    labels = np.zeros(len(host), dtype=np.int64)
    existing = {0: np.arange(len(host))}
    taken = np.flatnonzero(host[:, 0] > 0.30)  # the neck only
    return host, labels, existing, taken


def test_protected_split_refuses_to_disconnect_a_host():
    rng = np.random.default_rng(5)
    xyz, labels, existing, taken = neck_host(rng)

    region = protected_split(xyz, labels, taken, existing, host_factor=4.0,
                             host_connectivity=0.7, min_connectivity=0.5)

    assert region is None, len(region)


def test_protected_split_returns_the_region_when_the_host_survives():
    rng = np.random.default_rng(7)
    host = dense_block(rng, (0.2, 0.2, 0.2), edge=0.4, count=40000)
    labels = np.zeros(len(host), dtype=np.int64)
    existing = {0: np.arange(len(host))}
    centre = np.asarray([0.05, 0.05, 0.05])
    taken = np.flatnonzero(np.linalg.norm(host - centre, axis=1) < 0.06)

    region = protected_split(host, labels, taken, existing, host_factor=4.0,
                             host_connectivity=0.7, min_connectivity=0.5)

    assert region is not None
    assert np.array_equal(region, taken)


def test_protected_split_keeps_the_host_factor():
    """A host that is not much larger than the region must not be carved.

    Both the region and the remainder are compact and connected here, so the only
    rule that can reject the carve is the size ratio between host and region.
    """
    rng = np.random.default_rng(9)
    left = dense_block(rng, (0.1, 0.1, 0.1), edge=0.2, count=2000)
    right = dense_block(rng, (0.5, 0.1, 0.1), edge=0.2, count=2000)
    host = np.vstack([left, right])
    labels = np.zeros(len(host), dtype=np.int64)
    existing = {0: np.arange(len(host))}
    taken = np.arange(len(left))          # one dense, connected half of the host

    assert protected_split(host, labels, taken, existing, host_factor=4.0) is None


def main() -> int:
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"ok {test.__name__}")
    print(f"{len(tests)} checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
