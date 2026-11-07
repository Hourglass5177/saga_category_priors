"""Does clustering inside tiles actually let a small object form? (Gate 4)

The claim under test is mechanical, so it is checked on synthetic data before any scene is
processed: with the sampling ratio our reconstructions have (~1%), a 500-point blob in a
200k-point scene receives about five of the ten points HDBSCAN requires, so it can never be
a cluster; sampling inside a tile raises its local share by an order of magnitude and it
does. `merge_centers` is what keeps this from cutting large objects apart.

These tests are deliberately CPU-only and free of any pipeline dependency.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.scale_adaptive_cluster import (assign, cluster_centers,  # noqa: E402
                                          merge_centers, normalize_rows, tiled_centers,
                                          unit_cube)

MIN_SIZE = 10
RATIO = 0.5
THRESHOLD = 0.3
FEATURE_DIM = 16


def synthetic(plane_points: int = 200_000, blob_points: int = 500, seed: int = 0):
    """A thin slab plus one compact blob with its own feature direction."""
    rng = np.random.default_rng(seed)
    slab = rng.uniform(0.0, 4.0, size=(plane_points, 3)) * np.array([1.0, 1.0, 0.02])
    centre = np.array([2.0, 2.0, 0.35])
    blob = centre + rng.normal(0.0, 0.05, size=(blob_points, 3))
    xyz = np.concatenate([slab, blob])

    slab_features = np.tile(np.eye(FEATURE_DIM)[0], (plane_points, 1))
    slab_features = slab_features + rng.normal(0.0, 0.02, slab_features.shape)
    blob_features = np.tile(np.eye(FEATURE_DIM)[1], (blob_points, 1))
    blob_features = blob_features + rng.normal(0.0, 0.02, blob_features.shape)
    features = normalize_rows(np.concatenate([slab_features, blob_features]))
    labels = np.concatenate([np.zeros(plane_points, dtype=np.int64),
                             np.ones(blob_points, dtype=np.int64)])
    return xyz, features, labels


def blob_share(members: np.ndarray, labels: np.ndarray) -> float:
    """Fraction of an instance's members that belong to the blob."""
    if len(members) == 0:
        return 0.0
    return float(np.count_nonzero(labels[members] == 1) / len(members))


def run_assign(xyz, features, ids, feature_centers, xyz_centers) -> np.ndarray:
    return assign(features, xyz, feature_centers, xyz_centers, RATIO, THRESHOLD, chunk=50_000)


def best_instance_for_blob(xyz, features, labels, ids, feature_centers, xyz_centers):
    assigned = run_assign(xyz, features, ids, feature_centers, xyz_centers)
    best_purity, best_cover = 0.0, 0.0
    blob_total = int((labels == 1).sum())
    for index in range(len(feature_centers)):
        members = np.flatnonzero(assigned == index)
        if not len(members):
            continue
        purity = blob_share(members, labels)
        cover = float(np.count_nonzero(labels[members] == 1) / blob_total)
        if purity > best_purity:
            best_purity, best_cover = purity, cover
    return best_purity, best_cover


def test_global_sampling_cannot_form_the_blob():
    xyz, features, labels = synthetic()
    span = xyz.max(axis=0) - xyz.min(axis=0)
    normalized_xyz = unit_cube(xyz) * (span / max(span.max(), 1e-9))
    rng = np.random.default_rng(0)
    ids, fc, xc, _, _ = cluster_centers(features, normalized_xyz, 2000, MIN_SIZE, MIN_SIZE,
                                    RATIO, rng)
    purity, _ = best_instance_for_blob(normalized_xyz, features, labels, ids, fc, xc)
    assert purity < 0.5, f"the blob formed even with global sampling (purity {purity:.2f})"


def test_tiled_sampling_forms_the_blob():
    xyz, features, labels = synthetic()
    span = xyz.max(axis=0) - xyz.min(axis=0)
    normalized_xyz = unit_cube(xyz) * (span / max(span.max(), 1e-9))
    rng = np.random.default_rng(0)
    ids, fc, xc, support, radii = tiled_centers(
        features, normalized_xyz, span,
        {"tile_size": 1.0, "halo": 0.3, "tile_sample": 2000, "center_merge": 0.08},
        MIN_SIZE, MIN_SIZE, RATIO, rng)
    assert len(fc) > 0
    purity, coverage = best_instance_for_blob(normalized_xyz, features, labels, ids, fc, xc)
    assert purity >= 0.5 and coverage >= 0.5, (purity, coverage)


def test_merge_centers_collapses_duplicates():
    features = normalize_rows(np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]))
    xyz = np.array([[0.0, 0.0], [0.001, 0.0], [0.9, 0.9]])
    support = np.array([5, 3, 4], dtype=np.int64)
    merged_features, merged_xyz, merged_support, merged_radii = merge_centers(
        features, xyz, support, np.zeros(3), RATIO, 0.05)
    assert len(merged_features) == 2, len(merged_features)
    assert merged_support.max() == 8, merged_support     # the duplicate pair summed


def test_far_apart_centres_are_not_merged():
    features = normalize_rows(np.array([[1.0, 0.0], [0.0, 1.0]]))
    xyz = np.array([[0.0, 0.0], [0.5, 0.5]])
    support = np.array([5, 4], dtype=np.int64)
    merged_features, _, _, _ = merge_centers(features, xyz, support, np.zeros(2), RATIO, 0.05)
    assert len(merged_features) == 2


def test_a_large_object_keeps_one_instance():
    """Two large blobs spanning several tiles each must not be cut into fragments."""
    rng = np.random.default_rng(1)
    span_m = 4.0
    large = []
    for centre in (np.array([1.0, 1.0, 0.5]), np.array([3.0, 3.0, 0.5])):
        large.append(centre + rng.normal(0.0, 0.35, size=(8000, 3)))
    slab = rng.uniform(0.0, span_m, size=(120_000, 3)) * np.array([1.0, 1.0, 0.02])
    xyz = np.concatenate([slab] + large)
    features = normalize_rows(np.concatenate([
        np.tile(np.eye(FEATURE_DIM)[0], (len(slab), 1)) + rng.normal(0, 0.02, (len(slab), FEATURE_DIM)),
        np.tile(np.eye(FEATURE_DIM)[1], (8000, 1)) + rng.normal(0, 0.02, (8000, FEATURE_DIM)),
        np.tile(np.eye(FEATURE_DIM)[2], (8000, 1)) + rng.normal(0, 0.02, (8000, FEATURE_DIM)),
    ]))
    labels = np.concatenate([np.zeros(len(slab), dtype=np.int64),
                             np.ones(8000, dtype=np.int64),
                             np.full(8000, 2, dtype=np.int64)])
    span = xyz.max(axis=0) - xyz.min(axis=0)
    normalized_xyz = unit_cube(xyz) * (span / max(span.max(), 1e-9))
    rng2 = np.random.default_rng(0)
    ids, fc, xc, _, _ = tiled_centers(
        features, normalized_xyz, span,
        {"tile_size": 1.0, "halo": 0.3, "tile_sample": 2000, "center_merge": 0.08},
        MIN_SIZE, MIN_SIZE, RATIO, rng2)
    assigned = run_assign(normalized_xyz, features, ids, fc, xc)
    for value in (1, 2):
        own = np.flatnonzero(labels == value)
        inside = assigned[own][assigned[own] >= 0]
        assert len(inside) > 0, value
        counts = np.bincount(inside, minlength=len(fc))
        shares = counts / max(len(own), 1)
        assert shares.max() >= 0.7, (value, float(shares.max()))


def test_cluster_centers_is_deterministic():
    xyz, features, _ = synthetic(plane_points=20_000, blob_points=300)
    normalized = unit_cube(xyz)
    first = cluster_centers(features, normalized, 500, MIN_SIZE, MIN_SIZE, RATIO,
                            np.random.default_rng(7))
    second = cluster_centers(features, normalized, 500, MIN_SIZE, MIN_SIZE, RATIO,
                             np.random.default_rng(7))
    assert first[0] == second[0]
    np.testing.assert_allclose(first[1], second[1])


def main() -> int:
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"ok {test.__name__}")
    print(f"{len(tests)} checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
