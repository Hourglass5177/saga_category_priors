"""Checks for the per-instance membership models used by the reject-option experiment."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from category_priors.membership import (  # noqa: E402
    fit_instance_models, release_mask, surface_model, STUFF_CLASSES,
)


def synthetic_scene(seed: int = 0):
    """A large flat plane that has swallowed a compact blob standing on it.

    This mirrors the measured failure: the blob has no instance of its own, it is
    part of the plane's member set, so the only way to recover it is to release it.
    """
    rng = np.random.default_rng(seed)
    plane_xy = rng.uniform(-1.0, 1.0, size=(4000, 2))
    plane = np.column_stack([plane_xy, np.zeros(len(plane_xy)) + rng.normal(0, 0.005, len(plane_xy))])
    blob_centre = np.array([0.1, 0.1, 0.0])
    blob = blob_centre + rng.normal(0, 0.05, size=(600, 3))
    blob[:, 2] = np.abs(blob[:, 2]) + 0.02
    xyz = np.vstack([plane, blob])
    labels = np.zeros(len(xyz), dtype=np.int64)          # the blob is absorbed
    features = np.vstack([
        rng.normal(0.0, 0.1, size=(len(plane), 8)),
        rng.normal(0.9, 0.1, size=(len(blob), 8)),
    ])
    return xyz, features, labels, len(plane)


def test_surface_model_recovers_plane():
    rng = np.random.default_rng(1)
    grid = rng.uniform(-1, 1, size=(2000, 2))
    plane = np.column_stack([grid, 0.3 * grid[:, 0] + 0.1])
    model = surface_model(plane, tolerance=0.02)
    assert model.inlier_ratio > 0.99, model.inlier_ratio
    assert model.distance(plane).max() < 0.02


def test_blob_is_released_from_plane():
    xyz, features, labels, plane_count = synthetic_scene()
    models = fit_instance_models(xyz, features, labels, min_members=200)
    assert set(models) == {0}
    released = release_mask(xyz, features, labels, models, mode="both", max_release_fraction=1.0)
    blob_released = released[plane_count:].mean()
    plane_released = released[:plane_count].mean()
    assert blob_released > 0.5, blob_released
    assert plane_released < 0.05, plane_released


def test_surface_only_releases_off_plane_points():
    xyz, features, labels, plane_count = synthetic_scene()
    models = fit_instance_models(xyz, features, labels, min_members=200)
    released = release_mask(xyz, features, labels, models, mode="surface", max_release_fraction=1.0)
    assert released[plane_count:].mean() > 0.5
    assert released[:plane_count].mean() < 0.05


def test_release_budget_is_respected():
    xyz, features, labels, _ = synthetic_scene()
    models = fit_instance_models(xyz, features, labels, min_members=200)
    released = release_mask(xyz, features, labels, models, mode="both", max_release_fraction=0.05)
    members = labels == 0
    assert released[members].mean() <= 0.05 + 1e-9


def test_small_instances_are_skipped():
    rng = np.random.default_rng(2)
    xyz = rng.normal(size=(300, 3))
    labels = np.concatenate([np.zeros(250, dtype=np.int64), np.ones(50, dtype=np.int64)])
    features = rng.normal(size=(300, 8))
    models = fit_instance_models(xyz, features, labels, min_members=200)
    assert 1 not in models
    released = release_mask(xyz, features, labels, models, mode="both", max_release_fraction=0.2)
    assert not released[labels == 1].any()


def test_stuff_class_list_covers_flat_surfaces():
    for name in ("floor", "wall", "ceiling"):
        assert name in STUFF_CLASSES


def main() -> int:
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"ok {test.__name__}")
    print(f"{len(tests)} checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
