"""Scale-normalized descriptors and candidate selection on frozen scene rows."""
from __future__ import annotations

import numpy as np

from .types import GEOMETRY_DIM, ids


def _xyz(values):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 3 or not np.isfinite(values).all():
        raise ValueError("xyz must be a finite N by 3 array")
    return values


def normalization_parameters(xyz):
    """A sidecar transform only; original scene coordinates are never changed."""
    xyz = _xyz(xyz)
    if not len(xyz):
        return {"center": [0., 0., 0.], "scale": 1., "method": "bbox_max_extent"}
    low, high = xyz.min(axis=0), xyz.max(axis=0)
    extent = float(np.max(high - low))
    return {"center": ((low + high) / 2).tolist(), "scale": extent if extent > 0 else 1.,
            "method": "bbox_max_extent"}


def normalize_xyz(xyz, normalization=None):
    xyz = _xyz(xyz)
    normalization = normalization_parameters(xyz) if normalization is None else normalization
    center = np.asarray(normalization["center"], dtype=np.float64)
    scale = float(normalization["scale"])
    if center.shape != (3,) or not np.isfinite(center).all() or not np.isfinite(scale) or scale <= 0:
        raise ValueError("normalization requires a finite center and positive scale")
    return (xyz - center) / scale


def geometry_descriptors(xyz, point_regions, *, normalization=None, point_weights=None):
    """Return R by 12 descriptors for contiguous, nonempty leaf regions.

    Axes are PCA extents sorted by length. Eigenvalue ratios and planarity are
    dimensionless. A singleton has zero shape terms, rather than fabricated
    extent. Pose-dependent centroid columns are masked by the matching model.
    """
    xyz = normalize_xyz(xyz, normalization)
    labels = np.asarray(point_regions)
    if labels.shape != (len(xyz),) or labels.dtype.kind not in "iu" or np.any(labels < 0):
        raise ValueError("point_regions must contain aligned nonnegative integers")
    r = int(labels.max()) + 1 if len(labels) else 0
    if not np.array_equal(np.unique(labels), np.arange(r)):
        raise ValueError("region labels must be contiguous and nonempty")
    weights = np.ones(len(xyz), np.float64) if point_weights is None else np.asarray(point_weights, np.float64)
    if weights.shape != (len(xyz),) or not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("point_weights must be aligned finite positive sampling weights")
    result = np.zeros((r, GEOMETRY_DIM), dtype=np.float32)
    for region in range(r):
        selected = labels == region
        points, mass = xyz[selected], weights[selected]
        centroid = np.average(points, axis=0, weights=mass)
        centered = points - centroid
        covariance = (centered * mass[:, None]).T @ centered / mass.sum()
        eigenvalues, axes = np.linalg.eigh(covariance)
        eigenvalues = np.maximum(eigenvalues, 0.)
        extent = np.sort(np.ptp(centered @ axes, axis=0))
        total = float(eigenvalues.sum())
        ratios = eigenvalues / total if total > 0 else np.zeros(3)
        planarity = ((eigenvalues[1] - eigenvalues[0]) / eigenvalues[2]
                     if eigenvalues[2] > 0 else 0.)
        result[region] = np.r_[centroid, extent, ratios, mass.sum() / weights.sum(),
                               np.sqrt(total), planarity]
    return result


def select_candidate_ids(scene_xyz, initial_g2_ids, source_ids=(), lifted_ids=(), *,
                         neighborhood_radius=None, k_neighbors=16):
    """Union G2, source and lifted candidates plus nearby original scene rows.

    Ownership is deliberately absent: a part currently owned by another
    instance remains available to matching. Radius expansion or nearest-neighbor
    expansion is one hop from the seed union, never an iterative scene flood.
    """
    xyz = _xyz(scene_xyz)
    seeds = np.unique(np.concatenate([ids(v) for v in (initial_g2_ids, source_ids, lifted_ids)]))
    if len(seeds) and seeds[-1] >= len(xyz):
        raise ValueError("candidate seed outside the frozen Gaussian domain")
    if not isinstance(k_neighbors, (int, np.integer)) or k_neighbors < 0:
        raise ValueError("k_neighbors must be a nonnegative integer")
    if neighborhood_radius is not None and (not np.isfinite(neighborhood_radius) or neighborhood_radius < 0):
        raise ValueError("neighborhood radius must be finite and nonnegative")
    if not len(seeds) or (neighborhood_radius is None and not k_neighbors):
        return seeds
    from scipy.spatial import cKDTree
    tree = cKDTree(xyz)
    if neighborhood_radius is not None:
        nearby = tree.query_ball_point(xyz[seeds], float(neighborhood_radius))
        neighbors = np.concatenate([np.asarray(v, dtype=np.int64) for v in nearby])
    else:
        _, neighbors = tree.query(xyz[seeds], k=min(len(xyz), k_neighbors + 1))
        neighbors = np.asarray(neighbors, dtype=np.int64).reshape(-1)
    return np.union1d(seeds, neighbors)


__all__ = ["normalization_parameters", "normalize_xyz", "geometry_descriptors", "select_candidate_ids"]
