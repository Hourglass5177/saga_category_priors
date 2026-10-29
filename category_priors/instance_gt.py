"""Turning mesh-vertex instance labels into a Gaussian-level ground truth.

The mesh carries official per-vertex instance ids; the Gaussians do not. The
mapping used everywhere in this project is "each Gaussian takes the instance of
its nearest vertex within 5 cm", which is fine for compact objects but smears a
thin or large instance across whatever surface happens to lie nearby. Review of
the long-tail sheets showed two failure modes worth handling separately:

* the mapped set falls apart into many 3-D pieces -- the object is fine, the
  assignment leaked onto surrounding surfaces;
* the object is genuinely thin (a picture frame, a door), so its *visible pixels*
  are strips and a strict IoU punishes any segmenter.

``largest_component`` fixes the first; ``dilate_like`` provides the tolerance the
second needs.
"""
from __future__ import annotations

import numpy as np


def gaussian_instances(xyz: np.ndarray, coords: np.ndarray, instance: np.ndarray,
                       radius: float = 0.05) -> np.ndarray:
    """Per-Gaussian instance id; 0 where no vertex lies within ``radius``."""
    from scipy.spatial import cKDTree

    distance, nearest = cKDTree(coords).query(xyz, k=1, distance_upper_bound=radius, workers=-1)
    mapped = np.isfinite(distance)
    result = np.zeros(len(xyz), dtype=np.int64)
    result[mapped] = instance[nearest[mapped]]
    return result


def component_of(points: np.ndarray, voxel: float = 0.03) -> np.ndarray:
    """Connected-component label per point, linking voxels that share a face."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    if len(points) == 0:
        return np.zeros(0, dtype=np.int64)
    cells = np.floor(points / max(voxel, 1e-3)).astype(np.int64)
    unique, inverse = np.unique(cells, axis=0, return_inverse=True)
    inverse = np.asarray(inverse).reshape(-1)  # numpy 2.x returns (N, 1) here
    lookup = {tuple(cell): position for position, cell in enumerate(unique)}
    rows, cols = [], []
    for position, cell in enumerate(unique):
        for offset in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
            other = (cell[0] + offset[0], cell[1] + offset[1], cell[2] + offset[2])
            neighbour = lookup.get(other)
            if neighbour is not None:
                rows.extend((position, neighbour))
                cols.extend((neighbour, position))
    graph = coo_matrix((np.ones(len(rows)), (rows, cols)),
                       shape=(len(unique), len(unique)))
    _, labels = connected_components(graph, directed=False)
    return labels[inverse]


def largest_component(points: np.ndarray, voxel: float = 0.03) -> np.ndarray:
    """Indices of the biggest 3-D component, i.e. the object without the leakage."""
    labels = component_of(points, voxel)
    if len(labels) == 0:
        return np.zeros(0, dtype=np.int64)
    counts = np.bincount(labels)
    return np.flatnonzero(labels == int(np.argmax(counts)))


def dilate_like(mask: np.ndarray, pixels: int = 2) -> np.ndarray:
    """Grow a boolean mask by ``pixels`` so thin objects are not punished."""
    if pixels <= 0:
        return np.asarray(mask, dtype=bool)
    from scipy.ndimage import binary_dilation

    structure = np.ones((2 * pixels + 1, 2 * pixels + 1), dtype=bool)
    return binary_dilation(np.asarray(mask, dtype=bool), structure=structure)
