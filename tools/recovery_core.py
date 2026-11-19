"""Reusable building blocks of the mask-seeded recovery path.

``tools/auto_tail_recovery.py`` grew four pieces that the class-qualified recovery
tool needs as well, and both tools must behave identically:

* ``components_ratio`` -- the voxel connectivity of a member set, which separates a
  compact object from the scattered surface shards a mask lift usually produces;
* ``grow`` -- breadth-first expansion over the Gaussian graph by feature
  continuity, bounded by a radius;
* ``class_radius`` -- the growth radius implied by the seed's most likely class,
  as half the typical bounding-box diagonal of that class;
* ``add_only`` / ``protected_split`` -- the two membership policies: a recovered
  instance may claim background Gaussians only by default, and may take points
  from an existing instance only when that host survives the carve intact.

Everything here is a pure function over arrays, so a test can drive it with a
synthetic point cloud and both callers share one implementation.  The extraction
is behaviour-preserving: ``auto_tail_recovery`` imports these functions instead of
defining them inline and produces byte-identical output.
"""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np


def largest_component(points: np.ndarray, members: np.ndarray,
                      voxel: float = 0.02) -> np.ndarray:
    """Members of the largest 6-connected voxel component of ``points``.

    ``components_ratio`` only says how much of a block is connected; a block drawn in
    feature space needs the connected part itself, so that an object-sized region is
    not rejected (or accepted) because of a few points somewhere else in the room.
    """
    if len(points) == 0:
        return np.asarray(members, dtype=np.int64)
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    cells = np.floor(points / voxel).astype(np.int64)
    unique, inverse = np.unique(cells, axis=0, return_inverse=True)
    inverse = np.asarray(inverse).reshape(-1)
    lut = {tuple(cell): position for position, cell in enumerate(unique)}
    rows, cols = [], []
    for position, cell in enumerate(unique):
        for axis in range(3):
            neighbour = list(cell)
            neighbour[axis] += 1
            other = lut.get(tuple(neighbour))
            if other is not None:
                rows.append(position)
                cols.append(other)
    graph = coo_matrix((np.ones(len(rows)), (rows, cols)),
                       shape=(len(unique), len(unique)))
    _, label = connected_components(graph, directed=False)
    biggest = int(np.bincount(label).argmax())
    keep = label[inverse] == biggest
    return np.asarray(members, dtype=np.int64)[keep]


def components_ratio(points: np.ndarray, voxel: float = 0.02) -> float:
    """Share of the points in the largest 6-connected voxel component.

    A lifted mask that spans several surfaces splits into disconnected voxel
    islands, while a real object is one island; 0.02 m is below the smallest
    object we care about and above the Gaussian spacing of these scenes.
    """
    if len(points) == 0:
        return 0.0
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    cells = np.floor(points / voxel).astype(np.int64)
    unique, inverse = np.unique(cells, axis=0, return_inverse=True)
    inverse = np.asarray(inverse).reshape(-1)
    lut = {tuple(cell): position for position, cell in enumerate(unique)}
    rows, cols = [], []
    for position, cell in enumerate(unique):
        for axis in range(3):
            neighbour = list(cell)
            neighbour[axis] += 1
            other = lut.get(tuple(neighbour))
            if other is not None:
                rows.append(position)
                cols.append(other)
    graph = coo_matrix((np.ones(len(rows)), (rows, cols)),
                       shape=(len(unique), len(unique)))
    _, label = connected_components(graph, directed=False)
    counts = np.bincount(label)
    return float(counts.max() / max(len(unique), 1))


def grow(xyz: np.ndarray, features: np.ndarray, seed: np.ndarray, radius: float,
         threshold: float, tree, step: float = 0.05) -> np.ndarray:
    """Breadth-first expansion by feature continuity, capped by a radius.

    The seed mask is one view's evidence.  Contrastive features are smooth enough
    to follow an object across its own surface but not smooth enough to cross into
    its host, so the expansion stops on the feature test while the radius bounds
    how far a single view may reach around the seed's centroid.
    """
    centre = xyz[seed].mean(axis=0)
    prototype = features[seed].mean(axis=0)
    prototype = prototype / max(np.linalg.norm(prototype), 1e-8)
    selected = set(int(value) for value in seed)
    frontier = list(seed)
    while frontier:
        batch = np.asarray(frontier[:1500])
        frontier = frontier[1500:]
        if not len(batch):
            break
        neighbours = tree.query_ball_point(xyz[batch], r=step)
        candidates = np.unique(np.concatenate([np.asarray(v) for v in neighbours]))
        candidates = candidates[~np.isin(candidates, list(selected))]
        if not len(candidates):
            continue
        candidates = candidates[np.linalg.norm(xyz[candidates] - centre, axis=1) <= radius]
        if not len(candidates):
            continue
        accepted = candidates[(features[candidates] @ prototype) >= threshold]
        if len(accepted):
            selected.update(int(value) for value in accepted)
            frontier.extend(accepted.tolist())
    return np.asarray(sorted(selected))


def class_radius(semantic: np.ndarray, members: np.ndarray, label_features: np.ndarray,
                 priors) -> float:
    """Half the typical diagonal of the seed's most likely class.

    A fixed growth radius is wrong in both directions: 0.2 m is far too much for a
    socket and far too little for a trash can.  Half the class diagonal keeps the
    radius inside the object the seed most likely belongs to.
    """
    if priors is None or label_features is None:
        return 0.3
    prototype = semantic[members].mean(axis=0)
    prototype = prototype / max(np.linalg.norm(prototype), 1e-8)
    candidates = priors.candidates
    index = {name: position for position, name in enumerate(candidates)}
    best, best_score = None, -np.inf
    table = label_features / np.maximum(np.linalg.norm(label_features, axis=1, keepdims=True), 1e-8)
    similarity = table @ prototype
    for position, name in enumerate(candidates):
        if name not in index:
            continue
        score = float(similarity[priors.semantic_columns[position]])
        if score > best_score:
            best, best_score = position, score
    if best is None:
        return 0.3
    diagonal = float(np.linalg.norm(np.exp(priors.mean[priors.prior_columns[best]])))
    return max(0.08, min(1.0, 0.5 * diagonal))


def add_only(members: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Keep only the members the baseline left as background.

    The baseline partition is the reference for every downstream comparison, so a
    recovered instance may occupy free Gaussians but must never move a baseline
    instance's membership.  This is the default policy; splitting is explicit.
    """
    return members[labels[members] < 0]


def protected_split(xyz: np.ndarray, labels: np.ndarray, taken: np.ndarray,
                    existing: Mapping[int, np.ndarray], *, host_factor: float = 4.0,
                    host_connectivity: float = 0.7, min_connectivity: float = 0.5,
                    min_remainder: int = 100, voxel: float = 0.02) -> np.ndarray | None:
    """Carve the part of ``taken`` that belongs to one host, if that host survives.

    Absorbed objects sit inside a much larger instance, so recovery has to be
    allowed to take points away from a host.  Three protections keep the baseline
    partition meaningful: the host must be at least ``host_factor`` times the
    carved region, it must keep that region's neighbours in one connected
    component after the carve (``host_connectivity``), and the carved region must
    itself be connected (``min_connectivity``).  Hosts are tried in descending
    overlap with the grown set, so the instance that actually swallowed the seed
    is the one that pays.  Returns the region to remove, or ``None``.
    """
    if not len(taken):
        return None
    host_ids, host_counts = np.unique(labels[taken], return_counts=True)
    for position in np.argsort(-host_counts):
        host_id = int(host_ids[position])
        if host_id < 0:
            continue
        region = taken[labels[taken] == host_id]
        host_members = existing.get(host_id)
        if host_members is None or len(host_members) < host_factor * max(len(region), 1):
            continue
        remainder = np.setdiff1d(host_members, region)
        if len(remainder) < min_remainder:
            continue
        if components_ratio(xyz[remainder], voxel) < host_connectivity:
            continue
        if components_ratio(xyz[region], voxel) < min_connectivity:
            continue
        return region
    return None
