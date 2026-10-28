"""Build connected leaf regions without changing the original Gaussian domain."""
from __future__ import annotations

from collections.abc import Mapping
import numpy as np

from .geometry import geometry_descriptors, normalization_parameters
from .types import PART_DIM, OBSERVATION_DIM, RegionGraph, RelationEdge, ids, matrix


def _spatial_pairs(xyz, k_neighbors, max_connection_distance):
    from scipy.spatial import cKDTree
    n = len(xyz)
    if n < 2:
        return np.empty((0, 2), np.int64), 0.
    tree = cKDTree(xyz)
    distances, neighbors = tree.query(xyz, k=min(n, k_neighbors + 1))
    if max_connection_distance is None:
        # Local sampling gaps, not feature similarity, determine connectivity.
        nearest = np.where(distances[:, 1:] > 0, distances[:, 1:], np.inf).min(axis=1)
        finite = nearest[np.isfinite(nearest)]
        radius = 3. * float(np.median(finite)) if len(finite) else 0.
    else:
        radius = float(max_connection_distance)
        if not np.isfinite(radius) or radius < 0:
            raise ValueError("max_connection_distance must be finite and nonnegative")
    left = np.repeat(np.arange(n), neighbors.shape[1] - 1)
    right = neighbors[:, 1:].reshape(-1)
    valid = (left != right) & (distances[:, 1:].reshape(-1) <= radius)
    pairs = np.sort(np.column_stack((left[valid], right[valid])), axis=1)
    return np.unique(pairs, axis=0), radius


def _leaf_labels(xyz, features, boundary_labels, n_clusters, random_state,
                 k_neighbors, max_connection_distance):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    n = len(xyz)
    if not n:
        return np.empty(0, np.int64), np.empty((0, 2), np.int64), 0.
    norms = np.linalg.norm(features, axis=1)
    valid = norms > 1e-12
    unit = np.divide(features, norms[:, None], out=np.zeros_like(features), where=valid[:, None])
    clusters = np.zeros(n, dtype=np.int64)
    if valid.any():
        from sklearn.cluster import KMeans
        count = min(n_clusters, int(valid.sum()), len(np.unique(unit[valid], axis=0)))
        if count > 1:
            clusters[valid] = KMeans(n_clusters=count, random_state=random_state, n_init=10).fit_predict(unit[valid])
        clusters[~valid] = count
    pairs, radius = _spatial_pairs(xyz, k_neighbors, max_connection_distance)
    keep = clusters[pairs[:, 0]] == clusters[pairs[:, 1]]
    if boundary_labels is not None:
        keep &= np.all(boundary_labels[pairs[:, 0]] == boundary_labels[pairs[:, 1]], axis=1)
    within = pairs[keep]
    adjacency = coo_matrix((np.ones(2 * len(within), dtype=np.uint8),
                           (np.r_[within[:, 0], within[:, 1]], np.r_[within[:, 1], within[:, 0]])),
                          shape=(n, n)).tocsr()
    _, labels = connected_components(adjacency, directed=False)
    return labels.astype(np.int64), pairs, radius


def _camera_rows(camera_evidence, excluded_camera_ids):
    seen = {}
    for row in camera_evidence:
        if not isinstance(row, Mapping) or not row.get("camera_uid"):
            raise ValueError("each contribution record needs a physical camera_uid")
        camera = str(row["camera_uid"])
        if camera in excluded_camera_ids:
            raise ValueError("evaluation camera cannot be construction evidence")
        original = ids(row.get("original_ids", ()), unique=False)
        order = np.argsort(original)
        arrays = {}
        for name in ("visible_mass", "target_mass", "external_mass", "conflict_mass"):
            if name not in row and name in {"visible_mass", "target_mass"}:
                raise ValueError(f"camera contribution requires {name}")
            value = np.asarray(row.get(name, np.zeros(len(original))), dtype=np.float64)
            if value.shape != original.shape or not np.isfinite(value).all() or np.any(value < 0):
                raise ValueError("contribution masses must be finite, nonnegative and ID-aligned")
            arrays[name] = value[order]
        # Match the frozen native AlphaMeasurement tolerance: independently
        # accumulated float32 gradients have small relative roundoff. Saved
        # raw masses remain unchanged; only derived fractions are bounded.
        tolerance = 5e-5 * np.maximum(arrays["visible_mass"], 1.)
        if any(np.any(arrays[name] > arrays["visible_mass"] + tolerance)
               for name in ("target_mass", "external_mass", "conflict_mass")):
            raise ValueError("inside/conflict mass cannot exceed visible mass")
        canonical = (original[order], arrays)
        if camera in seen:
            previous = seen[camera]
            if (not np.array_equal(previous[0], canonical[0]) or
                    any(not np.array_equal(previous[1][name], arrays[name]) for name in arrays)):
                raise ValueError("one consolidated observation per physical camera is required; union masks before measuring")
            continue
        seen[camera] = canonical
        reference = {key: row[key] for key in ("camera_uid", "observation_uid", "role", "source_kind", "metadata") if key in row}
        yield camera, canonical[0], arrays, reference


def aggregate_observations(target, original_ids, point_regions, camera_evidence=()):
    """Pool measured target/external masses once per physical camera.

    Missing observations contribute zero evidence. Mask exterior, invisibility
    and unavailable semantics never become external labels.
    """
    original_ids = ids(original_ids, unique=False)
    labels = np.asarray(point_regions, dtype=np.int64)
    if labels.shape != original_ids.shape or np.any(labels < 0):
        raise ValueError("point regions must align with candidate IDs")
    r = int(labels.max()) + 1 if len(labels) else 0
    pooled = {name: np.zeros(r, np.float64) for name in ("visible_mass", "target_mass", "external_mass", "conflict_mass")}
    view_count = np.zeros(r, np.int64)
    references = []
    for _, camera_ids, masses, reference in _camera_rows(camera_evidence, set(target.excluded_camera_ids)):
        references.append(reference)
        common, point_index, camera_index = np.intersect1d(original_ids, camera_ids, return_indices=True)
        if not len(common):
            continue
        camera_visible = np.bincount(labels[point_index], weights=masses["visible_mass"][camera_index], minlength=r)
        view_count += camera_visible > 0
        for name, values in masses.items():
            pooled[name] += np.bincount(labels[point_index], weights=values[camera_index], minlength=r)
    sizes = np.bincount(labels, minlength=r)
    visible = pooled["visible_mass"]
    result = np.zeros((r, OBSERVATION_DIM), np.float32)
    for column, name in ((0, "target_mass"), (1, "external_mass"), (4, "conflict_mass")):
        result[:, column] = np.clip(np.divide(pooled[name], visible, out=np.zeros(r), where=visible > 0), 0., 1.)
    result[:, 2] = np.log1p(np.divide(visible, sizes, out=np.zeros(r), where=sizes > 0))
    initial = np.isin(original_ids, target.initial_g2_ids)
    result[:, 3] = np.divide(np.bincount(labels, weights=initial, minlength=r), sizes,
                             out=np.zeros(r), where=sizes > 0)
    result[:, 5] = np.log1p(view_count)
    result[:, 6] = pooled["target_mass"] > 0
    result[:, 7] = pooled["external_mass"] > 0
    return result, references


def build_region_graph(target, original_ids, xyz, features=None, *, camera_evidence=(),
                       current_owner=None, boundary_labels=None, n_clusters=32,
                       random_state=0, k_neighbors=8, max_connection_distance=None,
                       metadata=None):
    """PartField features -> clusters -> spatial/observed-boundary leaf regions."""
    original_ids = ids(original_ids, unique=False)
    n = len(original_ids)
    xyz = matrix(xyz, n, 3, name="xyz")
    features = np.zeros((n, PART_DIM), np.float32) if features is None else matrix(features, n, PART_DIM, name="features")
    if not isinstance(n_clusters, (int, np.integer)) or n_clusters < 1:
        raise ValueError("n_clusters must be positive")
    if not isinstance(k_neighbors, (int, np.integer)) or k_neighbors < 1:
        raise ValueError("k_neighbors must be positive")
    if boundary_labels is not None:
        boundary_labels = np.asarray(boundary_labels)
        if boundary_labels.ndim == 1:
            boundary_labels = boundary_labels[:, None]
        if (boundary_labels.ndim != 2 or boundary_labels.shape[0] != n or
                boundary_labels.dtype.kind not in "iu" or np.any(boundary_labels < -1)):
            raise ValueError("boundary_labels must be point-aligned integer signatures with -1 unknown")
    labels, pairs, radius = _leaf_labels(xyz, features, boundary_labels, n_clusters,
                                         random_state, k_neighbors, max_connection_distance)
    r = int(labels.max()) + 1 if n else 0
    means = np.zeros((r, PART_DIM), np.float32)
    for region in range(r):
        means[region] = features[labels == region].mean(axis=0)
    norms = np.linalg.norm(means, axis=1)
    valid = norms > 1e-12
    means = np.divide(means, norms[:, None], out=np.zeros_like(means), where=valid[:, None])
    normalization = normalization_parameters(xyz)
    geometry = geometry_descriptors(xyz, labels, normalization=normalization)
    observations, references = aggregate_observations(target, original_ids, labels, camera_evidence)
    region_pairs = np.unique(np.sort(labels[pairs], axis=1), axis=0)
    edges = []
    for left, right in region_pairs:
        if left == right:
            continue
        edges.append(RelationEdge(int(left), int(right), "adjacent",
                                 {"centroid_distance": float(np.linalg.norm(geometry[left, :3] - geometry[right, :3]))}))
    info = dict(metadata or {})
    info.update(region_method="partfield_kmeans_connected_boundary", requested_clusters=int(n_clusters),
                connection_radius=radius, construction_camera_count=len(references),
                original_gaussian_ids=True, geometry_frozen=True)
    graph = RegionGraph(target.target_uid, original_ids, xyz.copy(), features.copy(), labels,
                       means, geometry, observations, edges=edges, feature_valid=valid,
                       current_owner=current_owner, normalization=normalization,
                       evidence_refs=references, metadata=info)
    from .hierarchy import attach_observed_hierarchy
    return attach_observed_hierarchy(graph, random_state=random_state)


__all__ = ["build_region_graph", "aggregate_observations"]
