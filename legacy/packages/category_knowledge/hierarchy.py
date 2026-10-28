"""Observed parent groups for structure only; Gaussian ownership stays on leaves."""
from __future__ import annotations
import numpy as np

from .geometry import geometry_descriptors


def attach_observed_hierarchy(graph, *, maximum_groups=8, random_state=0):
    """Build a shallow hierarchy from frozen features without semantic labels.

    Parent indices are local to metadata['hierarchy']['parents']; they are never
    inserted into RegionGraph.point_regions or its ownership decision domain.
    Root-only membership supplies no evidence that two leaves form one part.
    """
    if maximum_groups < 1:
        raise ValueError("maximum_groups must be positive")
    n = graph.region_count
    valid = graph.feature_valid & (np.linalg.norm(graph.region_features, axis=1) > 0)
    leaf_parents = np.zeros(n, np.int64)
    groups = []
    if valid.any():
        from sklearn.cluster import KMeans
        values = graph.region_features[valid]
        count = min(maximum_groups, int(valid.sum()), len(np.unique(values, axis=0)))
        if count > 1:
            labels = KMeans(n_clusters=count, n_init=10, random_state=random_state).fit_predict(values)
        else:
            labels = np.zeros(len(values), np.int64)
        leaves = np.flatnonzero(valid)
        groups = [leaves[labels == group] for group in range(count)]
        for index, group in enumerate(groups, 1):
            leaf_parents[group] = index
    weights = np.asarray(graph.metadata.get("point_sample_weights", np.ones(len(graph.xyz))), np.float64)
    if weights.shape != (len(graph.xyz),) or not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("point_sample_weights must align with observed points and be finite positive")
    sizes = np.bincount(graph.point_regions, weights=weights, minlength=n)
    parents = []
    for index, leaves in enumerate([np.arange(n), *groups]):
        selected = np.isin(graph.point_regions, leaves)
        points = graph.xyz[selected]
        feature = np.zeros(graph.region_features.shape[1], np.float32)
        available = leaves[valid[leaves]]
        if len(available):
            feature = np.average(graph.region_features[available], axis=0, weights=sizes[available])
            norm = np.linalg.norm(feature)
            if norm > 0:
                feature = feature / norm
        geometry = np.zeros(12, np.float32)
        if len(points):
            geometry = geometry_descriptors(points, np.zeros(len(points), np.int64),
                                            normalization=graph.normalization or None,
                                            point_weights=weights[selected])[0]
            geometry[9] = weights[selected].sum() / weights.sum()
        parents.append({"node_id": "root" if index == 0 else f"observed_group_{index - 1}",
                        "parent_index": None if index == 0 else 0,
                        "leaf_ids": leaves.tolist(), "feature": feature.tolist(),
                        "feature_valid": bool(np.linalg.norm(feature) > 0),
                        "geometry": geometry.tolist(), "geometry_valid": bool(len(points)),
                        "ownership_variable": False})
    graph.metadata["hierarchy"] = {"source": "frozen_region_features", "annotation_input": False,
                                    "parents": parents, "leaf_parent_indices": leaf_parents.tolist(),
                                    "root_index": 0, "maximum_groups": int(maximum_groups)}
    return graph
