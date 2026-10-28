"""Pool frozen point descriptors over actual annotated descendant surfaces."""
from __future__ import annotations

import numpy as np

from .types import PART_DIM, KnowledgeGraph


def pool_annotated_features(graph: KnowledgeGraph, point_features, point_weights=None):
    """Return normalized part means and masks, including internal hierarchy nodes.

    A point retains one annotation row. A parent pools the union of its own and
    descendant annotations, without duplicating surfaces or inventing labels.
    Neither the source graph nor the point features is modified.
    """
    values = np.asarray(point_features, np.float32)
    if values.shape != (len(graph.points), PART_DIM) or not np.isfinite(values).all():
        raise ValueError("annotated point features must be aligned finite N x 448")
    weights = np.ones(len(values), np.float32) if point_weights is None else np.asarray(point_weights, np.float32)
    if weights.shape != (len(values),) or not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("point weights must be aligned, finite and positive")
    count = len(graph.part_names)
    lookup = {part: index for index, part in enumerate(graph.part_ids)}
    children = [[] for _ in range(count)]
    for child, parent in enumerate(graph.parent_ids):
        if parent is not None:
            children[lookup[parent]].append(child)
    descendants, active = {}, set()

    def visit(index):
        if index in active:
            raise ValueError("annotated part hierarchy contains a cycle")
        if index not in descendants:
            active.add(index)
            members = {index}
            for child in children[index]:
                members.update(visit(child))
            active.remove(index)
            descendants[index] = members
        return descendants[index]

    features = np.zeros((count, PART_DIM), np.float32)
    valid = np.zeros(count, bool)
    for part in range(count):
        selected = np.isin(graph.point_parts, sorted(visit(part)))
        if selected.any():
            mean = np.average(values[selected], axis=0, weights=weights[selected])
            norm = np.linalg.norm(mean)
            if norm > 0:
                features[part], valid[part] = mean / norm, True
    return features, valid
