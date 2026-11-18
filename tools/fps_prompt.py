"""Prompt points inside a region: filter by contribution, then spread them out.

The teacher's correction: taking the single highest-contribution pixel puts the
box on whatever is most prominent inside the mask (the paper on the table), not
on the object the mask belongs to. His recipe is to filter the pixels by
contribution and then use farthest-point sampling so the prompts cover the region
instead of piling up on one blob.

A pixel belongs to the region when its max-contributor Gaussian spends most of its
own pixels inside the region, i.e. ``inside[g] / total[g] >= ratio``.
"""
from __future__ import annotations

import numpy as np


def farthest_point_sample(points: np.ndarray, weights: np.ndarray, count: int) -> np.ndarray:
    """Greedy farthest-point sampling; the first point is the heaviest one."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    weights = np.asarray(weights, dtype=np.float64).reshape(-1)
    if len(points) == 0 or count <= 0:
        return np.zeros((0, 2), dtype=np.float64)
    if len(points) <= count:
        return points.copy()
    order = int(np.argmax(weights))
    chosen = [order]
    distance = np.linalg.norm(points - points[order], axis=1)
    for _ in range(count - 1):
        candidate = int(np.argmax(distance))
        if distance[candidate] <= 1e-9:
            break
        chosen.append(candidate)
        distance = np.minimum(distance, np.linalg.norm(points - points[candidate], axis=1))
    return points[chosen]


def region_prompts(region: np.ndarray, contributor: np.ndarray, inside: np.ndarray,
                   total: np.ndarray, count: int, ratio: float = 0.5) -> np.ndarray:
    """Prompt points (x, y) inside ``region``, contribution-filtered and spread out."""
    rows, cols = np.where(region)
    if not len(rows):
        return np.zeros((0, 2), dtype=np.float64)
    owners = contributor[rows, cols]
    valid = (owners >= 0) & (owners < len(inside))
    if not valid.any():
        return np.zeros((0, 2), dtype=np.float64)
    rows, cols, owners = rows[valid], cols[valid], owners[valid]
    confidence = inside[owners] / np.maximum(total[owners], 1)
    keep = (inside[owners] > 0) & (confidence >= ratio)
    if keep.sum() < count:
        keep = inside[owners] > 0
    if not keep.any():
        keep = np.ones(len(owners), dtype=bool)
        confidence = np.ones(len(owners))
    points = np.stack([cols[keep], rows[keep]], axis=1).astype(np.float64)
    return farthest_point_sample(points, confidence[keep], count)
