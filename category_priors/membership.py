"""Per-instance membership models with an explicit "unexplained" option.

The baseline assignment gives every Gaussian to the nearest cluster centre, so a
small object sitting on a floor is handed to the floor instance and never gets a
chance to be anything else. Measured on the 48 development scenes, 29% of the
low-support ground-truth instances are at least 80% absorbed by a host whose
median size is 15,690 Gaussians against their own 813.

This module answers one question per already-assigned Gaussian: **is it explained
by the instance that owns it?** Two models are fitted per instance:

* a shrunk multivariate Gaussian over the 32-d instance features, so a point is
  judged against its own instance's spread rather than against other centres;
* for large, flat instances ("stuff" such as floor, wall, ceiling), a plane, so a
  Gaussian that stands off the surface is not theirs to keep.

Anything that fails both is *released*: it stays unlabelled and can be re-clustered
later. Releasing is capped per instance so a bad model cannot shred a good object.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

STUFF_CLASSES = frozenset({"floor", "wall", "ceiling", "door", "window", "cabinet", "table",
                           "counter", "shelf", "stairs", "curtain", "blinds"})


@dataclass
class SurfaceModel:
    normal: np.ndarray
    offset: float
    tolerance: float
    inlier_ratio: float

    def distance(self, points: np.ndarray) -> np.ndarray:
        return np.abs(points @ self.normal - self.offset)


@dataclass
class InstanceModel:
    instance_id: int
    size: int
    feature_mean: np.ndarray
    feature_precision: np.ndarray
    feature_quantile: float
    surface: SurfaceModel | None = None
    centroid: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def mahalanobis(self, features: np.ndarray) -> np.ndarray:
        delta = features - self.feature_mean
        projected = delta @ self.feature_precision
        return np.sqrt(np.maximum(np.einsum("ij,ij->i", projected, delta), 0.0))


def surface_model(points: np.ndarray, tolerance: float = 0.03) -> SurfaceModel:
    """Least-squares plane through ``points`` with its inlier ratio."""
    centroid = points.mean(axis=0)
    centred = points - centroid
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    normal = vt[2] / max(np.linalg.norm(vt[2]), 1e-9)
    offset = float(centroid @ normal)
    residual = np.abs(points @ normal - offset)
    inlier_ratio = float((residual <= tolerance).mean())
    return SurfaceModel(normal=normal, offset=offset, tolerance=tolerance,
                        inlier_ratio=inlier_ratio)


def _shrunk_precision(features: np.ndarray, shrinkage: float = 0.1) -> np.ndarray:
    """Covariance shrunk toward its diagonal, inverted.

    Ledoit-Wolf in spirit but dependency free: with 32 dimensions and instances
    that can have a few hundred members, an unregularised inverse is unstable.
    """
    centred = features - features.mean(axis=0)
    covariance = centred.T @ centred / max(len(features) - 1, 1)
    target = np.diag(np.diag(covariance))
    shrunk = (1.0 - shrinkage) * covariance + shrinkage * target
    dimension = shrunk.shape[0]
    shrunk = shrunk + np.eye(dimension) * 1e-6
    return np.linalg.pinv(shrunk)


def fit_instance_models(xyz: np.ndarray, features: np.ndarray, labels: np.ndarray,
                        *, min_members: int = 200, planar_min_extent: float = 1.0,
                        planar_min_inlier: float = 0.8,
                        surface_tolerance: float = 0.03,
                        quantile: float = 0.95) -> dict[int, InstanceModel]:
    """Fit one model per non-negative instance label."""
    models: dict[int, InstanceModel] = {}
    for instance in sorted(int(value) for value in np.unique(labels) if value >= 0):
        members = np.flatnonzero(labels == instance)
        if len(members) < min_members:
            continue
        points = xyz[members]
        extent = float(np.linalg.norm(points.max(axis=0) - points.min(axis=0)))
        surface = surface_model(points, tolerance=surface_tolerance) \
            if extent >= planar_min_extent else None
        if surface is not None and surface.inlier_ratio < planar_min_inlier:
            surface = None
        feature_block = features[members]
        precision = _shrunk_precision(feature_block)
        model = InstanceModel(instance_id=instance, size=len(members),
                              feature_mean=feature_block.mean(axis=0),
                              feature_precision=precision, feature_quantile=0.0,
                              surface=surface, centroid=points.mean(axis=0))
        distances = model.mahalanobis(feature_block)
        model.feature_quantile = float(np.quantile(distances, quantile))
        models[instance] = model
    return models


def release_mask(xyz: np.ndarray, features: np.ndarray, labels: np.ndarray,
                 models: dict[int, InstanceModel], *, mode: str = "both",
                 feature_factor: float = 1.0, max_release_fraction: float = 0.20,
                 chunk: int = 200_000) -> np.ndarray:
    """Return a boolean mask of Gaussians that their instance cannot explain.

    ``mode`` selects the evidence: ``feature`` (Mahalanobis only), ``surface``
    (plane distance only, stuff instances) or ``both`` (either one is enough).
    """
    if mode not in {"feature", "surface", "both"}:
        raise ValueError(f"unknown release mode {mode}")
    released = np.zeros(len(labels), dtype=bool)
    for instance, model in models.items():
        members = np.flatnonzero(labels == instance)
        if not len(members):
            continue
        flag = np.zeros(len(members), dtype=bool)
        if mode in {"feature", "both"}:
            for start in range(0, len(members), chunk):
                block = members[start:start + chunk]
                distance = model.mahalanobis(features[block])
                flag[start:start + chunk] = distance > model.feature_quantile * feature_factor
        if mode in {"surface", "both"} and model.surface is not None:
            for start in range(0, len(members), chunk):
                block = members[start:start + chunk]
                off_surface = model.surface.distance(xyz[block]) > model.surface.tolerance
                if mode == "both":
                    flag[start:start + chunk] |= off_surface
                else:
                    flag[start:start + chunk] |= off_surface
        budget = int(max_release_fraction * len(members))
        if flag.sum() > budget:
            if mode in {"feature", "both"}:
                score = np.zeros(len(members), dtype=np.float64)
                for start in range(0, len(members), chunk):
                    block = members[start:start + chunk]
                    score[start:start + chunk] = model.mahalanobis(features[block])
            else:
                score = model.surface.distance(xyz[members])
            # ``flag`` indexes members; argsort over the flagged subset must be
            # mapped back through the subset's own indices (audit finding).
            flagged = np.flatnonzero(flag)
            chosen = flagged[np.argsort(-score[flag])[:budget]]
            kept = np.zeros(len(members), dtype=bool)
            kept[chosen] = True
            flag &= kept
        released[members[flag]] = True
    return released
