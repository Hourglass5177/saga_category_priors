"""Shared CPU contracts. Gaussian IDs always refer to original scene rows."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

PART_DIM = 448
GEOMETRY_DIM = 12
OBSERVATION_DIM = 8
OWNER_NAMES = ("target", "external", "unknown")
# Geometry: normalized centroid(3), sorted extents(3), covariance eigenvalue
# ratios(3), point fraction, normalized RMS radius, planarity. Centroid terms
# are masked when the reference/query pose is unknown.
GEOMETRY_NAMES = ("cx", "cy", "cz", "extent_small", "extent_mid", "extent_large",
                  "eigen_small", "eigen_mid", "eigen_large", "point_fraction",
                  "radius", "planarity")
# Contributions are pooled once per physical camera, never once per model call.
OBSERVATION_NAMES = ("target_fraction", "external_fraction", "log_visible_per_point",
                     "g2_fraction", "conflict_fraction", "log_view_count",
                     "target_observed", "external_observed")


def ids(values, *, unique=True) -> np.ndarray:
    value = np.asarray(values)
    if value.size == 0:
        return np.empty(0, dtype=np.int64)
    if value.ndim != 1 or value.dtype.kind not in "iu" or np.any(value < 0):
        raise ValueError("Gaussian IDs must be nonnegative integers (including zero)")
    value = value.astype(np.int64, copy=True)
    if len(np.unique(value)) != len(value) and not unique:
        raise ValueError("point-aligned original IDs must not repeat")
    return np.unique(value) if unique else value


def matrix(value, rows, columns=None, *, name="array"):
    value = np.asarray(value, dtype=np.float32)
    if value.size == 0:
        value = np.zeros((rows, columns or 0), dtype=np.float32)
    if value.ndim != 2 or value.shape[0] != rows or (columns is not None and value.shape[1] != columns):
        raise ValueError(f"{name}: expected ({rows}, {columns}), got {value.shape}")
    if not np.isfinite(value).all():
        raise ValueError(f"{name}: nonfinite values; use explicit missingness masks")
    return value


@dataclass
class RelationEdge:
    source: int
    target: int
    kind: str = "adjacent"
    attributes: dict[str, Any] = field(default_factory=dict)
    provenance: str = "geometry"

    def __post_init__(self):
        if self.source < 0 or self.target < 0 or self.source == self.target or not self.kind:
            raise ValueError("relation needs two distinct nonnegative node indices and a type")


@dataclass
class KnowledgeGraph:
    uid: str
    concept: str
    scope_node: str
    part_names: list[str]
    part_features: np.ndarray
    part_geometry: np.ndarray
    part_ids: list[str] = field(default_factory=list)
    parent_ids: list[str | None] = field(default_factory=list)
    edges: list[RelationEdge] = field(default_factory=list)
    text_features: np.ndarray = field(default_factory=lambda: np.empty((0, 0), np.float32))
    feature_valid: np.ndarray | None = None
    geometry_valid: np.ndarray | None = None
    points: np.ndarray = field(default_factory=lambda: np.empty((0, 3), np.float32))
    point_parts: np.ndarray = field(default_factory=lambda: np.empty(0, np.int64))
    provenance: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        p = len(self.part_names)
        if not self.uid or not self.concept or not self.scope_node or not p:
            raise ValueError("knowledge graph requires identity, concept, scope and parts")
        self.part_ids = list(self.part_ids or [str(i) for i in range(p)])
        self.parent_ids = list(self.parent_ids or [None] * p)
        if len(self.part_ids) != p or len(set(self.part_ids)) != p or len(self.parent_ids) != p:
            raise ValueError("part IDs must be unique and aligned")
        if any(parent is not None and parent not in self.part_ids for parent in self.parent_ids):
            raise ValueError("parent must refer to an existing part ID")
        self.part_features = matrix(self.part_features, p, PART_DIM, name="part_features")
        self.part_geometry = matrix(self.part_geometry, p, GEOMETRY_DIM, name="part_geometry")
        self.text_features = matrix(self.text_features, p, name="text_features")
        self.feature_valid = np.ones(p, bool) if self.feature_valid is None else np.asarray(self.feature_valid, bool)
        self.geometry_valid = np.ones((p, GEOMETRY_DIM), bool) if self.geometry_valid is None else np.asarray(self.geometry_valid, bool)
        if self.feature_valid.shape != (p,) or self.geometry_valid.shape != (p, GEOMETRY_DIM):
            raise ValueError("knowledge missingness masks must align with parts")
        self.points = np.asarray(self.points, dtype=np.float32).reshape(-1, 3)
        self.point_parts = np.asarray(self.point_parts, dtype=np.int64).reshape(-1)
        if len(self.points) != len(self.point_parts) or not np.isfinite(self.points).all():
            raise ValueError("reference points and annotated part indices must align")
        if len(self.point_parts) and (self.point_parts.min() < 0 or self.point_parts.max() >= p):
            raise ValueError("annotated point part index out of range")
        for edge in self.edges:
            if max(edge.source, edge.target) >= p:
                raise ValueError("knowledge edge references missing part")


@dataclass
class TargetState:
    target_uid: str
    scene_id: str
    scope_node: str
    initial_g2_ids: np.ndarray
    identity_anchor_ids: np.ndarray = field(default_factory=lambda: np.empty(0, np.int64))
    scope_kind: str = "whole"
    physical_owner_uid: str | None = None
    category_hypotheses: list[str] = field(default_factory=list)
    observation_refs: list[dict[str, Any]] = field(default_factory=list)
    excluded_camera_ids: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if not self.target_uid or not self.scene_id or not self.scope_node:
            raise ValueError("target identity, scene and scope are required")
        if self.scope_kind not in {"whole", "part"}:
            raise ValueError("scope_kind must be whole or part")
        self.initial_g2_ids = ids(self.initial_g2_ids)
        self.identity_anchor_ids = ids(self.identity_anchor_ids)
        self.category_hypotheses = list(dict.fromkeys(str(x).strip() for x in self.category_hypotheses if str(x).strip()))
        excluded = set(self.excluded_camera_ids)
        if any(row.get("camera_uid") in excluded for row in self.observation_refs):
            raise ValueError("evaluation camera cannot be construction evidence")


@dataclass
class RegionGraph:
    target_uid: str
    original_ids: np.ndarray
    xyz: np.ndarray
    features: np.ndarray
    point_regions: np.ndarray
    region_features: np.ndarray
    region_geometry: np.ndarray
    observations: np.ndarray
    edges: list[RelationEdge] = field(default_factory=list)
    region_names: list[str] = field(default_factory=list)
    text_features: np.ndarray = field(default_factory=lambda: np.empty((0, 0), np.float32))
    feature_valid: np.ndarray | None = None
    geometry_valid: np.ndarray | None = None
    current_owner: np.ndarray | None = None
    normalization: dict[str, Any] = field(default_factory=dict)
    evidence_refs: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        self.original_ids = ids(self.original_ids, unique=False)
        n = len(self.original_ids)
        self.xyz = matrix(self.xyz, n, 3, name="xyz")
        self.features = matrix(self.features, n, PART_DIM, name="features")
        raw = np.asarray(self.point_regions)
        if raw.shape != (n,) or raw.dtype.kind not in "iu" or (n and np.any(raw < 0)):
            raise ValueError("point_regions must be aligned nonnegative integer region indices")
        self.point_regions = raw.astype(np.int64)
        r = int(raw.max()) + 1 if n else 0
        if n and not np.array_equal(np.unique(raw), np.arange(r)):
            raise ValueError("leaf region indices must be contiguous and nonempty")
        self.region_features = matrix(self.region_features, r, PART_DIM, name="region_features")
        self.region_geometry = matrix(self.region_geometry, r, GEOMETRY_DIM, name="region_geometry")
        self.observations = matrix(self.observations, r, OBSERVATION_DIM, name="observations")
        self.text_features = matrix(self.text_features, r, name="text_features")
        self.region_names = list(self.region_names or ["unknown"] * r)
        if len(self.region_names) != r:
            raise ValueError("region names must align")
        self.feature_valid = np.ones(r, bool) if self.feature_valid is None else np.asarray(self.feature_valid, bool)
        self.geometry_valid = np.ones((r, GEOMETRY_DIM), bool) if self.geometry_valid is None else np.asarray(self.geometry_valid, bool)
        if self.feature_valid.shape != (r,) or self.geometry_valid.shape != (r, GEOMETRY_DIM):
            raise ValueError("region missingness masks must align")
        self.current_owner = np.full(n, -1, np.int64) if self.current_owner is None else np.asarray(self.current_owner, np.int64)
        if self.current_owner.shape != (n,):
            raise ValueError("current_owner must be point aligned")
        for edge in self.edges:
            if max(edge.source, edge.target) >= r:
                raise ValueError("region edge references missing node")

    @property
    def region_count(self):
        return len(self.region_features)

    def member_ids(self, region):
        return self.original_ids[self.point_regions == region]


@dataclass
class MatchResult:
    target_uid: str
    owners: list[str]
    matched_parts: list[int | None]
    reference_uid: str | None = None
    energy: float | None = None
    status: str = "unknown"
    pose: dict[str, Any] = field(default_factory=lambda: {"status": "unknown"})
    evidence_refs: list[dict[str, Any]] = field(default_factory=list)
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if len(self.owners) != len(self.matched_parts) or any(x not in OWNER_NAMES for x in self.owners):
            raise ValueError("match owners and correspondences must align")
        if self.energy is not None and not np.isfinite(self.energy):
            raise ValueError("match energy must be finite or unknown")


@dataclass
class MembershipDecision:
    target_uid: str
    scope_node: str
    target_ids: np.ndarray = field(default_factory=lambda: np.empty(0, np.int64))
    external_ids: np.ndarray = field(default_factory=lambda: np.empty(0, np.int64))
    unknown_ids: np.ndarray = field(default_factory=lambda: np.empty(0, np.int64))
    conflict_ids: np.ndarray = field(default_factory=lambda: np.empty(0, np.int64))
    reobserve: list[dict[str, Any]] = field(default_factory=list)
    evidence_refs: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        for name in ("target_ids", "external_ids", "unknown_ids", "conflict_ids"):
            setattr(self, name, ids(getattr(self, name)))
        if not self.target_uid or not self.scope_node:
            raise ValueError("decision requires target identity and scope")
