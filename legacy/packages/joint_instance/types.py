"""Tensor inputs shared by training and inference; labels are deliberately separate."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import torch
from torch import Tensor


@dataclass
class RayBundle:
    """Sparse physical alpha contributions, including every retained contributor.

    Each edge connects a Gaussian to an observed pixel. ``weight`` is T * alpha,
    never an object-normalized weight. residual includes unrepresented ray mass.
    """

    ray_index: Tensor
    gaussian_index: Tensor
    weight: Tensor
    residual: Tensor
    view_index: Tensor

    @property
    def num_rays(self) -> int:
        return int(self.residual.numel())

    def to(self, device: torch.device | str) -> "RayBundle":
        return replace(self, **{k: v.to(device) for k, v in vars(self).items()})


@dataclass
class ObservationGroup:
    """Correlated alternatives from one prompt on a common observed pixel domain."""

    group_id: str
    view_id: str
    ray_indices: Tensor
    masks: Tensor
    features: Tensor
    alternative_weights: Tensor | None = None

    def to(self, device: torch.device | str) -> "ObservationGroup":
        return replace(self, ray_indices=self.ray_indices.to(device),
                       masks=self.masks.to(device), features=self.features.to(device),
                       alternative_weights=None if self.alternative_weights is None
                       else self.alternative_weights.to(device))


@dataclass
class SceneInput:
    scene_id: str
    physical_scene_id: str
    xyz: Tensor
    features: Tensor
    rays: RayBundle
    observations: list[ObservationGroup] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    ray_features: Tensor | None = None

    def to(self, device: torch.device | str) -> "SceneInput":
        return replace(self, xyz=self.xyz.to(device), features=self.features.to(device),
                       rays=self.rays.to(device),
                       observations=[group.to(device) for group in self.observations],
                       ray_features=None if self.ray_features is None else self.ray_features.to(device))


@dataclass
class SceneTargets:
    """Training/evaluation only. IDs: -1 ignore, 0 background, 1..J instances.

    instance_classes[j-1] is a contiguous class index; -1 denotes unknown class.
    Optional role labels are distributions in whole/part/merged/noise order.
    """

    instance_ids: Tensor
    instance_classes: Tensor
    weights: Tensor | None = None
    role_labels: dict[str, Tensor] = field(default_factory=dict)

    def to(self, device: torch.device | str) -> "SceneTargets":
        return replace(self, instance_ids=self.instance_ids.to(device),
                       instance_classes=self.instance_classes.to(device),
                       weights=None if self.weights is None else self.weights.to(device),
                       role_labels={k: v.to(device) for k, v in self.role_labels.items()})


@dataclass
class InstanceState:
    """One shared scene explanation, with background at assignment[:, 0]."""

    assignment: Tensor
    regions: Tensor
    class_logits: Tensor
    existence_logits: Tensor
    object_features: Tensor
    region_features: Tensor
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass
class ObservationResult:
    loss: Tensor
    object_messages: Tensor
    region_messages: Tensor
    role_posteriors: dict[str, Tensor]
    diagnostics: dict[str, Any] = field(default_factory=dict)
