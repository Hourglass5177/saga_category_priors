"""Joint object/region inference over every Gaussian in the scene.

Geometry is input data. Learned local encoding, object/region slots, observation
messages and conditional structure messages update the same free assignments.
There is no candidate bank, source UID, fixed superpoint or per-source winner.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial
import math
from typing import Sequence

import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .structure import ClassStructure, gaussian_visibility, summarize_geometry
from .types import InstanceState, SceneInput


@dataclass
class JointInstanceConfig:
    input_dim: int
    num_classes: int
    num_objects: int = 64
    num_regions: int = 4
    hidden_dim: int = 64
    iterations: int = 3
    point_chunk_size: int = 8192
    structure_mode: str = "category"
    voxel_size: float = 0.08
    destroy_scale: bool = False
    destroy_relations: bool = False
    checkpoint_iterations: bool = True
    checkpoint_point_blocks: bool = True
    num_structure_components: int | None = None
    repair_backbone: bool = False

    def __post_init__(self):
        for name in ("input_dim", "num_classes", "num_objects", "num_regions", "hidden_dim", "iterations", "point_chunk_size"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if self.voxel_size <= 0:
            raise ValueError("voxel_size must be positive in the same units as scene.xyz (meters)")
        if self.num_structure_components is not None and self.num_structure_components < 2:
            raise ValueError("multimodal structure requires at least two shared components")
        if self.structure_mode not in ("category", "generic", "fixed", "shuffled", "none"):
            raise ValueError("invalid structure_mode")


class JointInstanceModel(nn.Module):
    def __init__(self, config: JointInstanceConfig, observation_model: nn.Module | None = None):
        super().__init__()
        self.config = config
        self.observation_model = observation_model
        width = config.hidden_dim
        self.point_encoder = nn.Sequential(nn.Linear(config.input_dim + 6, width), nn.GELU(),
                                           nn.Linear(width, width), nn.LayerNorm(width))
        self.local_encoder = nn.Sequential(nn.Linear(width * 3, width), nn.GELU(),
                                           nn.Linear(width, width))
        self.local_norm = nn.LayerNorm(width)
        self.object_queries = nn.Parameter(torch.randn(config.num_objects, width) / math.sqrt(width))
        self.region_queries = nn.Parameter(torch.randn(config.num_regions, width) / math.sqrt(width))
        self.region_offsets = nn.Parameter(torch.randn(config.num_regions, 3) * 0.08)
        self.position_encoder = nn.Linear(3, width)
        self.point_key = nn.Linear(width, width, bias=False)
        self.object_key = nn.Linear(width, width, bias=False)
        self.region_key = nn.Linear(width, width, bias=False)
        self.background_head = nn.Linear(width, 1)
        self.class_head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, config.num_classes))
        self.class_message = nn.Linear(config.num_classes, width, bias=False)
        self.existence_head = nn.Linear(width, 1)
        self.object_bandwidth = nn.Linear(width, 1)
        self.region_bandwidth = nn.Linear(width, 1)
        self.object_observation = nn.Linear(2, width, bias=False)
        self.region_observation = nn.Linear(2, width, bias=False)
        self.object_update = nn.GRUCell(width, width)
        self.region_update = nn.GRUCell(width, width)
        self.object_norm = nn.LayerNorm(width)
        self.region_norm = nn.LayerNorm(width)
        self.structure = ClassStructure(config.num_classes, config.num_regions, width,
                                        num_components=config.num_structure_components)
        self.register_buffer("class_prior", torch.full((config.num_classes,), 1 / config.num_classes))

    @torch.no_grad()
    def set_class_prior(self, counts: Tensor) -> None:
        counts = torch.as_tensor(counts, device=self.class_prior.device, dtype=self.class_prior.dtype)
        if counts.shape != self.class_prior.shape or torch.any(counts < 0) or counts.sum() <= 0:
            raise ValueError("training class counts must be nonnegative [C] with positive sum")
        self.class_prior.copy_(counts / counts.sum())

    @staticmethod
    def _scene_coordinates(xyz: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        center = xyz.mean(0)
        scale = torch.linalg.vector_norm(xyz - center, dim=-1).amax().clamp_min(1e-4)
        return (xyz - center) / scale, center, scale

    def _encode_point_chunk(self, features: Tensor, normalized: Tensor, local: Tensor) -> Tensor:
        return self.point_encoder(torch.cat((features, normalized, local), -1))

    def _encode_local_chunk(self, points: Tensor, pooled: Tensor,
                            neighbours: Tensor, indices: Tensor) -> Tensor:
        message = self.local_encoder(torch.cat((points, pooled[indices], neighbours[indices]), -1))
        return self.local_norm(points + message)

    def encode_points(self, scene: SceneInput) -> Tensor:
        """Local voxel-neighbour aggregation plus a distinct per-point residual.

        Voxels only exchange features. All points, even within one voxel, retain
        separate residuals and separate output memberships.
        """
        xyz, features = scene.xyz, scene.features
        if xyz.ndim != 2 or xyz.shape[1] != 3 or features.shape != (len(xyz), self.config.input_dim):
            raise ValueError("scene xyz/features disagree with the model input dimensions")
        if len(xyz) == 0:
            return features.new_empty(0, self.config.hidden_dim)
        normalized, _, _ = self._scene_coordinates(xyz)
        cells = torch.floor(xyz / self.config.voxel_size).long()
        unique, inverse = torch.unique(cells, dim=0, sorted=True, return_inverse=True)
        count = torch.bincount(inverse, minlength=len(unique)).to(xyz.dtype)
        centers = xyz.new_zeros(len(unique), 3)
        centers.index_add_(0, inverse, xyz)
        centers = centers / count[:, None]
        chunks = []
        for start in range(0, len(xyz), self.config.point_chunk_size):
            stop = start + self.config.point_chunk_size
            local = (xyz[start:stop] - centers[inverse[start:stop]]) / self.config.voxel_size
            args = (features[start:stop], normalized[start:stop], local)
            if self.config.checkpoint_point_blocks and torch.is_grad_enabled():
                chunks.append(checkpoint(self._encode_point_chunk, *args, use_reentrant=False))
            else:
                chunks.append(self._encode_point_chunk(*args))
        point = torch.cat(chunks)
        pooled = point.new_zeros(len(unique), point.shape[1])
        pooled.index_add_(0, inverse, point)
        pooled = pooled / count[:, None]
        # Linear grid keys allow sparse 6-neighbour lookup without an O(V^2)
        # distance matrix or a CPU-only nearest-neighbour library.
        lower = unique.amin(0) - 1
        extent = unique.amax(0) - lower + 2
        strides = torch.stack((extent[1] * extent[2], extent[2], extent.new_tensor(1)))
        keys = ((unique - lower) * strides).sum(-1)
        sorted_keys, order = keys.sort()
        neighbour_sum = pooled.clone()
        neighbour_count = count.new_ones(len(unique))
        for offset in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
            query = unique + unique.new_tensor(offset)
            query_keys = ((query - lower) * strides).sum(-1)
            positions = torch.searchsorted(sorted_keys, query_keys)
            bounded = positions.clamp_max(len(sorted_keys) - 1)
            valid = (positions < len(sorted_keys)) & (sorted_keys[bounded] == query_keys)
            target = torch.nonzero(valid, as_tuple=True)[0]
            source = order[bounded[valid]]
            neighbour_sum = neighbour_sum.index_add(0, target, pooled[source])
            neighbour_count = neighbour_count.index_add(0, target, torch.ones_like(target, dtype=count.dtype))
        neighbours = neighbour_sum / neighbour_count[:, None]
        result = []
        for start in range(0, len(xyz), self.config.point_chunk_size):
            stop = start + self.config.point_chunk_size
            args = (point[start:stop], pooled, neighbours, inverse[start:stop])
            if self.config.checkpoint_point_blocks and torch.is_grad_enabled():
                result.append(checkpoint(self._encode_local_chunk, *args, use_reentrant=False))
            else:
                result.append(self._encode_local_chunk(*args))
        return torch.cat(result)

    def _initial_slots(self, points: Tensor, normalized_xyz: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        # Farthest locations only initialize queries. They never restrict the
        # decoder's support: every slot competes for every Gaussian thereafter.
        with torch.no_grad():
            minimum = normalized_xyz.new_full((len(normalized_xyz),), float("inf"))
            next_index = normalized_xyz.square().sum(-1).argmax()
            indices = []
            for _ in range(self.config.num_objects):
                indices.append(next_index)
                distance = (normalized_xyz - normalized_xyz[next_index]).square().sum(-1)
                minimum = torch.minimum(minimum, distance)
                next_index = minimum.argmax()
            index = torch.stack(indices)
        anchors = normalized_xyz[index]
        objects = self.object_queries + points[index] + self.position_encoder(anchors)
        regions = objects[:, None] + self.region_queries[None]
        region_centers = anchors[:, None] + self.region_offsets[None]
        return objects, regions, anchors, region_centers

    def _decode_chunk(self, point: Tensor, position: Tensor, object_keys: Tensor,
                      region_keys: Tensor, existence: Tensor, object_width: Tensor,
                      region_width: Tensor, object_centers: Tensor,
                      region_centers: Tensor, point_message: Tensor | None = None) -> tuple[Tensor, Tensor]:
        key = F.normalize(self.point_key(point), dim=-1)
        logits = key @ object_keys.T * math.sqrt(self.config.hidden_dim)
        distance = (position.square().sum(-1)[:, None] + object_centers.square().sum(-1)[None]
                    - 2 * position @ object_centers.T).clamp_min(0)
        logits = logits - distance / (2 * object_width.square()[None])
        logits = logits + F.logsigmoid(existence)[None]
        membership_logits = torch.cat((self.background_head(point), logits), -1)
        if point_message is not None:
            membership_logits = membership_logits + point_message.detach()
        membership = membership_logits.softmax(-1)
        part_logits = torch.einsum("nd,krd->nkr", key, region_keys) * math.sqrt(self.config.hidden_dim)
        part_distance = (position.square().sum(-1)[:, None, None]
                         + region_centers.square().sum(-1)[None]
                         - 2 * torch.einsum("nd,krd->nkr", position, region_centers)).clamp_min(0)
        part_logits = part_logits - part_distance / (2 * region_width.square()[None])
        return membership, part_logits.softmax(-1) * membership[:, 1:, None]

    def _decode(self, points: Tensor, normalized_xyz: Tensor, objects: Tensor, regions: Tensor,
                object_centers: Tensor, region_centers: Tensor,
                class_logits: Tensor | None = None, point_message: Tensor | None = None) -> InstanceState:
        object_keys = F.normalize(self.object_key(objects), dim=-1)
        region_keys = F.normalize(self.region_key(regions), dim=-1)
        existence = self.existence_head(objects).squeeze(-1)
        class_logits = self.class_head(objects) if class_logits is None else class_logits
        object_width = F.softplus(self.object_bandwidth(objects).squeeze(-1)) + 0.1
        region_width = F.softplus(self.region_bandwidth(regions).squeeze(-1)) + 0.05
        assignment_chunks, region_chunks = [], []
        for start in range(0, len(points), self.config.point_chunk_size):
            stop = start + self.config.point_chunk_size
            args = (points[start:stop], normalized_xyz[start:stop], object_keys, region_keys,
                    existence, object_width, region_width, object_centers, region_centers)
            if point_message is not None:
                args += (point_message[start:stop],)
            # Chunking alone still saves every chunk's N*K*R softmax/distance
            # activations for backward. Recompute them one chunk at a time;
            # only the complete, freely assigned output state remains dense.
            if self.config.checkpoint_point_blocks and torch.is_grad_enabled():
                membership, part = checkpoint(self._decode_chunk, *args, use_reentrant=False)
            else:
                membership, part = self._decode_chunk(*args)
            assignment_chunks.append(membership); region_chunks.append(part)
        return InstanceState(torch.cat(assignment_chunks), torch.cat(region_chunks), class_logits,
                             existence, objects, regions)

    def _pool(self, scene: SceneInput, points: Tensor, state: InstanceState,
              normalized_xyz: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        k, r, d = self.config.num_objects, self.config.num_regions, self.config.hidden_dim
        mass = points.new_zeros(k, r)
        features = points.new_zeros(k, r, d)
        positions = points.new_zeros(k, r, 3)
        for start in range(0, len(points), self.config.point_chunk_size):
            stop = start + self.config.point_chunk_size
            weight = state.regions[start:stop]
            mass = mass + weight.sum(0)
            features = features + torch.einsum("nkr,nd->krd", weight, points[start:stop])
            positions = positions + torch.einsum("nkr,nd->krd", weight, normalized_xyz[start:stop])
        part_features = features / mass.clamp_min(1e-8)[..., None]
        part_centers = positions / mass.clamp_min(1e-8)[..., None]
        object_mass = mass.sum(-1).clamp_min(1e-8)
        object_features = features.sum(1) / object_mass[:, None]
        object_centers = positions.sum(1) / object_mass[:, None]
        return object_features, part_features, object_centers, part_centers

    def _structure_result(self, scene: SceneInput, state: InstanceState, *, assignment: Tensor | None = None,
                          regions: Tensor | None = None, structure_mode: str | None = None,
                          class_permutation: Tensor | None = None, class_probs: Tensor | None = None,
                          destroy_scale: bool | None = None, destroy_relations: bool | None = None,
                          visibility: Tensor | None = None,
                          point_features: Tensor | None = None) -> dict[str, Tensor]:
        if regions is None:
            regions = state.regions
            if assignment is not None:
                conditional = regions / state.assignment[:, 1:, None].clamp_min(1e-8)
                conditional = conditional / conditional.sum(-1, keepdim=True).clamp_min(1e-8)
                # An exactly empty predicted parent still admits all region roles
                # when supervised counterfactual members are supplied.
                conditional = torch.where(conditional.sum(-1, keepdim=True) > 0, conditional,
                                          torch.full_like(conditional, 1 / self.config.num_regions))
                regions = conditional * assignment[:, 1:, None]
        if regions.shape != state.regions.shape:
            raise ValueError("counterfactual regions must retain [N,K,R] layout")
        if point_features is None:
            point_features = state.diagnostics.get("_encoded_points")
        if point_features is None:
            point_features = self.encode_points(scene)
        # In counterfactual training, a changed membership must change every
        # pooled feature seen by the generic router, not just the geometry. The
        # class posterior is held fixed only as the intended binding condition.
        mass = regions.sum((0, 2)).clamp_min(1e-8)
        pooled = point_features.new_zeros(regions.shape[1], self.config.hidden_dim)
        for start in range(0, len(point_features), self.config.point_chunk_size):
            stop = start + self.config.point_chunk_size
            pooled = pooled + regions[start:stop].sum(-1).T @ point_features[start:stop]
        routed_state = replace(state, object_features=pooled / mass[:, None])
        geometry = summarize_geometry(scene.xyz, regions,
            gaussian_visibility(scene) if visibility is None else visibility,
            self.config.point_chunk_size,
            destroy_scale=self.config.destroy_scale if destroy_scale is None else destroy_scale,
            destroy_relations=self.config.destroy_relations if destroy_relations is None else destroy_relations)
        return self.structure(geometry, routed_state, mode=structure_mode or self.config.structure_mode,
                              class_prior=self.class_prior, class_permutation=class_permutation,
                              class_probs=class_probs)

    def structure_score(self, scene: SceneInput, state: InstanceState, **kwargs) -> Tensor:
        """Log mixture compatibility, fitted by training counterexample ranking.

        Its exponential is bounded in [0,1], but ranking alone does not calibrate
        an absolute probability of a physically valid object.
        """
        return self._structure_result(scene, state, **kwargs)["scores"]

    def structure_energy(self, scene: SceneInput, state: InstanceState, **kwargs) -> Tensor:
        return -self.structure_score(scene, state, **kwargs)

    def _update_iteration(self, objects: Tensor, regions: Tensor, object_centers: Tensor,
                          region_centers: Tensor, points: Tensor, point_message: Tensor | None = None, *, scene: SceneInput,
                          normalized_xyz: Tensor, visibility: Tensor, mode: str,
                          class_permutation: Tensor | None, destroy_scale: bool | None,
                          destroy_relations: bool | None, reference_logits: Tensor | None):
        state = self._decode(points, normalized_xyz, objects, regions, object_centers, region_centers,
                             class_logits=reference_logits, point_message=point_message)
        structure = self._structure_result(scene, state, structure_mode=mode,
            class_permutation=class_permutation, destroy_scale=destroy_scale,
            destroy_relations=destroy_relations, visibility=visibility, point_features=points)
        if self.observation_model is not None:
            observation = self.observation_model.evaluate(scene, state)
            observation_loss = observation.loss
            observed_objects = self.object_observation(observation.object_messages)
            observed_regions = self.region_observation(observation.region_messages)
        else:
            observation_loss = points.sum() * 0
            observed_objects = torch.zeros_like(objects)
            observed_regions = torch.zeros_like(regions)
        pooled_objects, pooled_regions, object_centers, region_centers = self._pool(scene, points, state, normalized_xyz)
        class_message = self.class_message(state.class_logits.softmax(-1))
        object_input = pooled_objects + observed_objects + structure["object_messages"] + class_message
        object_input = object_input + pooled_regions.mean(1)
        objects = self.object_norm(self.object_update(object_input, objects))
        region_input = pooled_regions + observed_regions + structure["region_messages"] + objects[:, None]
        shape = regions.shape
        regions = self.region_norm(self.region_update(region_input.reshape(-1, shape[-1]),
                                                       regions.reshape(-1, shape[-1])).reshape(shape))
        result = (objects, regions, object_centers, region_centers, state.class_logits, observation_loss)
        if self.config.repair_backbone:
            result += (observation.diagnostics["point_messages"],)
        return result

    def forward(self, scene: SceneInput, structure_mode: str | None = None,
                class_permutation: Tensor | None = None, *, destroy_scale: bool | None = None,
                destroy_relations: bool | None = None,
                class_trajectory: Sequence[Tensor] | None = None) -> InstanceState:
        if len(scene.xyz) == 0:
            raise ValueError("joint instance inference requires at least one Gaussian")
        mode = structure_mode or self.config.structure_mode
        if class_trajectory is not None:
            if len(class_trajectory) != self.config.iterations + 1 or any(
                    logits.shape != (self.config.num_objects, self.config.num_classes)
                    for logits in class_trajectory):
                raise ValueError("reference class trajectory must have iterations+1 tensors of shape [K,C]")
        points = self.encode_points(scene)
        normalized_xyz, _, _ = self._scene_coordinates(scene.xyz)
        objects, regions, object_centers, region_centers = self._initial_slots(points, normalized_xyz)
        visibility = gaussian_visibility(scene)
        observation_losses = []
        semantic_trajectory = []
        point_message = points.new_zeros(len(points), self.config.num_objects+1) if self.config.repair_backbone else None
        for iteration in range(self.config.iterations):
            logits = None if class_trajectory is None else class_trajectory[iteration]
            update = partial(self._update_iteration, scene=scene, normalized_xyz=normalized_xyz,
                visibility=visibility, mode=mode, class_permutation=class_permutation,
                destroy_scale=destroy_scale, destroy_relations=destroy_relations, reference_logits=logits)
            args = (objects, regions, object_centers, region_centers, points)
            if self.config.repair_backbone:
                args += (point_message,)
            if self.config.checkpoint_iterations and torch.is_grad_enabled():
                result = checkpoint(update, *args, use_reentrant=False)
            else:
                result = update(*args)
            objects, regions, object_centers, region_centers, class_logits, observation_loss = result[:6]
            if self.config.repair_backbone:
                point_message = result[6]
            semantic_trajectory.append(class_logits)
            observation_losses.append(observation_loss)
        logits = None if class_trajectory is None else class_trajectory[-1]
        state = self._decode(points, normalized_xyz, objects, regions, object_centers, region_centers,
                             class_logits=logits, point_message=point_message)
        semantic_trajectory.append(state.class_logits)
        structure = self._structure_result(scene, state, structure_mode=mode,
            class_permutation=class_permutation, destroy_scale=destroy_scale,
            destroy_relations=destroy_relations, visibility=visibility, point_features=points)
        state.diagnostics.update(structure_scores=structure["scores"], structure_energy=-structure["scores"],
            structure_routing=structure["routing"], structure_component_posterior=structure["component_posterior"],
            category_confidence=structure["category_confidence"], structure_mode=mode,
            observation_iteration_losses=observation_losses,
            gaussian_visibility=visibility, _encoded_points=points,
            class_trajectory=semantic_trajectory,
            semantic_output_source="joint_updates" if class_trajectory is None else "reference_class_trajectory")
        if self.observation_model is not None:
            observation = self.observation_model.evaluate(scene, state)
            state.diagnostics.update(observation_loss=observation.loss,
                role_posteriors=observation.role_posteriors,
                observation_diagnostics=observation.diagnostics,
                alternative_role_posteriors=observation.diagnostics.get("alternative_role_posteriors", {}))
        else:
            state.diagnostics.update(observation_loss=points.sum() * 0,
                                     role_posteriors={}, alternative_role_posteriors={})
        return state
