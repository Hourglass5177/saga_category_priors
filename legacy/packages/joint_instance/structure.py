"""Multimodal compatibility for visible part arrangements, not candidate boxes.

All components are shared by the category, generic and binding interventions.
They are untrained distributions until fitted on the training split. A component
does not acquire an anatomical part name merely because it has a region slot.
Each class routes to a learned distribution over the same components. Geometry
uses the axis-aligned ScanNet gravity z axis and is invariant to yaw about it.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .types import InstanceState, SceneInput


@dataclass
class GeometryDescription:
    values: Tensor
    weights: Tensor
    centers: Tensor
    covariance: Tensor
    mass: Tensor
    visibility: Tensor
    node_dim: int
    pair_indices: Tensor


def gaussian_visibility(scene: SceneInput) -> Tensor:
    """Soft observed support per Gaussian, averaging cameras rather than pixels.

    This is observation support, not a claim that a complete physical object was
    seen. Multiple rays in one camera cannot count as multiple independent views.
    """
    count = scene.xyz.shape[0]
    rays = scene.rays
    visibility = scene.xyz.new_zeros(count)
    if rays.weight.numel() == 0:
        return visibility
    available_views, ray_view_ids = torch.unique(rays.view_index.long(), sorted=True, return_inverse=True)
    view_ids = ray_view_ids[rays.ray_index]
    n_views = len(available_views)
    keys = rays.gaussian_index.long() * n_views + view_ids
    unique, inverse = torch.unique(keys, sorted=True, return_inverse=True)
    support = scene.xyz.new_zeros(unique.numel())
    support.index_add_(0, inverse, rays.weight.to(scene.xyz))
    support = -torch.expm1(-support.clamp_min(0))
    visibility.index_add_(0, torch.div(unique, n_views, rounding_mode="floor"), support)
    return visibility / n_views


def _gravity_coordinates(vector: Tensor) -> Tensor:
    """Horizontal distance, signed height and elevation; invariant to yaw.

    Input vectors are relative and normalized by object scale. Elevation is
    undefined at the origin, so an exactly coincident region has angle zero.
    """
    horizontal = torch.linalg.vector_norm(vector[..., :2], dim=-1)
    vertical = vector[..., 2]
    radius = torch.linalg.vector_norm(vector, dim=-1)
    elevation = torch.atan2(vertical, horizontal.clamp_min(1e-8))
    elevation = torch.where(radius > 1e-6, elevation, torch.zeros_like(elevation))
    return torch.stack((horizontal, vertical, elevation), -1)


def summarize_geometry(
    xyz: Tensor,
    regions: Tensor,
    visibility: Tensor,
    chunk_size: int = 8192,
    *,
    destroy_scale: bool = False,
    destroy_relations: bool = False,
) -> GeometryDescription:
    """Differentiable sufficient statistics of free per-Gaussian assignments.

    The only point-sized intermediate is the provided N x K x R membership.
    Moments are accumulated in chunks. No voxel or old mask fixes a part boundary.
    Horizontal distance, signed height, elevation, soft contact, covariance
    shape, occupancy and observation support remain distinct from absolute metric
    scale. Coordinates must have gravity along z; no world x/y direction enters
    the structural descriptor. This does not impose yaw invariance on the entire
    image/point encoder or on its predicted memberships.
    """
    if regions.ndim != 3 or xyz.shape != (regions.shape[0], 3):
        raise ValueError("regions must be [N,K,R] and xyz [N,3]")
    if visibility.shape != (xyz.shape[0],):
        raise ValueError("visibility must have one value per Gaussian")
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    _, objects, parts = regions.shape
    # Center the coordinates before second moments to avoid catastrophic
    # cancellation in scenes with large world-coordinate offsets.
    origin = xyz.mean(0) if len(xyz) else xyz.new_zeros(3)
    mass = xyz.new_zeros(objects, parts)
    first = xyz.new_zeros(objects, parts, 3)
    second = xyz.new_zeros(objects, parts, 3, 3)
    visible = xyz.new_zeros(objects, parts)
    for start in range(0, len(xyz), chunk_size):
        x = xyz[start:start + chunk_size] - origin
        w = regions[start:start + chunk_size]
        mass = mass + w.sum(0)
        first = first + torch.einsum("nkr,nd->krd", w, x)
        second = second + torch.einsum("nkr,nd,ne->krde", w, x, x)
        visible = visible + torch.einsum("nkr,n->kr", w, visibility[start:start + chunk_size])
    return geometry_from_moments(origin, mass, first, second, visible,
                                 destroy_scale=destroy_scale, destroy_relations=destroy_relations)


def geometry_from_moments(origin: Tensor, mass: Tensor, first: Tensor,
                          second: Tensor, visible: Tensor, *,
                          destroy_scale: bool = False,
                          destroy_relations: bool = False) -> GeometryDescription:
    """Same descriptor from streamed moments, without a dense N*K*R state."""
    xyz = origin
    objects, parts = mass.shape
    denom = mass.clamp_min(1e-8)
    centered_centers = first / denom[..., None]
    covariance = second / denom[..., None, None]
    covariance = covariance - centered_centers[..., :, None] * centered_centers[..., None, :]
    covariance = (covariance + covariance.transpose(-1, -2)) * 0.5
    # An isotropic ridge preserves yaw invariance, including small regions.
    ridge = torch.eye(3, device=xyz.device, dtype=xyz.dtype) * 1e-8
    covariance = covariance + ridge
    eigenvalues = torch.linalg.eigvalsh(covariance).clamp_min(1e-8)
    radii = eigenvalues.sqrt()
    centers = centered_centers + origin
    total = mass.sum(-1).clamp_min(1e-8)
    fractions = mass / total[:, None]
    object_center = (centered_centers * fractions[..., None]).sum(1)
    relative = centered_centers - object_center[:, None]
    spread2 = eigenvalues.sum(-1) + relative.square().sum(-1)
    scale = (spread2 * fractions).sum(-1).clamp_min(1e-8).sqrt()
    relative = _gravity_coordinates(relative / scale[:, None, None])
    anisotropy = eigenvalues / eigenvalues.sum(-1, keepdim=True).clamp_min(1e-8)
    observed = (visible / denom).clamp(0, 1)
    nonempty = (mass > 1e-7).to(xyz.dtype)
    # Presence/fraction is always scored: deleting a region cannot erase all its
    # penalties simply by declaring that newly empty region unobserved.
    node = torch.cat((relative, radii.log(), anisotropy,
                      fractions.clamp_min(1e-6).log()[..., None], observed[..., None]), -1)
    node_weights = torch.cat((
        nonempty[..., None].expand(-1, -1, 9),
        torch.ones_like(mass)[..., None],
        torch.ones_like(mass)[..., None],
    ), -1)
    if destroy_scale:
        keep = xyz.new_ones(node.shape[-1]); keep[3:6] = 0
        node = node * keep
        node_weights = node_weights * keep
    if destroy_relations:
        keep = xyz.new_ones(node.shape[-1]); keep[:3] = 0
        node = node * keep
        node_weights = node_weights * keep
    pairs = torch.triu_indices(parts, parts, offset=1, device=xyz.device)
    if pairs.shape[1]:
        a, b = pairs
        delta = centers[:, b] - centers[:, a]
        distance = torch.linalg.vector_norm(delta, dim=-1)
        displacement = _gravity_coordinates(delta / scale[:, None, None])
        reach = radii[:, a].square().sum(-1).sqrt() + radii[:, b].square().sum(-1).sqrt()
        gap = (distance - reach).clamp_min(0) / reach.clamp_min(1e-6)
        contact = torch.exp(-gap)
        pair_visibility = torch.minimum(observed[:, a], observed[:, b])
        relation = torch.cat((displacement,
                              (distance / scale[:, None])[..., None],
                              contact[..., None], pair_visibility[..., None],
                              distance.clamp_min(1e-6).log()[..., None]), -1)
        relation_weights = (nonempty[:, a] * nonempty[:, b])[..., None].expand_as(relation)
        if destroy_scale:
            keep = xyz.new_ones(7); keep[6] = 0
            relation = relation * keep; relation_weights = relation_weights * keep
        if destroy_relations:
            relation = torch.zeros_like(relation)
            relation_weights = torch.zeros_like(relation_weights)
    else:
        relation = xyz.new_zeros(objects, 0, 7)
        relation_weights = relation
    whole_scale = scale.log()[:, None]
    scale_weight = torch.ones_like(whole_scale)
    if destroy_scale:
        whole_scale = torch.zeros_like(whole_scale); scale_weight = torch.zeros_like(scale_weight)
    return GeometryDescription(
        values=torch.cat((node.flatten(1), relation.flatten(1), whole_scale), -1),
        weights=torch.cat((node_weights.flatten(1), relation_weights.flatten(1), scale_weight), -1),
        centers=centers, covariance=covariance, mass=mass, visibility=observed,
        node_dim=node.shape[-1], pair_indices=pairs,
    )


class ClassStructure(nn.Module):
    """Shared modes with learned, normalized class-to-component bindings.

    Both category and generic models contain this identical architecture and M
    arrangement components (default 2*C). A confident category is still a mixture
    over M modes, not one Gaussian or a mean target shape. ``generic`` has a
    feature router over the same M components; ``fixed`` and ``shuffled`` alter
    only the class binding at the same checkpoint.
    """

    def __init__(self, num_classes: int, num_regions: int, hidden_dim: int,
                 num_components: int | None = None):
        super().__init__()
        self.num_classes = num_classes
        self.num_regions = num_regions
        self.num_components = num_classes * 2 if num_components is None else num_components
        if self.num_components < 2:
            raise ValueError("multimodal structure requires at least two shared components")
        self.node_dim = 11
        self.pair_dim = 7
        self.num_pairs = num_regions * (num_regions - 1) // 2
        self.descriptor_dim = num_regions * self.node_dim + self.num_pairs * self.pair_dim + 1
        self.component_mean = nn.Parameter(torch.randn(self.num_components, self.descriptor_dim) * 0.08)
        self.component_log_scale = nn.Parameter(torch.zeros(self.num_components, self.descriptor_dim))
        self.compatibility_bias = nn.Parameter(torch.zeros(self.num_components))
        self.compatibility_log_slope = nn.Parameter(torch.zeros(self.num_components))
        self.generic_router = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, self.num_components))
        # Symmetry-breaking initialization gives every class two possible modes.
        # Every binding remains trainable with nonzero support on all M modes;
        # these are arbitrary component indices, never hand-written part shapes.
        binding = torch.full((num_classes, self.num_components), -4.)
        classes = torch.arange(num_classes)
        binding[classes, (2 * classes) % self.num_components] = 4.
        binding[classes, (2 * classes + 1) % self.num_components] = 4.
        self.class_to_component_logits = nn.Parameter(binding)
        # Visibility conditions the emission distribution; it is not equated to
        # observed physical completeness or imposed as a hard region-count rule.
        self.visibility_condition = nn.Linear(num_regions, self.descriptor_dim, bias=False)
        nn.init.zeros_(self.visibility_condition.weight)
        self.object_message = nn.Sequential(nn.Linear(self.descriptor_dim, hidden_dim), nn.GELU(),
                                            nn.Linear(hidden_dim, hidden_dim))
        self.region_message = nn.Sequential(nn.Linear(self.node_dim + self.pair_dim, hidden_dim), nn.GELU(),
                                            nn.Linear(hidden_dim, hidden_dim))

    def class_component_distribution(self) -> Tensor:
        return self.class_to_component_logits.softmax(-1)

    def routing(self, state: InstanceState, mode: str, class_prior: Tensor,
                class_permutation: Tensor | None = None, class_probs: Tensor | None = None) -> tuple[Tensor, Tensor]:
        generic = self.generic_router(state.object_features).softmax(-1)
        probabilities = state.class_logits.softmax(-1) if class_probs is None else class_probs
        if probabilities.shape != (generic.shape[0], self.num_classes):
            raise ValueError("class probabilities must be [K,C]")
        if torch.any(probabilities < 0):
            raise ValueError("class probabilities cannot be negative")
        known = probabilities.sum(-1, keepdim=True) > 0
        probabilities = probabilities / probabilities.sum(-1, keepdim=True).clamp_min(1e-8)
        if self.num_classes > 1:
            entropy = -(probabilities * probabilities.clamp_min(1e-8).log()).sum(-1, keepdim=True)
            confidence = (1 - entropy / math.log(self.num_classes)).clamp(0, 1) * known
        else:
            confidence = known.to(probabilities.dtype)
        if mode == "generic" or mode == "none":
            return generic, torch.zeros_like(confidence)
        if mode == "fixed":
            prior = class_prior.to(generic)
            if prior.shape != (self.num_classes,) or torch.any(prior < 0) or prior.sum() <= 0:
                raise ValueError("class_prior must be a nonnegative nonempty [C] distribution")
            fixed = (prior / prior.sum()) @ self.class_component_distribution()
            return fixed[None].expand_as(generic), torch.zeros_like(confidence)
        if mode not in ("category", "shuffled"):
            raise ValueError(f"unknown structure mode: {mode}")
        binding = self.class_component_distribution()
        if mode == "shuffled":
            if class_permutation is None:
                raise ValueError("shuffled structure needs an explicit class_permutation")
            permutation = torch.as_tensor(class_permutation, device=generic.device, dtype=torch.long)
            if permutation.shape != (self.num_classes,) or not torch.equal(
                    permutation.sort().values, torch.arange(self.num_classes, device=generic.device)):
                raise ValueError("class_permutation must permute all C class-binding rows")
            # permutation[c] selects another class's component distribution.
            # Semantic probabilities and output class labels are untouched.
            binding = binding[permutation]
        conditional = probabilities @ binding
        return confidence * conditional + (1 - confidence) * generic, confidence

    def forward(self, geometry: GeometryDescription, state: InstanceState, *, mode: str,
                class_prior: Tensor, class_permutation: Tensor | None = None,
                class_probs: Tensor | None = None) -> dict[str, Tensor]:
        route, confidence = self.routing(state, mode, class_prior, class_permutation, class_probs)
        values, weights = geometry.values, geometry.weights
        conditioned = self.visibility_condition(geometry.visibility)
        means = self.component_mean[None] + conditioned[:, None]
        log_scale = self.component_log_scale.clamp(-4, 4)
        difference = values[:, None] - means
        inverse_variance = torch.exp(-2 * log_scale)[None]
        log_density = -0.5 * difference.square() * inverse_variance - log_scale[None] - 0.5 * math.log(2 * math.pi)
        compatibility = (log_density * weights[:, None]).sum(-1) / weights.sum(-1, keepdim=True).clamp_min(1)
        # Counterexample ranking learns bounded compatibility potentials. Their
        # sigmoid range does not establish calibrated validity probabilities.
        compatibility_logits = (self.compatibility_bias[None]
                                + F.softplus(self.compatibility_log_slope)[None] * compatibility)
        component_score = F.logsigmoid(compatibility_logits)
        log_route = torch.where(route > 0, route.clamp_min(1e-30).log(), torch.full_like(route, -torch.inf))
        joint = log_route + component_score
        scores = torch.logsumexp(joint, -1)
        posterior = joint.softmax(-1)
        # Conditional residuals carry the mixture's actual geometric preferences
        # into the next assignment update, rather than being diagnostic scores.
        residual = (posterior[..., None] * difference * inverse_variance).sum(1) * weights
        residual = residual.clamp(-20, 20)
        node_end = self.num_regions * self.node_dim
        node_residual = residual[:, :node_end].reshape(-1, self.num_regions, self.node_dim)
        incident = residual.new_zeros(len(residual), self.num_regions, self.pair_dim)
        if self.num_pairs:
            pair = residual[:, node_end:-1].reshape(-1, self.num_pairs, self.pair_dim)
            a, b = geometry.pair_indices
            incident.index_add_(1, a, pair)
            incident.index_add_(1, b, pair)
            incident = incident / max(1, self.num_regions - 1)
        object_message = self.object_message(residual)
        region_message = self.region_message(torch.cat((node_residual, incident), -1))
        if mode == "none":
            scores = scores * 0
            object_message = object_message * 0
            region_message = region_message * 0
        return dict(scores=scores, object_messages=object_message, region_messages=region_message,
                    component_scores=component_score, component_posterior=posterior,
                    component_compatibility=component_score.exp(), routing=route,
                    category_confidence=confidence.squeeze(-1))
