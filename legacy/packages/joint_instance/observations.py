"""Correlated, ambiguous mask observations of one shared 3D scene.

Roles describe observations, not four different scene predictions. A part mask
constrains a subset of a parent's latent regions. A merged mask can be explained
by several existing objects without merging their identities. Noise has a fixed,
training-calibrated prior and a candidate-independent likelihood.
"""
from __future__ import annotations

from itertools import combinations
import math
import weakref
from typing import Iterable, Mapping, Sequence

import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .rendering import project_assignments, project_memberships
from .types import InstanceState, ObservationGroup, ObservationResult, SceneInput, SceneTargets


ROLES = ("whole", "part", "merged", "noise")


class _DetachedParentRegions(torch.autograd.Function):
    """Keep parent mass in forward, cancelling its scale before division in backward.

    The unfused derivative of parent * regions / sum(regions) divides by
    tiny joint probabilities before their parent scale cancels. That can
    overflow even when both the result and its exact derivative are finite.
    Parent is deliberately detached: exterior part evidence must not reject
    the parent. Preserve the original zero-mass branch and forward arithmetic.
    """

    @staticmethod
    def forward(ctx, regions: Tensor, parent: Tensor) -> Tensor:
        total = regions.sum(-1, keepdim=True)
        denominator = torch.where(total > 0, total, torch.ones_like(total))
        ctx.save_for_backward(regions, parent, denominator)
        return parent * (regions / denominator)

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        regions, parent, denominator = ctx.saved_tensors
        gradient = torch.empty_like(regions)
        # Recompute conditional probabilities in chunks instead of retaining
        # another full Gaussian-by-object-by-region tensor across iterations.
        for start in range(0, len(regions), 8192):
            rows = slice(start, start + 8192)
            conditional = regions[rows] / denominator[rows]
            upstream = grad_output[rows]
            centered = upstream - (upstream * conditional).sum(-1, keepdim=True)
            gradient[rows] = (parent[rows] / denominator[rows]) * centered
        return gradient, None


def _feature_rows(group: ObservationGroup, feature_dim: int) -> Tensor:
    features = group.features
    if features.ndim == 1:
        features = features[None].expand(group.masks.shape[0], -1)
    if features.shape != (group.masks.shape[0], feature_dim):
        raise ValueError("observation features must be [alternatives, feature_dim] or [feature_dim]")
    return features


def _coalesce_groups(groups: Sequence[ObservationGroup], feature_dim: int) -> list[ObservationGroup]:
    """The same prompt ID is one observation, including duplicated input rows."""
    result: dict[str, ObservationGroup] = {}
    for group in groups:
        if group.masks.ndim != 2 or group.masks.shape[1] != group.ray_indices.numel():
            raise ValueError("masks must be [alternatives, observed rays]")
        if group.ray_indices.dtype != torch.long or group.ray_indices.ndim != 1:
            raise ValueError("observed ray indices must be one-dimensional torch.long")
        if group.masks.shape[0] == 0 or group.ray_indices.numel() == 0:
            continue
        features = _feature_rows(group, feature_dim)
        if not torch.isfinite(group.masks).all() or ((group.masks < 0) | (group.masks > 1)).any():
            raise ValueError("mask values must be finite probabilities")
        weights = group.alternative_weights
        if weights is None:
            weights = features.new_ones(group.masks.shape[0])
        if weights.shape != (group.masks.shape[0],) or not torch.isfinite(weights).all() or (weights < 0).any():
            raise ValueError("alternative weights must be finite and nonnegative")
        old = result.get(group.group_id)
        if old is not None:
            if old.view_id != group.view_id or not torch.equal(old.ray_indices, group.ray_indices):
                raise ValueError("one observation group cannot mix views or pixel domains")
            group = ObservationGroup(group.group_id, group.view_id, group.ray_indices,
                                     torch.cat((old.masks, group.masks)),
                                     torch.cat((old.features, features)),
                                     torch.cat((old.alternative_weights, weights)))
        else:
            group = ObservationGroup(group.group_id, group.view_id, group.ray_indices,
                                     group.masks, features, weights)
        result[group.group_id] = group
    return list(result.values())


def _unique_alternatives(group: ObservationGroup) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Duplicate masks do not change a group's prior mass or number of votes.

    Duplicate explicit weights/features are averaged, not summed. The returned
    inverse index maps original alternatives to their unique mask hypothesis.
    """
    masks, inverse, counts = torch.unique(group.masks, dim=0, return_inverse=True, return_counts=True)
    features = group.features.new_zeros((masks.shape[0], group.features.shape[1]))
    features = features.index_add(0, inverse, group.features) / counts[:, None]
    weights = group.alternative_weights.new_zeros(masks.shape[0]).index_add(
        0, inverse, group.alternative_weights) / counts
    if weights.sum() <= 0:
        raise ValueError("an observation group needs positive alternative prior mass")
    return masks, features, weights / weights.sum(), inverse


class ObservationRoleModel(nn.Module):
    def __init__(self, feature_dim: int = 8, hidden_dim: int = 32, *,
                 noise_prior: float = 0.05, max_merged_objects: int = 2,
                 max_part_regions: int | None = None, likelihood_scale: float = 1.,
                 residual_foreground_probability: float = 0.5,
                 checkpoint_groups: bool = True):
        super().__init__()
        if feature_dim < 0 or hidden_dim < 1 or not 0 <= noise_prior < 1:
            raise ValueError("invalid role feature dimensions or noise prior")
        if max_merged_objects < 2 or likelihood_scale <= 0:
            raise ValueError("merged masks need at least two objects and a positive likelihood scale")
        if max_part_regions is not None and max_part_regions < 1:
            raise ValueError("max_part_regions must be positive")
        if not 0 <= residual_foreground_probability <= 1:
            raise ValueError("invalid residual observation probability")
        self.feature_dim = feature_dim
        self.max_merged_objects = max_merged_objects
        self.max_part_regions = max_part_regions
        self.likelihood_scale = float(likelihood_scale)
        self.residual_foreground_probability = float(residual_foreground_probability)
        self.checkpoint_groups = bool(checkpoint_groups)
        # Execution-only cache; validated separately before enabling in training.
        self.cache_prepared_groups = False
        self._prepared_observations = None
        # Only fixed observation features enter this prior, never fitting residuals.
        self.role_head = nn.Sequential(nn.Linear(feature_dim, hidden_dim), nn.Tanh(),
                                       nn.Linear(hidden_dim, 3))
        nn.init.zeros_(self.role_head[-1].weight)
        nn.init.zeros_(self.role_head[-1].bias)
        self.register_buffer("noise_prior", torch.tensor(float(noise_prior)))
        self.register_buffer("temperature", torch.tensor(1.))
        self.register_buffer("calibration_frozen", torch.tensor(False))

    def role_log_priors(self, features: Tensor, available: Tensor | None = None) -> Tensor:
        logits = self.role_head(features) / self.temperature.clamp_min(1e-4)
        if available is not None:
            logits = logits.masked_fill(~available[None, :3], -torch.inf)
        ordinary = F.log_softmax(logits, dim=-1) + torch.log1p(-self.noise_prior)
        noise = torch.log(self.noise_prior).expand(features.shape[0], 1)
        return torch.cat((ordinary, noise), dim=-1)

    def freeze_calibration(self, *, freeze_classifier: bool = True) -> "ObservationRoleModel":
        """Freeze noise/temperature; optionally also freeze the role classifier.

        During joint training, ``freeze_classifier=False`` still permits the
        classifier to learn from training role labels. Noise and temperature
        remain fixed buffers, and can no longer be recalibrated.
        """
        self.calibration_frozen.fill_(True)
        if freeze_classifier:
            for parameter in self.role_head.parameters():
                parameter.requires_grad_(False)
        return self

    @torch.no_grad()
    def calibrate_from_counts(self, role_counts: Tensor, *, smoothing: float = 1.,
                              temperature: float = 1.,
                              noise_foreground_probability: float = 0.5) -> dict[str, float]:
        """Initialise priors from training role frequencies, before joint fit.

        The noise observation model stays a uniform Bernoulli. The explicit
        argument makes unsupported, foreground-biased noise models an error.
        """
        if bool(self.calibration_frozen):
            raise RuntimeError("role calibration has been frozen")
        counts = torch.as_tensor(role_counts, device=self.noise_prior.device,
                                 dtype=self.noise_prior.dtype)
        if counts.shape != (4,) or (counts < 0).any() or counts.sum() <= 0:
            raise ValueError("need four nonnegative labelled training role counts")
        if smoothing <= 0 or temperature <= 0 or noise_foreground_probability != 0.5:
            raise ValueError("positive smoothing/temperature and uniform noise are required")
        frequency = (counts + smoothing) / (counts.sum() + 4*smoothing)
        self.noise_prior.copy_(frequency[3])
        self.temperature.fill_(temperature)
        ordinary = frequency[:3] / frequency[:3].sum()
        self.role_head[-1].bias.copy_(ordinary.log() * temperature)
        return {"noise_prior": float(self.noise_prior), "temperature": temperature,
                "labelled_alternatives": float(counts.sum())}

    @torch.no_grad()
    def calibrate(self, calibration: Iterable[tuple[SceneInput, SceneTargets | Mapping[str, Tensor]]],
                   *, smoothing: float = 1.) -> dict[str, float]:
        """Initial count calibration accepted by the training data adapter."""
        counts = self.noise_prior.new_zeros(4)
        for scene, targets in calibration:
            labels = infer_training_role_labels(scene, targets) if isinstance(targets, SceneTargets) else targets
            # A repeated copy of one alternative does not alter its role prior.
            for group in _coalesce_groups(scene.observations, self.feature_dim):
                if group.group_id not in labels:
                    continue
                target = labels[group.group_id].to(counts)
                if target.ndim == 1:
                    target = target[None].expand(group.masks.shape[0], -1)
                if target.shape != (group.masks.shape[0], 4):
                    raise ValueError("role targets must be [A,4] or [4]")
                _, inverse, multiplicity = torch.unique(group.masks, dim=0, return_inverse=True, return_counts=True)
                unique = target.new_zeros((multiplicity.numel(), 4)).index_add(0, inverse, target)
                unique = unique / multiplicity[:, None]
                valid = unique.sum(-1) > 0
                if valid.any():
                    counts += (unique[valid]/unique[valid].sum(-1, keepdim=True)).sum(0)
        return self.calibrate_from_counts(counts, smoothing=smoothing)

    def role_supervision_loss(self, scene: SceneInput,
                              targets: SceneTargets | Mapping[str, Tensor]) -> Tensor:
        """Train priors on GT-derived roles, not on self-selected posteriors.

        Labels can be [A,4] per alternative or [4] for a labelled group. Rows of
        zeros denote unknown training annotation and do not become noise labels.
        """
        labels = (infer_training_role_labels(scene, targets)
                  if isinstance(targets, SceneTargets) else targets)
        losses = []
        for group in scene.observations:
            if group.group_id not in labels or group.masks.shape[0] == 0:
                continue
            features = _feature_rows(group, self.feature_dim)
            target = labels[group.group_id].to(features)
            if target.ndim == 1:
                target = target[None].expand(features.shape[0], -1)
            if target.shape != (features.shape[0], 4):
                raise ValueError("role targets must be [A,4] or [4]")
            # Correlated copies must not reweight even the training role head.
            _, inverse, multiplicity = torch.unique(group.masks, dim=0, return_inverse=True, return_counts=True)
            unique_features = features.new_zeros((multiplicity.numel(), features.shape[1])).index_add(0, inverse, features)
            features = unique_features / multiplicity[:, None]
            unique_target = target.new_zeros((multiplicity.numel(), 4)).index_add(0, inverse, target)
            target = unique_target / multiplicity[:, None]
            valid = target.sum(-1) > 0
            if not valid.any():
                continue
            target = target[valid] / target[valid].sum(-1, keepdim=True)
            log_prior = self.role_log_priors(features[valid])
            # A zero fixed noise prior is useful for a noiseless diagnostic.
            safe = torch.where(target > 0, log_prior, torch.zeros_like(log_prior))
            losses.append(-(target * safe).sum(-1).mean())
        if losses:
            return torch.stack(losses).mean()
        return self.role_head[-1].weight.sum() * 0.

    @torch.no_grad()
    def calibrate_role_priors(self, scenes_and_targets: Iterable[tuple[SceneInput, SceneTargets]],
                              *, smoothing: float = 1., temperatures: Sequence[float] =
                              (0.25, 0.5, 0.75, 1., 1.5, 2., 4.)) -> dict[str, float]:
        """Calibrate on held-out *training* scenes, then freeze explicitly.

        This is never called by evaluate. Noise frequency and temperature depend
        only on labelled training observations, not candidate mismatch at test.
        """
        if bool(self.calibration_frozen):
            raise RuntimeError("role calibration has been frozen")
        if smoothing <= 0:
            raise ValueError("calibration smoothing must be positive")
        logits, targets = [], []
        for scene, truth in scenes_and_targets:
            labels = infer_training_role_labels(scene, truth)
            for group in scene.observations:
                target = labels[group.group_id].to(self.noise_prior)
                valid = target.sum(-1) > 0
                if valid.any():
                    logits.append(self.role_head(_feature_rows(group, self.feature_dim))[valid])
                    targets.append(target[valid] / target[valid].sum(-1, keepdim=True))
        if not targets:
            raise ValueError("calibration needs labelled training observations")
        values, target = torch.cat(logits), torch.cat(targets)
        noise = (target[:, 3].sum() + smoothing) / (target.shape[0] + 2 * smoothing)
        self.noise_prior.copy_(noise.clamp(1e-6, 1-1e-6))
        ordinary = target[:, :3]
        valid = ordinary.sum(-1) > 0
        best_temperature, best_loss = 1., math.inf
        for temperature in temperatures if valid.any() else ():
            if temperature <= 0:
                raise ValueError("calibration temperatures must be positive")
            value = -(ordinary[valid] * F.log_softmax(values[valid] / temperature, -1)).sum(-1).mean()
            if float(value) < best_loss:
                best_temperature, best_loss = float(temperature), float(value)
        self.temperature.fill_(best_temperature)
        return {"noise_prior": float(self.noise_prior), "temperature": best_temperature,
                "labelled_alternatives": int(target.shape[0])}

    def _evaluate_group(self, object_mass: Tensor, region_mass: Tensor,
                        negative_region_mass: Tensor, visible_mass: Tensor,
                        residual_mass: Tensor, masks: Tensor, features: Tensor,
                        alternative_weight: Tensor, rays: Tensor, incidence: tuple,
                        counts: Tensor, role_ids: Tensor, available: Tensor) -> tuple[Tensor, ...]:
        """One prompt's full hypothesis calculation, recomputed during backward.

        Global projection tensors are shared inputs. Slice them *inside* this
        function: saving per-prompt gathered copies outside checkpoint would
        retain the same large view once for every prompt.
        """
        k, r = region_mass.shape[1:]
        normal_ids, part_ids, normal_incidence, parent_incidence, child_incidence = incidence
        log_priors = self.role_log_priors(features, available)
        objects, child = object_mass[rays], region_mass[rays]
        negative_child = negative_region_mass[rays]
        visible, residual = visible_mass[rays], residual_mass[rays]
        flat_child = child.reshape(-1, k*r).T
        flat_negative_child = negative_child.reshape(-1, k*r).T
        normal_mass = normal_incidence @ objects.T
        part_mass = child_incidence @ flat_child
        negative_part_mass = child_incidence @ flat_negative_child
        mass = objects.new_zeros((role_ids.numel()-1, rays.numel())).index_copy(
            0, normal_ids, normal_mass).index_copy(0, part_ids, part_mass)
        negative_mass = mass.index_copy(0, part_ids, negative_part_mass)
        probability = (mass + self.residual_foreground_probability * residual[None]).clamp(1e-6, 1-1e-6)
        negative_probability = (negative_mass +
                                self.residual_foreground_probability * residual[None]).clamp(1e-6, 1-1e-6)
        # Mean likelihood gives each prompt one vote, irrespective of duplicated
        # pixels or alternatives. Every hypothesis remains in the marginal.
        log_likelihood = (masks @ probability.log().T +
                          (1-masks) @ torch.log1p(-negative_probability).T) / masks.shape[1]
        ordinary = (log_priors[:, role_ids[:-1]] - counts[role_ids[:-1]].log()[None] +
                    self.likelihood_scale * log_likelihood)
        noise = log_priors[:, 3:4] - self.likelihood_scale * math.log(2.)
        log_joint = torch.cat((ordinary, noise), dim=1) + alternative_weight.log()[:, None]
        log_evidence = torch.logsumexp(log_joint.reshape(-1), dim=0)
        posterior = torch.exp(log_joint - log_evidence)
        role_posterior = object_mass.new_zeros(4).index_add(0, role_ids, posterior.sum(0))
        per_alternative = object_mass.new_zeros((masks.shape[0], 4)).index_add(1, role_ids, posterior)
        per_alternative = per_alternative / per_alternative.sum(-1, keepdim=True).clamp_min(1e-12)
        # Sum responsibilities over alternatives first, then use the same fixed
        # incidence matrices to distribute messages. This is algebraically the
        # per-hypothesis calculation, without H Python loops or H*P*K tensors.
        positive = posterior[:, :-1].T @ masks / masks.shape[1]
        negative = posterior[:, :-1].T @ (1-masks) / masks.shape[1]
        normal_positive = (positive[normal_ids] * (visible[None]-normal_mass).clamp_min(0) /
                           (normal_mass + 1e-8*normal_incidence.sum(-1, keepdim=True)))
        object_positive = ((normal_incidence.T @ normal_positive) * (objects.T+1e-8)).sum(-1)
        object_negative = ((normal_incidence.T @ negative[normal_ids]) * objects.T).sum(-1)
        parent_positive = parent_incidence.T @ positive[part_ids]
        object_positive = object_positive + (parent_positive * (visible[None]-objects.T).clamp_min(0)).sum(-1)
        object_messages = torch.stack((object_positive, object_negative), dim=-1)
        part_parent_mass = parent_incidence @ objects.T
        part_positive = (positive[part_ids] * (part_parent_mass-part_mass).clamp_min(0) /
                         (part_mass + 1e-8*child_incidence.sum(-1, keepdim=True)))
        child_positive = ((child_incidence.T @ part_positive) * (flat_child+1e-8)).sum(-1)
        child_negative = ((child_incidence.T @ negative[part_ids]) * flat_negative_child).sum(-1)
        region_messages = torch.stack((child_positive, child_negative), dim=-1).reshape(k, r, 2)
        return (-log_evidence, object_messages, region_messages, role_posterior,
                per_alternative, log_priors.exp())

    def _prepare_groups(self, scene: SceneInput, reference: Tensor):
        """Reuse only fixed input preprocessing, never model outputs or graphs.

        Augmentation creates a new scene. Tensor versions also invalidate the
        cache after in-place edits; differentiable or inference-mode inputs are
        deliberately recomputed. The weak scene reference retains no point data.
        """
        signature = None
        if self.cache_prepared_groups and not torch.is_inference_mode_enabled():
            def stamp(tensor):
                if tensor is None:
                    return None
                if tensor.requires_grad:
                    raise ValueError("differentiable observation input")
                return (id(tensor), tensor._version)
            try:
                signature = (self.feature_dim, reference.device, reference.dtype,
                    scene.rays.num_rays, stamp(scene.rays.view_index), tuple(
                        (g.group_id, g.view_id, stamp(g.ray_indices), stamp(g.masks),
                         stamp(g.features), stamp(g.alternative_weights)) for g in scene.observations))
            except (ValueError, RuntimeError):
                pass
        cached = self._prepared_observations
        if signature is not None and cached is not None and cached[0]() is scene and cached[1] == signature:
            return cached[2]
        self._prepared_observations = None
        groups = _coalesce_groups(scene.observations, self.feature_dim)
        def prepare_rows():
            for group in groups:
                rays = group.ray_indices
                if rays.min() < 0 or rays.max() >= scene.rays.num_rays:
                    raise ValueError("observation ray out of range")
                if torch.unique(scene.rays.view_index[rays]).numel() > 1:
                    raise ValueError("one observation group must belong to one view")
                masks, features, alternative_weight, inverse = _unique_alternatives(group)
                masks, features = masks.to(reference), features.to(reference)
                alternative_weight = alternative_weight.to(reference)
                original_unique_count = masks.shape[0]
                informative = (masks.sum(-1) > 0) & (alternative_weight > 0)
                active_alternatives = torch.nonzero(informative, as_tuple=False).flatten()
                if not informative.any():
                    yield (group, None, None, None, None, 0, None)
                    continue
                masks, features = masks[informative], features[informative]
                alternative_weight = alternative_weight[informative]
                alternative_weight = alternative_weight / alternative_weight.sum()
                yield (group, masks, features, alternative_weight, inverse,
                       original_unique_count, active_alternatives)
        # The uncached path preserves the original per-group allocation order.
        result = (groups, list(prepare_rows()) if signature is not None else prepare_rows())
        if signature is not None:
            self._prepared_observations = (weakref.ref(scene), signature, result)
        return result

    def evaluate(self, scene: SceneInput, state: InstanceState) -> ObservationResult:
        assignment, regions = state.assignment, state.regions
        if regions.ndim != 3 or regions.shape[:2] != (assignment.shape[0], assignment.shape[1]-1):
            raise ValueError("regions must be joint [Gaussian, object, region] probabilities")
        k, r = regions.shape[1:]
        if k < 1 or r < 1:
            raise ValueError("at least one object and latent region are required")
        zero = assignment.sum() * 0. + regions.sum() * 0.
        object_messages = assignment.new_zeros((k, 2)) + zero
        region_messages = assignment.new_zeros((k, r, 2)) + zero
        groups, prepared = self._prepare_groups(scene, assignment)
        if not groups:
            return ObservationResult(zero, object_messages, region_messages, {},
                                     {"groups": 0, "alternative_role_posteriors": {}})
        if not torch.allclose(regions.sum(-1), assignment[:, 1:], atol=2e-5):
            raise ValueError("joint regions must sum to their parent assignment")
        if not torch.isfinite(regions).all() or (regions < 0).any():
            raise ValueError("joint region probabilities must be finite and nonnegative")
        rendered = project_assignments(scene.rays, assignment)
        object_mass = rendered.objects
        visible_mass = rendered.visible_mass
        region_mass = project_memberships(scene.rays, regions.reshape(regions.shape[0], -1)).reshape(-1, k, r)
        # A part's exterior rejects only that child, never its parent object.
        # Normalising joint regions removes their shared parent scale from the
        # backward path, while the detached parent keeps the forward projection
        # at exactly the same physical mass. Positive part evidence below still
        # uses region_mass and can therefore recruit a Gaussian into the parent.
        negative_regions = _DetachedParentRegions.apply(regions, assignment[:, 1:, None].detach())
        negative_region_mass = project_memberships(scene.rays, negative_regions.reshape(
            regions.shape[0], -1)).reshape(-1, k, r)
        return self.evaluate_projected(scene, rendered.mass, region_mass, negative_region_mass)

    def evaluate_projected(self, scene: SceneInput, mass: Tensor, region_mass: Tensor,
                           negative_region_mass: Tensor) -> ObservationResult:
        """Identical observation likelihood/messages from exact streamed T*alpha sums."""
        from .rendering import RenderedAssignments
        assignment = mass
        k, r = region_mass.shape[1:]
        zero = mass.sum()*0 + region_mass.sum()*0
        object_messages = mass.new_zeros((k, 2)) + zero
        region_messages = mass.new_zeros((k, r, 2)) + zero
        groups, prepared = self._prepare_groups(scene, mass)
        if not groups:
            return ObservationResult(zero, object_messages, region_messages, {},
                                     {"groups": 0, "alternative_role_posteriors": {}})
        rendered = RenderedAssignments(mass, scene.rays.residual)
        object_mass, visible_mass = rendered.objects, rendered.visible_mass
        part_limit = max(1, r-1) if self.max_part_regions is None else min(self.max_part_regions, max(1, r-1))
        part_sets = [subset for size in range(1, part_limit+1) for subset in combinations(range(r), size)]
        merge_sets = [subset for size in range(2, min(k, self.max_merged_objects)+1)
                      for subset in combinations(range(k), size)]
        # Each record is role, existing parent IDs, and child-region IDs.
        hypotheses = [(0, (i,), ()) for i in range(k)]
        hypotheses += [(1, (i,), subset) for i in range(k) for subset in part_sets]
        hypotheses += [(2, subset, ()) for subset in merge_sets]
        counts = (k, k * len(part_sets), len(merge_sets), 1)
        available = torch.tensor([count > 0 for count in counts], device=assignment.device)
        role_ids = torch.tensor([h[0] for h in hypotheses]+[3], device=assignment.device)
        normal_ids = [h for h, (role, _, _) in enumerate(hypotheses) if role != 1]
        part_ids = [h for h, (role, _, _) in enumerate(hypotheses) if role == 1]
        # Build fixed selection matrices once on CPU, not by launching a CUDA
        # operation for each hypothesis or each observation. All groups share
        # these tensors, including during checkpoint recomputation.
        normal_incidence = torch.zeros((len(normal_ids), k))
        parent_incidence = torch.zeros((len(part_ids), k))
        child_incidence = torch.zeros((len(part_ids), k*r))
        for row, h in enumerate(normal_ids):
            normal_incidence[row, list(hypotheses[h][1])] = 1.
        for row, h in enumerate(part_ids):
            parent, subset = hypotheses[h][1][0], hypotheses[h][2]
            parent_incidence[row, parent] = 1.
            child_incidence[row, [parent*r+child for child in subset]] = 1.
        incidence = (torch.tensor(normal_ids, device=assignment.device),
                     torch.tensor(part_ids, device=assignment.device),
                     normal_incidence.to(assignment), parent_incidence.to(assignment),
                     child_incidence.to(assignment))
        counts = assignment.new_tensor(counts)
        losses, role_posteriors, alternative_posteriors, group_info = [], {}, {}, {}
        uninformative_groups = []
        for (group, masks, features, alternative_weight, inverse,
             original_unique_count, active_alternatives) in prepared:
            rays = group.ray_indices
            if masks is None:
                uninformative_groups.append(group.group_id)
                alternative_posteriors[group.group_id] = assignment.new_zeros((group.masks.shape[0], 4))
                continue
            arguments = (object_mass, region_mass, negative_region_mass, visible_mass,
                         rendered.residual, masks, features, alternative_weight, rays,
                         incidence, counts, role_ids, available)
            if self.checkpoint_groups and torch.is_grad_enabled():
                result = checkpoint(self._evaluate_group, *arguments, use_reentrant=False)
            else:
                result = self._evaluate_group(*arguments)
            loss, object_message, region_message, role_posterior, per_alternative, prior = result
            losses.append(loss)
            object_messages = object_messages + object_message
            region_messages = region_messages + region_message
            role_posteriors[group.group_id] = role_posterior
            all_alternatives = assignment.new_zeros((original_unique_count, 4)).index_copy(
                0, active_alternatives, per_alternative)
            alternative_posteriors[group.group_id] = all_alternatives[inverse]
            group_info[group.group_id] = {"alternatives": int(masks.shape[0]),
                "input_alternatives": int(group.masks.shape[0]), "rays": int(rays.numel()),
                "mean_residual": rendered.residual[rays].mean(), "role_prior": prior}
        divisor = len(losses)
        if not divisor:
            return ObservationResult(zero, object_messages, region_messages, {},
                                     {"groups": 0, "alternative_role_posteriors": alternative_posteriors,
                                      "uninformative_groups": uninformative_groups})
        return ObservationResult(torch.stack(losses).mean(), object_messages/divisor,
                                 region_messages/divisor, role_posteriors,
                                 {"groups": divisor, "group_details": group_info,
                                  "alternative_role_posteriors": alternative_posteriors,
                                  "uninformative_groups": uninformative_groups,
                                  "max_merged_objects": self.max_merged_objects})


def infer_training_role_labels(scene: SceneInput, targets: SceneTargets, *,
                               whole_coverage: float = 0.8, purity: float = 0.8,
                               min_second_fraction: float = 0.15) -> dict[str, Tensor]:
    """Automatic role labels from training GT, never used during inference.

    Whole/partial coverage uses the GT object's *visible mass in the full sampled
    view*. Occluded rear mass is not counted as missing. A crop missing visible
    foreground is partial evidence, not proof of a named semantic part. Ignored
    GT mass produces an unknown (zero) label, rather than a noise supervision.
    """
    ids = targets.instance_ids
    if ids.shape != (scene.xyz.shape[0],):
        raise ValueError("one training instance ID is required per Gaussian")
    count = targets.instance_classes.numel()
    if (ids > count).any():
        raise ValueError("instance IDs exceed the training class table")
    assignment = F.one_hot(ids.clamp_min(0).long(), num_classes=count+1).to(scene.features)
    assignment = assignment * (ids >= 0)[:, None]
    mass = project_memberships(scene.rays, assignment)
    result = {}
    for group in scene.observations:
        masks = group.masks.to(mass)
        labels = mass.new_zeros((masks.shape[0], 4))
        if masks.shape[0] == 0 or group.ray_indices.numel() == 0:
            result[group.group_id] = labels
            continue
        ray_ids = group.ray_indices
        view = torch.unique(scene.rays.view_index[ray_ids])
        if view.numel() != 1:
            raise ValueError("a training observation must belong to one view")
        local = mass[ray_ids]
        known_foreground = masks @ local[:, 1:]
        labelled_mask_mass = masks @ local.sum(-1)
        full_view_mass = mass[scene.rays.view_index == view[0], 1:].sum(0)
        for index in range(masks.shape[0]):
            if labelled_mask_mass[index] <= 1e-8:
                continue
            if count == 0:
                labels[index, 3] = 1.
                continue
            shares = known_foreground[index] / labelled_mask_mass[index]
            dominant = int(shares.argmax())
            if shares[dominant] >= purity:
                coverage = known_foreground[index, dominant] / full_view_mass[dominant].clamp_min(1e-8)
                labels[index, 0 if coverage >= whole_coverage else 1] = 1.
            elif (shares >= min_second_fraction).sum() >= 2 and shares.sum() >= purity:
                labels[index, 2] = 1.
            else:
                labels[index, 3] = 1.
        result[group.group_id] = labels
    result.update({key: value.to(mass) for key, value in targets.role_labels.items()})
    return result


derive_role_labels = infer_training_role_labels


def fit_role_priors(model: ObservationRoleModel,
                    scenes_and_targets: Sequence[tuple[SceneInput, SceneTargets]], *,
                    steps: int = 50, learning_rate: float = 1e-3) -> list[float]:
    """Optional explicit training helper; evaluate never fits its own priors."""
    if bool(model.calibration_frozen):
        raise RuntimeError("role calibration has been frozen")
    if not scenes_and_targets or steps < 1:
        raise ValueError("role fitting needs training examples and positive steps")
    optimizer = torch.optim.Adam(model.role_head.parameters(), lr=learning_rate)
    history = []
    for _ in range(steps):
        optimizer.zero_grad()
        loss = torch.stack([model.role_supervision_loss(scene, targets)
                            for scene, targets in scenes_and_targets]).mean()
        loss.backward()
        optimizer.step()
        history.append(float(loss.detach()))
    return history
