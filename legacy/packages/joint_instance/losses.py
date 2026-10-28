"""Training-only set supervision and observed structural counterexamples.

No function in this module is called by inference. Ground-truth membership and
classes enter the criterion only, after the label-free model forward pass.
Structural negatives are made from training annotations and physical ray
contributions, never from evaluation cases or a category's typical dimensions.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Iterator

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .types import InstanceState, SceneInput, SceneTargets


@dataclass
class LossConfig:
    assignment_weight: float = 1.0
    dice_weight: float = 1.0
    existence_weight: float = 0.25
    class_weight: float = 0.25
    observation_weight: float = 1.0
    role_weight: float = 0.25
    structure_weight: float = 0.25
    region_compactness_weight: float = 0.02
    region_entropy_weight: float = 0.005
    match_dice_weight: float = 1.0
    match_class_weight: float = 0.25
    structure_margin: float = 0.2
    corruption_fraction: float = 0.25
    max_structure_instances: int = 8
    min_visible_contribution: float = 1e-6
    auto_role_labels: bool = True
    point_chunk_size: int = 8192
    eps: float = 1e-6


@dataclass
class SetMatch:
    """Zero-based foreground slots paired with original positive GT IDs."""

    slots: Tensor
    instance_ids: Tensor


def linear_sum_assignment(cost: Tensor) -> tuple[Tensor, Tensor]:
    """Exact rectangular Hungarian assignment without a SciPy dependency.

    Matching is deliberately detached. The selected prediction probabilities
    remain differentiable in the losses calculated after matching.
    """
    if cost.ndim != 2:
        raise ValueError("assignment cost must be a matrix")
    device = cost.device
    rows, cols = cost.shape
    if rows == 0 or cols == 0:
        empty = torch.empty(0, dtype=torch.long, device=device)
        return empty, empty
    if not torch.isfinite(cost).all():
        raise ValueError("assignment cost contains non-finite values")
    transposed = rows > cols
    matrix = cost.detach().double().cpu()
    if transposed:
        matrix = matrix.T
    a = matrix.tolist()
    n, m = matrix.shape
    u, v = [0.0] * (n + 1), [0.0] * (m + 1)
    p, way = [0] * (m + 1), [0] * (m + 1)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minimum = [float("inf")] * (m + 1)
        used = [False] * (m + 1)
        while True:
            used[j0] = True
            i0, delta, j1 = p[j0], float("inf"), 0
            for j in range(1, m + 1):
                if not used[j]:
                    current = a[i0 - 1][j - 1] - u[i0] - v[j]
                    if current < minimum[j]:
                        minimum[j], way[j] = current, j0
                    if minimum[j] < delta:
                        delta, j1 = minimum[j], j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minimum[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    pairs = sorted((p[j] - 1, j - 1) for j in range(1, m + 1) if p[j])
    first = torch.tensor([a for a, _ in pairs], device=device, dtype=torch.long)
    second = torch.tensor([b for _, b in pairs], device=device, dtype=torch.long)
    return (second, first) if transposed else (first, second)


def _target_weights(targets: SceneTargets, reference: Tensor) -> Tensor:
    weights = (targets.instance_ids >= 0).to(reference)
    if targets.weights is not None:
        if targets.weights.shape != targets.instance_ids.shape:
            raise ValueError("target weights must have one entry per point")
        if not torch.isfinite(targets.weights).all() or (targets.weights < 0).any():
            raise ValueError("target weights must be finite and nonnegative")
        weights = weights * targets.weights.to(reference)
    return weights


def _check_targets(state: InstanceState, targets: SceneTargets) -> None:
    if state.assignment.ndim != 2 or targets.instance_ids.shape != state.assignment.shape[:1]:
        raise ValueError("assignment and target point domains differ")
    ids = targets.instance_ids
    if ids.dtype not in (torch.int32, torch.int64) or (ids < -1).any():
        raise ValueError("instance IDs must be integers: -1 ignore, 0 background, 1..J")
    if ids.numel() and int(ids.max()) > targets.instance_classes.numel():
        raise ValueError("positive instance ID has no instance_classes entry")
    if targets.instance_classes.ndim != 1:
        raise ValueError("instance_classes must be a vector")
    if ((targets.instance_classes < -1) |
            (targets.instance_classes >= state.class_logits.shape[-1])).any():
        raise ValueError("target class is outside the contiguous training vocabulary")
    k = state.assignment.shape[1] - 1
    if state.class_logits.shape[0] != k or state.existence_logits.numel() != k:
        raise ValueError("prediction heads disagree on the number of instance slots")


@torch.no_grad()
def hungarian_match(state: InstanceState, targets: SceneTargets,
                    config: LossConfig | None = None) -> SetMatch:
    """Match all supervised instances; unknown classes still receive a slot."""
    config = config or LossConfig()
    _check_targets(state, targets)
    weights = _target_weights(targets, state.assignment)
    ids = torch.unique(targets.instance_ids[(targets.instance_ids > 0) & (weights > 0)])
    k = state.assignment.shape[1] - 1
    if ids.numel() > k:
        raise ValueError(f"{ids.numel()} supervised instances exceed {k} slots; increase model capacity")
    if config.point_chunk_size <= 0:
        raise ValueError("point_chunk_size must be positive")
    intersection = state.assignment.new_zeros(k, ids.numel())
    pred_mass = state.assignment.new_zeros(k)
    gt_mass = state.assignment.new_zeros(ids.numel())
    for start in range(0, len(weights), config.point_chunk_size):
        stop = start + config.point_chunk_size
        probabilities = state.assignment[start:stop, 1:]
        masks = (targets.instance_ids[start:stop, None] == ids[None, :]).to(probabilities)
        weighted_masks = masks * weights[start:stop, None]
        intersection += probabilities.T @ weighted_masks
        pred_mass += (probabilities * weights[start:stop, None]).sum(0)
        gt_mass += weighted_masks.sum(0)
    denominator = pred_mass[:, None] + gt_mass[None, :]
    cost = config.match_dice_weight * (1 - (2 * intersection + config.eps) / (denominator + config.eps))
    classes = targets.instance_classes[ids - 1].long()
    known = classes >= 0
    if known.any():
        class_cost = -state.class_logits.log_softmax(-1)[:, classes[known]]
        cost[:, known] = cost[:, known] + config.match_class_weight * class_cost
    slots, columns = linear_sum_assignment(cost)
    return SetMatch(slots, ids[columns])


def gaussian_visibility(scene: SceneInput) -> Tensor:
    """Accumulated actual T*alpha support; absent contributors stay unknown."""
    result = scene.xyz.new_zeros(scene.xyz.shape[0])
    if scene.rays.weight.numel():
        result.index_add_(0, scene.rays.gaussian_index.long(), scene.rays.weight.to(result))
    return result


@dataclass
class StructuralCounterexample:
    """A sparse object-local corruption; ``slot`` retains its model identity.

    ``point_indices`` maps the local rows to original Gaussians. Assignment
    columns are background, the target object, and (only for splits) its second
    fragment. Other scene objects are irrelevant to this object's structure
    score and are deliberately not copied into every counterexample.
    """

    instance_id: int
    slot: int
    kind: str
    point_indices: Tensor
    assignment: Tensor
    changed_points: Tensor
    comparison_slots: tuple[int, ...]
    neighbour_instance_id: int | None = None
    same_class_neighbour: bool = False
    removed_points: Tensor | None = None
    added_points: Tensor | None = None
    source: str = "training_instance_annotations_and_observed_ray_contributions"


def ground_truth_assignment(state: InstanceState, targets: SceneTargets, match: SetMatch) -> Tensor:
    """Hard set targets for the structure branch only, never inference inputs."""
    result = torch.zeros_like(state.assignment)
    result[:, 0] = 1
    for slot, instance_id in zip(match.slots.tolist(), match.instance_ids.tolist()):
        selected = targets.instance_ids == instance_id
        result[selected, 0] = 0
        result[selected, slot + 1] = 1
    return result


def structural_counterexamples(scene: SceneInput, targets: SceneTargets,
                               state: InstanceState, match: SetMatch,
                               config: LossConfig | None = None,
                               instance_ids: Tensor | None = None) -> Iterator[StructuralCounterexample]:
    """Delete visible regions, attach neighbours, split, and swap equal counts.

    All modifications are restricted to positively labelled, actually observed
    points. In particular, an occluded/unobserved GT region is never deleted to
    manufacture a negative. Equal-count boundary swaps counter a simple size or
    mass shortcut; same-class neighbours are explicitly included when available.
    These examples do not prescribe a part count or named category template.
    """
    config = config or LossConfig()
    if not 0 < config.corruption_fraction < 1:
        raise ValueError("corruption_fraction must be strictly between zero and one")
    visible = gaussian_visibility(scene) > config.min_visible_contribution
    visible = visible & (_target_weights(targets, state.assignment) > 0)
    slots = dict(zip(match.instance_ids.tolist(), match.slots.tolist()))
    all_ids = list(slots)
    selected_ids = all_ids if instance_ids is None else instance_ids.tolist()
    centroids = {i: scene.xyz[targets.instance_ids == i].mean(0) for i in all_ids}
    visible_indices = {i: torch.where((targets.instance_ids == i) & visible)[0] for i in all_ids}
    for instance_id in selected_ids:
        slot = slots[instance_id]
        members = torch.where(targets.instance_ids == instance_id)[0]
        indices = visible_indices[instance_id]
        if indices.numel() < 2:
            continue
        coords = scene.xyz[indices]
        axis = int((coords.amax(0) - coords.amin(0)).argmax())
        count = max(1, min(indices.numel() - 1, round(indices.numel() * config.corruption_fraction)))
        removed = indices[torch.argsort(coords[:, axis], stable=True)[-count:]]
        local_removed = torch.searchsorted(members, removed)
        deleted = state.assignment.new_zeros(members.numel(), 2)
        deleted[:, 1] = 1
        deleted[local_removed, 1], deleted[local_removed, 0] = 0, 1
        yield StructuralCounterexample(instance_id, slot, "visible_region_deletion", members, deleted,
                                        removed, (0,), removed_points=removed)
        split = state.assignment.new_zeros(members.numel(), 3)
        split[:, 1] = 1
        split[local_removed, 1], split[local_removed, 2] = 0, 1
        yield StructuralCounterexample(instance_id, slot, "visible_region_split", members, split,
                                        removed, (0, 1), removed_points=removed)
        others = [i for i in all_ids if i != instance_id and visible_indices[i].numel()]
        others.sort(key=lambda i: float((centroids[i] - centroids[instance_id]).square().sum().detach()))
        category = int(targets.instance_classes[instance_id - 1])
        same_class = [i for i in others if category >= 0 and int(targets.instance_classes[i - 1]) == category]
        neighbours = others[:1]
        if same_class and same_class[0] not in neighbours:
            neighbours.append(same_class[0])
        for neighbour in neighbours:
            candidates = visible_indices[neighbour]
            distance = (scene.xyz[candidates] - centroids[instance_id]).square().sum(-1)
            added = candidates[torch.argsort(distance, stable=True)[:count]]
            local_points = torch.cat((members, added))
            attached = state.assignment.new_zeros(local_points.numel(), 2)
            attached[:, 1] = 1
            same = category >= 0 and int(targets.instance_classes[neighbour - 1]) == category
            yield StructuralCounterexample(instance_id, slot, "neighbour_attachment", local_points, attached,
                                            added, (0,), neighbour, same, added_points=added)
            # Count is exactly matched, including when the neighbour is small.
            swapped_out = removed[:added.numel()]
            swapped = attached.clone()
            local_out = torch.searchsorted(members, swapped_out)
            swapped[local_out, 1], swapped[local_out, 0] = 0, 1
            changed = torch.cat((added, swapped_out))
            yield StructuralCounterexample(instance_id, slot, "equal_count_boundary_swap", local_points, swapped,
                                            changed, (0,), neighbour, same,
                                            removed_points=swapped_out, added_points=added)


def _conditional_regions(state: InstanceState, eps: float) -> Tensor:
    if state.regions.ndim != 3 or state.regions.shape[:2] != state.assignment[:, 1:].shape:
        raise ValueError("regions must have shape [points, slots, local_regions]")
    # Joint memberships may be tiny on a competing slot. Renormalize over its
    # own regions so the counterexample does not inherit predicted object size.
    total = state.regions.sum(-1, keepdim=True)
    tiny = torch.finfo(state.regions.dtype).tiny
    return torch.where(total > 0, state.regions / total.clamp_min(tiny),
                       torch.full_like(state.regions, 1 / state.regions.shape[-1]))


def region_regularization(scene: SceneInput, state: InstanceState,
                          eps: float = 1e-6, *, point_chunk_size: int = 8192) -> tuple[Tensor, Tensor]:
    """Spatial compactness and pointwise entropy, without equal-area targets.

    Observation likelihood supplies semantic boundaries across views. This weak
    regularizer discourages diffuse duplicate regions but does not force every
    region slot to be occupied or interpret missing geometry as a missing part.
    """
    if point_chunk_size <= 0:
        raise ValueError("point_chunk_size must be positive")
    if state.regions.ndim != 3 or state.regions.shape[:2] != state.assignment[:, 1:].shape:
        raise ValueError("regions must have shape [points, slots, local_regions]")
    visibility = gaussian_visibility(scene).detach()
    visibility = visibility / visibility.max().clamp_min(eps)
    mass = state.regions.new_zeros(state.regions.shape[1:])
    first = state.regions.new_zeros(*state.regions.shape[1:], scene.xyz.shape[1])
    second = torch.zeros_like(mass)
    weighted_entropy = state.regions.new_zeros(())

    def moments(region: Tensor, xyz: Tensor, visible: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        joint = region * visible[:, None, None]
        local_mass = joint.sum(0)
        local_first = torch.einsum("nkr,nd->krd", joint, xyz)
        local_second = torch.einsum("nkr,n->kr", joint, xyz.square().sum(-1))
        total = region.sum(-1, keepdim=True)
        conditional = torch.where(total > 0, region / total.clamp_min(torch.finfo(region.dtype).tiny),
                                  torch.full_like(region, 1 / region.shape[-1]))
        entropy = -(conditional * conditional.clamp_min(eps).log()).sum(-1)
        return local_mass, local_first, local_second, (entropy * joint.sum(-1)).sum()

    # Retain only sufficient statistics per chunk. In backward the joint,
    # conditional probabilities and logs are recomputed for one chunk, instead
    # of retaining several full-scene N*K*R tensors simultaneously.
    for start in range(0, len(scene.xyz), point_chunk_size):
        stop = start + point_chunk_size
        args = (state.regions[start:stop], scene.xyz[start:stop], visibility[start:stop])
        values = checkpoint(moments, *args, use_reentrant=False) if torch.is_grad_enabled() else moments(*args)
        mass = mass + values[0]
        first = first + values[1]
        second = second + values[2]
        weighted_entropy = weighted_entropy + values[3]
    centres = first / mass[..., None].clamp_min(eps)
    within = (second - mass * centres.square().sum(-1)).clamp_min(0).sum(-1)
    object_mass = mass.sum(-1)
    object_centre = first.sum(1) / object_mass[:, None].clamp_min(eps)
    object_second = second.sum(-1)
    total = (object_second - object_mass * object_centre.square().sum(-1)).clamp_min(0)
    valid = (object_mass > eps) & (total > eps)
    zero = state.assignment.sum() * 0
    compactness = (within[valid] / total[valid].clamp_min(eps)).mean() if valid.any() else zero
    entropy = weighted_entropy / object_mass.sum().clamp_min(eps)
    return compactness, entropy


class JointInstanceCriterion(nn.Module):
    """A complete differentiable training objective after a label-free forward."""

    def __init__(self, config: LossConfig | None = None):
        super().__init__()
        self.config = config or LossConfig()

    def _structure_loss(self, model: nn.Module, scene: SceneInput,
                        targets: SceneTargets, state: InstanceState,
                        match: SetMatch) -> tuple[Tensor, Tensor, Tensor]:
        config = self.config
        zero = state.assignment.sum() * 0
        if config.structure_weight == 0 or match.slots.numel() == 0:
            return zero, zero.detach(), zero.detach()
        if not hasattr(model, "structure_score"):
            raise TypeError("structure_weight requires model.structure_score")
        # Preserve the original scene's camera-normalized support and encoded
        # neighbourhood context when slicing points. Re-rendering a crop or
        # re-encoding it would introduce a second change in each counterfactual.
        visibility = state.diagnostics.get("gaussian_visibility")
        if visibility is None:
            from .structure import gaussian_visibility as structure_visibility
            visibility = structure_visibility(scene)
        point_features = state.diagnostics.get("_encoded_points")
        if point_features is None:
            if not hasattr(model, "encode_points"):
                raise TypeError("structural training requires cached point features or model.encode_points")
            point_features = model.encode_points(scene)
        empty = scene.rays.weight[:0]
        empty_indices = scene.rays.gaussian_index[:0]
        empty_rays = replace(scene.rays, ray_index=empty_indices, gaussian_index=empty_indices,
                             weight=empty, residual=empty, view_index=empty_indices)

        def score_subset(point_indices: Tensor, assignment: Tensor, slot: int, instance_id: int) -> Tensor:
            # Every score below receives encoded point_features explicitly.
            # Re-encoding raw features would also change the neighbourhood
            # context. Keep the local point axis but do not retain a DINO-width
            # feature copy for every positive/negative outside checkpoint.
            local_scene = replace(scene, xyz=scene.xyz[point_indices],
                                  features=scene.features.new_empty(point_indices.numel(), 0),
                                  rays=empty_rays, observations=[], ray_features=None)
            count = assignment.shape[1] - 1
            classes = state.class_logits.new_zeros(count, state.class_logits.shape[-1])
            category = int(targets.instance_classes[instance_id - 1])
            if category >= 0:
                classes[:, category] = 1
            local_visibility = visibility[point_indices]

            def compute(region_values: Tensor, encoded_points: Tensor) -> Tensor:
                region = region_values[point_indices, slot]
                total = region.sum(-1, keepdim=True)
                conditional = torch.where(total > 0, region / total.clamp_min(torch.finfo(region.dtype).tiny),
                                          torch.full_like(region, 1 / region.shape[-1]))
                regions = conditional[:, None, :] * assignment[:, 1:, None]
                local_state = InstanceState(
                    assignment, regions, state.class_logits[slot:slot + 1].expand(count, -1),
                    state.existence_logits[slot:slot + 1].expand(count),
                    state.object_features[slot:slot + 1].expand(count, -1),
                    state.region_features[slot:slot + 1].expand(count, -1, -1))
                return model.structure_score(local_scene, local_state, class_probs=classes,
                    visibility=local_visibility, point_features=encoded_points[point_indices])

            # Checkpoint the object-local score, retaining references to the one
            # shared N*K*R state rather than copies of its graph per corruption.
            if torch.is_grad_enabled():
                return checkpoint(compute, state.regions, point_features, use_reentrant=False)
            return compute(state.regions, point_features)

        selected_ids = match.instance_ids
        if config.max_structure_instances > 0 and selected_ids.numel() > config.max_structure_instances:
            selection = torch.randperm(selected_ids.numel(), device=selected_ids.device)[:config.max_structure_instances]
            selected_ids = selected_ids[selection]
        losses, violations, positive_scores = [], [], {}
        for example in structural_counterexamples(scene, targets, state, match, config, selected_ids):
            if example.instance_id not in positive_scores:
                members = torch.where(targets.instance_ids == example.instance_id)[0]
                assignment = state.assignment.new_zeros(members.numel(), 2)
                assignment[:, 1] = 1
                positive_scores[example.instance_id] = score_subset(members, assignment, example.slot,
                                                                    example.instance_id)[0]
            scores = score_subset(example.point_indices, example.assignment, example.slot, example.instance_id)
            # Averaging a split's two scores prevents a free advantage from
            # summing a different number of object energies.
            negative_score = scores[list(example.comparison_slots)].mean()
            difference = positive_scores[example.instance_id] - negative_score
            losses.append(F.softplus(config.structure_margin - difference))
            violations.append((difference.detach() < config.structure_margin).to(zero))
        if not losses:
            return zero, zero.detach(), zero.detach()
        return torch.stack(losses).mean(), zero.new_tensor(len(losses)), torch.stack(violations).mean()

    def forward(self, model: nn.Module, scene: SceneInput, targets: SceneTargets,
                state: InstanceState) -> dict[str, Tensor]:
        config = self.config
        match = hungarian_match(state, targets, config)
        weights = _target_weights(targets, state.assignment)
        zero = state.assignment.sum() * 0
        expected = torch.zeros_like(targets.instance_ids, dtype=torch.long)
        for slot, instance_id in zip(match.slots.tolist(), match.instance_ids.tolist()):
            expected[targets.instance_ids == instance_id] = slot + 1
        # Keep supervision alive for weak but representable target slots. The
        # smoothing epsilon belongs to Dice, not a floor that stops CE gradients.
        selected_probability = state.assignment.gather(1, expected[:, None]).squeeze(1)
        selected_probability = selected_probability.clamp_min(torch.finfo(selected_probability.dtype).tiny)
        assignment = -(selected_probability.log() * weights).sum() / weights.sum().clamp_min(config.eps)
        if match.slots.numel():
            intersection = state.assignment.new_zeros(match.slots.numel())
            denominator = torch.zeros_like(intersection)

            def dice_moments(probabilities: Tensor, ids: Tensor, point_weights: Tensor) -> tuple[Tensor, Tensor]:
                gt = (ids[:, None] == match.instance_ids[None]).to(probabilities)
                pred = probabilities[:, match.slots + 1].clamp_min(config.eps)
                return (pred * gt * point_weights[:, None]).sum(0), ((pred + gt) * point_weights[:, None]).sum(0)

            for start in range(0, len(weights), config.point_chunk_size):
                stop = start + config.point_chunk_size
                args = (state.assignment[start:stop], targets.instance_ids[start:stop], weights[start:stop])
                values = checkpoint(dice_moments, *args, use_reentrant=False) if torch.is_grad_enabled() else dice_moments(*args)
                intersection = intersection + values[0]
                denominator = denominator + values[1]
            dice = (1 - (2 * intersection + config.eps) / (denominator + config.eps)).mean()
        else:
            dice = zero
        existence_target = torch.zeros_like(state.existence_logits)
        existence_target.reshape(-1)[match.slots] = 1
        existence = F.binary_cross_entropy_with_logits(state.existence_logits, existence_target) if state.existence_logits.numel() and (weights > 0).any() else zero
        classes = targets.instance_classes[match.instance_ids - 1].long()
        known = classes >= 0
        classification = F.cross_entropy(state.class_logits[match.slots[known]], classes[known]) if known.any() else zero
        observation = state.diagnostics.get("observation_loss", zero)
        if not isinstance(observation, Tensor):
            raise TypeError("observation_loss must retain its computation graph")
        role = zero
        observation_model = getattr(model, "observation_model", None)
        if config.role_weight and scene.observations:
            labels = dict(targets.role_labels)
            if config.auto_role_labels:
                from .observations import infer_training_role_labels
                derive = getattr(observation_model, "infer_training_role_labels", infer_training_role_labels)
                labels = {**derive(scene, targets), **labels}
            if labels:
                if observation_model is None or not hasattr(observation_model, "role_supervision_loss"):
                    raise TypeError("role supervision requires model.observation_model.role_supervision_loss")
                role = observation_model.role_supervision_loss(scene, labels)
        structural, examples, violation_rate = self._structure_loss(model, scene, targets, state, match)
        if config.region_compactness_weight or config.region_entropy_weight:
            compactness, entropy = region_regularization(scene, state, config.eps,
                                                         point_chunk_size=config.point_chunk_size)
        else:
            compactness, entropy = zero, zero
        values = dict(assignment=assignment, dice=dice, existence=existence,
                      classification=classification, observation=observation, role=role,
                      structure=structural, region_compactness=compactness,
                      region_entropy=entropy)
        coefficient = dict(assignment=config.assignment_weight, dice=config.dice_weight,
                           existence=config.existence_weight, classification=config.class_weight,
                           observation=config.observation_weight, role=config.role_weight,
                           structure=config.structure_weight,
                           region_compactness=config.region_compactness_weight,
                           region_entropy=config.region_entropy_weight)
        values["total"] = sum((coefficient[key] * value for key, value in values.items()), zero)
        values.update(matched_instances=zero.new_tensor(match.slots.numel()),
                      unknown_class_instances=(classes < 0).sum().to(zero),
                      structural_examples=examples, structural_violation_rate=violation_rate)
        return values


def criterion(model: nn.Module, scene: SceneInput, targets: SceneTargets,
              state: InstanceState, config: LossConfig | None = None) -> dict[str, Tensor]:
    """Functional entry point for small training loops."""
    return JointInstanceCriterion(config)(model, scene, targets, state)
