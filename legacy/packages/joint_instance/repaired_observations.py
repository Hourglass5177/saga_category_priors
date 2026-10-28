"""Image-only quality and detached, spatial mask-to-membership feedback.

The legacy four-role likelihood remains in observations.py. This branch never
uses the current segmentation error to predict noise, and does not enumerate
empty object hypotheses in the quality classifier's normalization.
"""
from __future__ import annotations

from itertools import combinations
from dataclasses import replace
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .full_image import FullImageCache
from .observations import _DetachedParentRegions
from .rendering import project_memberships
from .types import ObservationResult

ROLES = ("whole", "part", "merged", "noise", "background")


def views(scene):
    # In-memory statistics are useful for small numerical counterexamples.
    if "_full_image_statistics" in scene.metadata:
        yield from scene.metadata["_full_image_statistics"]
        return
    cache = FullImageCache(scene.metadata["full_image_cache"])
    for v in scene.metadata["full_image_views"]:
        yield cache.view(v)


def tensor(array, like):
    return torch.as_tensor(np.array(array, copy=True), device=like.device, dtype=like.dtype)


def unique_groups(scene, view):
    """Identical prompts and alternatives have one vote, even under new IDs."""
    seen = set()
    for group in scene.observations:
        rows = view["group_rows"].get(group.group_id)
        if rows is None:
            continue
        unique = tuple(sorted(set(rows)))
        if unique in seen:
            continue
        seen.add(unique)
        yield group, rows, unique


def responsibilities(overlap, existence):
    """Zero-support identities get zero weight unless every identity is empty."""
    overlap = overlap.detach().clamp_min(0)
    total = overlap.sum(-1, keepdim=True)
    fallback = existence.detach().sigmoid()
    fallback = fallback / fallback.sum().clamp_min(torch.finfo(fallback.dtype).tiny)
    # With completely underflowed existence, keep a finite recruitment route.
    fallback = torch.where(fallback.sum() > 0, fallback, torch.ones_like(fallback) / len(fallback))
    return torch.where(total > 0, overlap / torch.where(total > 0, total, torch.ones_like(total)), fallback)


def spatial_messages(coverage, mass, roles, responsibility, weights):
    """Signed evidence normalized only over evidence visible at each point.

Noise attenuates the numerator and is not divided out. Whole exterior evidence
is identity-specific; part and merged masks only recruit parent members.
"""
    roles, responsibility, weights = roles.detach(), responsibility.detach(), weights.detach()
    positive = (roles[:, :3].sum(-1) * weights)[:, None] * responsibility
    negative = (roles[:, 0] * weights)[:, None] * responsibility
    outside = (mass[:, None] - coverage).clamp_min(0)
    object_message = coverage @ positive - outside @ negative
    background_message = coverage @ (roles[:, 4] * weights)
    non_noise = (1 - roles[:, 3]).clamp_min(1e-8)
    denominator = coverage @ weights + outside @ (weights * roles[:, 0] / non_noise)
    return torch.cat((background_message[:, None], object_message), -1), denominator


def project_exterior_children(rays, regions, assignment):
    """Exactly the same exterior operator, only on contributing Gaussians.

The sampled loss rays see roughly 10% of the scene. Applying the operator to
all N*K*R entries needlessly materializes a second full-scene region tensor.
Gather-before-operation preserves all edges, sums and derivatives.
"""
    visible, inverse = torch.unique(rays.gaussian_index, sorted=True, return_inverse=True)
    sparse_rays = replace(rays, gaussian_index=inverse)
    selected = _DetachedParentRegions.apply(regions[visible], assignment[visible, 1:, None].detach())
    return project_memberships(sparse_rays, selected.flatten(1)).reshape(-1, *regions.shape[1:])


@torch.no_grad()
def infer_role_labels(scene, targets):
    """Training GT only: full-image visible mass; ignored labels stay unknown."""
    result = {}
    for view in views(scene):
        ids = torch.as_tensor(np.array(view["indices"], copy=True), device=targets.instance_ids.device).long()
        truth = targets.instance_ids[ids]
        count = len(targets.instance_classes) + 1
        totals = torch.zeros(count, device=truth.device)
        overlap = torch.zeros(len(view["role_features"]), count, device=truth.device)
        for first in range(0, len(ids), 8192):
            sl = slice(first, first + 8192)
            known = F.one_hot(truth[sl].clamp_min(0), count).float() * (truth[sl] >= 0)[:, None]
            mass = tensor(view["mass"][sl], known)
            coverage = tensor(view["coverage"][sl], known)
            totals += (mass[:, None] * known).sum(0)
            overlap += coverage.T @ known
        labels = overlap.new_zeros(len(overlap), 5)
        labelled = overlap.sum(-1)
        for i in range(len(overlap)):
            if labelled[i] <= 1e-8:
                continue
            shares = overlap[i] / labelled[i]
            if shares[0] >= .8:
                labels[i, 4] = 1
            elif count > 1 and shares[1:].max() >= .8:
                dominant = int(shares[1:].argmax()) + 1
                labels[i, 0 if overlap[i, dominant] / totals[dominant].clamp_min(1e-8) >= .8 else 1] = 1
            elif count > 1 and (shares[1:] >= .15).sum() >= 2 and shares[1:].sum() >= .8:
                labels[i, 2] = 1
            else:
                labels[i, 3] = 1
        for group, rows, _ in unique_groups(scene, view):
            result[group.group_id] = labels[rows]
    return result


class RepairedObservationModel(nn.Module):
    def __init__(self, feature_dim=776, hidden_dim=32):
        super().__init__()
        self.feature_dim = feature_dim
        self.role_head = nn.Sequential(nn.Linear(feature_dim, hidden_dim), nn.Tanh(), nn.Linear(hidden_dim, 5))
        nn.init.zeros_(self.role_head[-1].weight)
        nn.init.zeros_(self.role_head[-1].bias)
        self.register_buffer("role_counts", torch.zeros(5))
        self.disable_messages = False

    @torch.no_grad()
    def initialize_frequencies(self, counts):
        counts = counts.to(self.role_counts)
        if counts.shape != (5,) or counts.sum() <= 0 or (counts < 0).any():
            raise ValueError("Five training role frequencies required")
        self.role_counts.copy_(counts)
        self.role_head[-1].bias.copy_(((counts + 1) / (counts.sum() + 5)).log())

    def freeze_calibration(self, *, freeze_classifier=True):
        if freeze_classifier:
            self.role_head.requires_grad_(False)
        return self

    infer_training_role_labels = staticmethod(infer_role_labels)

    def role_supervision_loss(self, scene, labels):
        losses, weights = [], []
        for view in views(scene):
            features = tensor(view["role_features"], self.role_counts).detach()
            target_sum = features.new_zeros(len(features), 5)
            count = features.new_zeros(len(features))
            vote = features.new_zeros(len(features))
            for group, rows, unique in unique_groups(scene, view):
                if group.group_id not in labels:
                    continue
                target = labels[group.group_id].to(features)
                if target.shape != (len(rows), 5):
                    raise ValueError("Repaired role supervision requires [A,5]")
                for row in unique:
                    target_sum[row] += target[[j for j, r in enumerate(rows) if r == row]].mean(0)
                    count[row] += 1
                    vote[row] = max(float(vote[row]), 1 / len(unique))
            target = target_sum / count.clamp_min(1)[:, None]
            valid = target.sum(-1) > 0
            if valid.any():
                target = target[valid] / target[valid].sum(-1, keepdim=True)
                losses.append((-(target * self.role_head(features[valid]).log_softmax(-1)).sum(-1) * vote[valid]).sum())
                weights.append(vote[valid].sum())
        return sum(losses) / sum(weights) if losses else self.role_head[-1].weight.sum() * 0

    @staticmethod
    def _mask_loss(objects, children, exterior_children, background, mask, resp, region_resp, role, residual=None):
        """Same proper latent subsets; detached exterior parent as in legacy."""
        eps = 1e-6
        log = lambda p: p.clamp(eps, 1-eps).log()
        residual = torch.zeros_like(mask) if residual is None else residual
        whole_probability = objects + .5 * residual[:, None]
        whole = -(mask[:, None] * log(whole_probability) + (1-mask[:, None]) * log(1-whole_probability)).mean(0) @ resp
        part_inside = torch.einsum("pkr,sr->pks", children, region_resp[0])
        part_outside = torch.einsum("pkr,sr->pks", exterior_children, region_resp[0])
        part_inside = part_inside + .5 * residual[:, None, None]
        part_outside = part_outside + .5 * residual[:, None, None]
        per_part = -(mask[:, None, None] * log(part_inside) +
                     (1-mask[:, None, None]) * log(1-part_outside)).mean(0)
        part = (per_part * region_resp[1]).sum()
        # A merged observation supports a union of existing identities. It has
        # no operator that joins identities or asks one slot to own that union.
        support = (resp > 0).to(objects)
        union = (objects @ support + .5 * residual).clamp_max(1)
        merged = -(mask * log(union) + (1-mask) * log(1-union)).mean()
        bg = -(mask * log(background + .5 * residual)).sum() / mask.sum().clamp_min(1)
        return role[0]*whole + role[1]*part + role[2]*merged + role[4]*bg

    def evaluate(self, scene, state):
        assignment = state.assignment
        n, k1 = assignment.shape
        k, r = k1 - 1, state.regions.shape[-1]
        message = assignment.new_zeros(n, k1)
        denominator = assignment.new_zeros(n)
        roles_by_group, alternatives_by_group = {}, {}
        losses, loss_weights, unexplained = [], [], []
        projected = project_memberships(scene.rays, assignment)
        children = project_memberships(scene.rays, state.regions.flatten(1)).reshape(-1, k, r)
        exterior_children = project_exterior_children(scene.rays, state.regions, assignment)
        subsets = [s for size in range(1, max(2, r)) for s in combinations(range(r), size)]
        incidence = assignment.new_zeros(len(subsets), r)
        for i, subset in enumerate(subsets):
            incidence[i, list(subset)] = 1
        for view in views(scene):
            features = tensor(view["role_features"], self.role_counts)
            # Role supervision alone owns this head's gradients.
            roles = self.role_head(features.detach()).softmax(-1).detach()
            groups = list(unique_groups(scene, view))
            weights = assignment.new_zeros(len(features))
            representatives = {}
            for group, rows, unique in groups:
                for row in unique:
                    weights[row] = max(float(weights[row]), 1 / len(unique))
                    representatives.setdefault(row, (group, rows.index(row)))
                alternatives_by_group[group.group_id] = roles[rows]
                roles_by_group[group.group_id] = roles[list(unique)].mean(0)
            ids = torch.as_tensor(np.array(view["indices"], copy=True), device=assignment.device).long()
            overlap = assignment.new_zeros(len(features), k)
            region_overlap = assignment.new_zeros(len(features), k*r)
            mask_mass = assignment.new_zeros(len(features))
            with torch.no_grad():
                for first in range(0, len(ids), 8192):
                    sl = slice(first, first+8192)
                    coverage = tensor(view["coverage"][sl], assignment)
                    overlap += coverage.T @ assignment[ids[sl], 1:]
                    region_overlap += coverage.T @ state.regions[ids[sl]].flatten(1)
                    mask_mass += coverage.sum(0)
                resp = responsibilities(overlap, state.existence_logits)
                sub_overlap = torch.einsum("mkr,sr->mks", region_overlap.reshape(-1, k, r), incidence)
                sub_resp = sub_overlap / sub_overlap.sum(-1, keepdim=True).clamp_min(1e-20)
                sub_resp = torch.where(sub_overlap.sum(-1, keepdim=True) > 0, sub_resp,
                                       torch.full_like(sub_resp, 1 / len(subsets))) * resp[..., None]
                for first in range(0, len(ids), 8192):
                    sl = slice(first, first+8192)
                    local, norm = spatial_messages(tensor(view["coverage"][sl], assignment),
                        tensor(view["mass"][sl], assignment), roles, resp, weights)
                    message.index_add_(0, ids[sl], local)
                    denominator.index_add_(0, ids[sl], norm)
                unexplained.append(((1-overlap.sum(-1)/mask_mass.clamp_min(1e-8)).clamp(0, 1)
                                    * roles[:, :3].sum(-1) * weights).sum() / weights.sum().clamp_min(1))
            for row, (group, alternative) in representatives.items():
                ray = group.ray_indices
                mask = group.masks[alternative]
                if not mask.any():
                    continue  # Missing on sampled loss rays is not negative evidence.
                # Gather inside recomputation: otherwise each of ~1500 masks
                # saves its own identical view-sized child tensors for backward.
                args = (projected, children, exterior_children, ray, mask, resp[row],
                        (incidence, sub_resp[row]), roles[row], scene.rays.residual)
                value = checkpoint(self._ray_loss, *args, use_reentrant=False) if torch.is_grad_enabled() else self._ray_loss(*args)
                losses.append(value * weights[row]); loss_weights.append(weights[row])
        message = message / denominator.clamp_min(1e-8)[:, None]
        if self.disable_messages:
            message.zero_()
        zero = assignment.sum() * 0
        loss = sum(losses) / sum(loss_weights) if losses else zero
        return ObservationResult(loss, assignment.new_zeros(k, 2), assignment.new_zeros(k, r, 2), roles_by_group,
            dict(groups=len(roles_by_group), alternative_role_posteriors=alternatives_by_group,
                 point_messages=message.detach(), unexplained_valid_observations=torch.stack(unexplained).mean() if unexplained else zero.detach(),
                 message_covered_fraction=(denominator > 0).float().mean(), roles=ROLES))

    def _ray_loss(self, projected, children, exterior, ray, mask, resp, region_resp, roles, residual):
        return self._mask_loss(projected[ray, 1:], children[ray], exterior[ray], projected[ray, 0],
                               mask, resp, region_resp, roles, residual[ray])
