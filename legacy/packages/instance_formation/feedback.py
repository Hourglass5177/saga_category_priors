"""Visibility-aware member updates from actual GenIA rendering evidence.

The fitted inner solver supplies detached renderings; candidate mixture weights,
this feedback adapter and the caller's query/member network remain trainable.
Unknown observations cannot supply negative evidence. Query IDs keep their order
throughout the three outer iterations.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .genia_adapter import GenIABackend, RenderEvidence, exclusive_member_probabilities


@dataclass
class FeedbackUpdate:
    member_logits: Tensor                # Q,V,H,W, same identity order
    exclusive_probabilities: Tensor      # (unknown,Q),V,H,W
    query_feedback: Tensor               # Q,D, injected by the real decoder
    visible_weight: Tensor               # Q,V,H,W
    positive_evidence: Tensor             # Q,V,H,W
    negative_evidence: Tensor             # Q,V,H,W
    statistics: Tensor                   # Q,8

    @property
    def logits(self) -> Tensor:
        return self.member_logits


class VisibilityAwareFeedback(nn.Module):
    """Learnable evidence strength plus a query residual for the next decoder pass.

    The explicit observation weights denote where a rendered hypothesis is
    testable. Nearer observed or fitted geometry suppresses negative supervision
    behind it. Neither a missing render nor an unseen pixel means empty space.
    """

    def __init__(self, *, query_dim: int = 768, hidden_dim: int = 128,
                 photo_scale: float = .15, depth_scale: float = .10,
                 depth_margin: float = .02, occlusion_alpha: float = .5):
        super().__init__()
        if min(query_dim, hidden_dim, photo_scale, depth_scale) <= 0:
            raise ValueError("Dimensions and residual scales must be positive")
        if depth_margin < 0 or not 0 < occlusion_alpha <= 1:
            raise ValueError("Invalid visibility parameters")
        self.query_dim, self.depth_margin = query_dim, depth_margin
        self.occlusion_alpha = occlusion_alpha
        self.log_photo_scale = nn.Parameter(torch.tensor(photo_scale).log())
        self.log_depth_scale = nn.Parameter(torch.tensor(depth_scale).log())
        self.positive_strength = nn.Parameter(torch.tensor(0.))
        self.negative_strength = nn.Parameter(torch.tensor(0.))
        self.query_gate = nn.Parameter(torch.tensor(-2.))
        self.query_adapter = nn.Sequential(nn.Linear(8, hidden_dim), nn.GELU(),
                                           nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, query_dim))

    def forward(self, member_logits: Tensor, evidence: RenderEvidence, *,
                unknown_logits: Tensor | None = None) -> FeedbackUpdate:
        if member_logits.ndim != 4 or not len(member_logits):
            raise ValueError("Member logits must be nonempty Q x V x H x W")
        if len(evidence.object_ids) != len(member_logits):
            raise ValueError("Rendering evidence must preserve the query axis")
        for name in ("alpha", "depth", "observation_weight", "photometric_error", "depth_error"):
            if getattr(evidence, name).shape != member_logits.shape:
                raise ValueError(f"{name} does not align with Q x V x H x W")
        alpha = evidence.alpha.to(member_logits).clamp(0, 1)
        depth = evidence.depth.to(member_logits)
        weight = evidence.observation_weight.to(member_logits).clamp(0, 1)
        photo_error = evidence.photometric_error.to(member_logits).clamp_min(0)
        depth_error = evidence.depth_error.to(member_logits).clamp_min(0)
        photo_scale = self.log_photo_scale.exp().clamp_min(1e-4)
        depth_scale = self.log_depth_scale.exp().clamp_min(1e-4)
        quality = torch.exp(-photo_error / photo_scale - depth_error / depth_scale)
        # Visibility decisions are geometric evidence, not a gradient path that
        # can improve the loss by moving an occluder instead of fixing membership.
        opaque = (alpha.detach() >= self.occlusion_alpha) & (weight.detach() > 0) & (depth.detach() > 0)
        front_depth = torch.where(opaque, depth.detach(), torch.inf).amin(0, keepdim=True)
        behind = (depth.detach() > front_depth + self.depth_margin) & (alpha.detach() > 1e-4)
        visible = weight * (~behind)
        positive = visible * alpha * quality
        member_probability = exclusive_member_probabilities(member_logits, unknown_logits)
        negative = visible * ((1 - alpha) * member_probability + alpha * (1 - quality))
        delta = F.softplus(self.positive_strength) * positive - F.softplus(self.negative_strength) * negative
        updated = member_logits + delta
        if unknown_logits is None:
            unknown_logits = torch.zeros_like(member_logits[:1])
        elif unknown_logits.shape == member_logits.shape[1:]:
            unknown_logits = unknown_logits.unsqueeze(0)
        if unknown_logits.shape != member_logits[:1].shape:
            raise ValueError("Unknown logits must be V x H x W or 1 x V x H x W")
        exclusive = torch.cat((unknown_logits.to(updated), updated), 0).softmax(0)
        reduce = (1, 2, 3)
        total = visible.sum(reduce).clamp_min(1)
        average = lambda values: (values * visible).sum(reduce) / total
        statistics = torch.stack((average(alpha), positive.sum(reduce) / total,
                                  negative.sum(reduce) / total, average(photo_error),
                                  average(depth_error), visible.mean(reduce),
                                  average(member_probability), average(delta)), -1)
        has_observation = (visible.sum(reduce) > 0).to(member_logits.dtype).unsqueeze(-1)
        query_feedback = self.query_gate.sigmoid() * self.query_adapter(statistics) * has_observation
        return FeedbackUpdate(updated, exclusive, query_feedback, visible, positive, negative, statistics)


@dataclass
class FeedbackRound:
    iteration: int
    input_member_logits: Tensor
    evidence: RenderEvidence
    update: FeedbackUpdate


@dataclass
class FeedbackLoopResult:
    member_logits: Tensor
    exclusive_probabilities: Tensor
    object_ids: tuple[int, ...]
    rounds: list[FeedbackRound] = field(default_factory=list)
    callback_state: Any = None


class ThreeRoundFeedbackLoop:
    """Execute query/member -> GenIA -> rendering -> member/query feedback.

    ``member_callback(iteration, update, evidence)`` reruns the caller's real
    query decoder. It returns Q,V,H,W logits or a mapping with ``member_logits``
    and optionally refreshed ``candidates`` plus caller-owned state. Without a
    callback the calibrated rendering update itself becomes the next member field.
    ``candidate_callback(iteration, logits, previous_update)`` can independently
    refresh the K-candidate retrieval before each fit.
    """

    def __init__(self, backend: GenIABackend, feedback: VisibilityAwareFeedback,
                 *, num_rounds: int = 3):
        if num_rounds < 1:
            raise ValueError("At least one outer iteration is required")
        self.backend, self.feedback, self.num_rounds = backend, feedback, num_rounds

    def run(self, views, member_logits: Tensor, candidates: Mapping[str, Any] | None = None,
            *, object_ids=None, unknown_logits: Tensor | None = None,
            member_callback: Callable | None = None,
            candidate_callback: Callable | None = None) -> FeedbackLoopResult:
        if member_logits.ndim != 4 or not len(member_logits):
            raise ValueError("Member logits must be nonempty Q x V x H x W")
        object_ids = tuple(range(len(member_logits))) if object_ids is None else tuple(object_ids)
        if len(object_ids) != len(member_logits) or len(set(object_ids)) != len(object_ids):
            raise ValueError("Object/query IDs must be unique and match Q")
        expected_shape = member_logits.shape
        records, previous_update, callback_state = [], None, None
        for iteration in range(self.num_rounds):
            if candidate_callback is not None:
                candidates = candidate_callback(iteration, member_logits, previous_update)
            before = member_logits
            evidence = self.backend.fit_objects(views, before, candidates,
                                                 object_ids=object_ids, iteration=iteration)
            if tuple(evidence.object_ids) != object_ids:
                raise ValueError("Backend reordered object/query IDs")
            update = self.feedback(before, evidence, unknown_logits=unknown_logits)
            member_logits = update.member_logits
            if member_callback is not None:
                callback_state = member_callback(iteration, update, evidence)
                if isinstance(callback_state, Mapping):
                    member_logits = callback_state["member_logits"]
                    candidates = callback_state.get("candidates", candidates)
                else:
                    member_logits = callback_state
                if not isinstance(member_logits, Tensor) or member_logits.shape != expected_shape:
                    raise ValueError("Member callback must preserve Q,V,H,W and query identity")
            records.append(FeedbackRound(iteration, before, evidence, update))
            previous_update = update
        unknown = torch.zeros_like(member_logits[:1]) if unknown_logits is None else unknown_logits.to(member_logits)
        if unknown.ndim == 3:
            unknown = unknown.unsqueeze(0)
        exclusive = torch.cat((unknown, member_logits), 0).softmax(0)
        return FeedbackLoopResult(member_logits, exclusive, object_ids, records, callback_state)
