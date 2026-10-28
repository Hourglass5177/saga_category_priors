"""Learnable category/shape conditioning inside the pretrained query decoder.

Only this adapter is newly initialized. Its shape candidates are frozen real
SAM3D encodings supplied through ShapeBank; no pretrained status is implied for
the adapter until the caller loads a trained state_dict.
"""
from __future__ import annotations

from collections.abc import Mapping
import json
import math
from pathlib import Path

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .shape_bank import ShapeBank, file_sha256


class ShapePriorConditioner(nn.Module):
    """Query + category posterior + K CAD hypotheses (+ known metric size).

    ``condition_delta`` is the PanSt3R decoder hook:
    ``(queries[B,Q,D], class_logits[B,Q,C], layer_index) -> delta[B,Q,D]``.
    The original classifier uses sigmoid logits without a no-object column.
    Category competition here is a learned softmax over the explicitly supplied
    classes; the root member field owns its independent unknown/background term.
    """

    def __init__(self, bank: ShapeBank | None = None, *, class_names=None, query_dim: int = 768,
                 mask_feature_dim: int = 384, hidden_dim: int = 128,
                 num_candidates: int = 4, max_decoder_layers: int = 32,
                 class_metric_statistics: Mapping | str | Path | None = None,
                 knowledge_mode: str = "correct", knowledge_seed: int = 20261026):
        super().__init__()
        if min(query_dim, mask_feature_dim, hidden_dim, num_candidates, max_decoder_layers) < 1:
            raise ValueError("Dimensions and candidate count must be positive")
        self.bank = bank
        self.class_names = bank.class_names if bank is not None else tuple(class_names or ())
        if not self.class_names:
            raise ValueError("Supply a shape bank or explicit class_names for semantic-only conditioning")
        if knowledge_mode not in {"correct", "agnostic", "shuffled"}:
            raise ValueError("knowledge_mode must be correct, agnostic or shuffled")
        self.knowledge_mode, self.knowledge_seed = knowledge_mode, int(knowledge_seed)
        generator = torch.Generator().manual_seed(self.knowledge_seed)
        self.register_buffer("knowledge_permutation", torch.randperm(len(self.class_names), generator=generator))
        self.query_dim, self.mask_feature_dim = query_dim, mask_feature_dim
        self.num_candidates, self.max_decoder_layers = num_candidates, max_decoder_layers
        self.register_buffer("bank_descriptors", torch.empty(0, 512) if bank is None else bank.descriptors.clone())
        self.register_buffer("bank_class_ids", torch.empty(0, dtype=torch.long) if bank is None else bank.class_ids.clone())
        self.register_buffer("bank_dimensions", torch.empty(0, 3) if bank is None else bank.dimensions.clone())
        self.register_buffer("bank_dimensions_valid", torch.empty(0, 3, dtype=torch.bool) if bank is None else bank.dimensions_valid.clone())
        self.register_buffer("bank_partfield", None if bank is None else bank.partfield_features, persistent=True)
        coverage = torch.zeros(len(self.class_names), dtype=torch.bool)
        if bank is not None:
            coverage[bank.class_ids.unique()] = True
        self.register_buffer("class_has_shape", coverage)
        self.query_norm = nn.LayerNorm(query_dim)
        self.query_key = nn.Linear(query_dim, hidden_dim)
        self.shape_key = nn.Sequential(nn.Linear(512, hidden_dim), nn.GELU(), nn.LayerNorm(hidden_dim))
        self.partfield_key = nn.Linear(448, hidden_dim, bias=False) if self.bank_partfield is not None else None
        self.posterior_head = nn.Linear(query_dim, len(self.class_names))
        self.class_embedding = nn.Embedding(len(self.class_names), hidden_dim)
        self.layer_embedding = nn.Embedding(max_decoder_layers, hidden_dim)
        self.size_embedding = nn.Sequential(nn.Linear(6, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))
        # Real training-scene metric dimensions occupy a separate branch from
        # normalized CAD shape descriptors and any observed per-object size.
        self.class_metric_embedding = nn.Sequential(nn.Linear(8, hidden_dim), nn.GELU(),
                                                     nn.Linear(hidden_dim, hidden_dim))
        statistics = class_metric_statistics
        statistics_source = {"kind": "provided_mapping"}
        if isinstance(statistics, (str, Path)):
            statistics_path = Path(statistics).resolve()
            statistics_source = {"path": str(statistics_path), "sha256": file_sha256(statistics_path)}
            statistics = json.loads(statistics_path.read_text(encoding="utf-8"))
        self.metric_statistics_provenance = None
        means, deviations = torch.zeros(len(self.class_names), 3), torch.zeros(len(self.class_names), 3)
        counts, valid = torch.zeros(len(self.class_names), dtype=torch.long), torch.zeros(len(self.class_names), dtype=torch.bool)
        if statistics is not None:
            if statistics.get("schema") != "instance_formation_class_metric_statistics_v1":
                raise ValueError("Unsupported class metric statistics schema")
            if tuple(statistics["class_names"]) != tuple(self.class_names):
                raise ValueError("Class metric statistics must use the exact ordered query vocabulary")
            if statistics.get("dimension_order") != "descending_pca_obb_extent_metres":
                raise ValueError("Class metric statistics require explicit physical metres and dimension ordering")
            means = torch.as_tensor(statistics["log_dimensions_mean"], dtype=torch.float32)
            deviations = torch.as_tensor(statistics["log_dimensions_std"], dtype=torch.float32)
            counts = torch.as_tensor(statistics["counts"], dtype=torch.long)
            valid = torch.as_tensor(statistics["valid"], dtype=torch.bool)
            if (means.shape != (len(self.class_names), 3) or deviations.shape != means.shape or
                    counts.shape != (len(self.class_names),) or valid.shape != counts.shape):
                raise ValueError("Class metric statistic arrays do not align with the vocabulary")
            if not torch.isfinite(means).all() or not torch.isfinite(deviations).all() or (deviations < 0).any() or (counts < 0).any():
                raise ValueError("Class metric statistics must be finite with nonnegative counts/scales")
            if (valid & (counts == 0)).any():
                raise ValueError("A valid metric prior requires actual training observations")
            self.metric_statistics_provenance = {key: statistics.get(key) for key in
                ("schema", "split", "dimension_order", "source_splits", "physical_scene_policy", "coordinate_units")}
            self.metric_statistics_provenance["statistics_source"] = statistics_source
        self.register_buffer("class_metric_log_mean", means)
        self.register_buffer("class_metric_log_std", deviations)
        self.register_buffer("class_metric_counts", counts)
        self.register_buffer("class_metric_valid", valid)
        self.fusion = nn.Sequential(nn.Linear(hidden_dim * 4, hidden_dim * 2), nn.GELU(),
                                    nn.Linear(hidden_dim * 2, hidden_dim), nn.LayerNorm(hidden_dim))
        self.query_projection = nn.Linear(hidden_dim, query_dim)
        self.mask_projection = nn.Linear(hidden_dim, mask_feature_dim)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(10.)))
        self.class_scale = nn.Parameter(torch.tensor(0.))
        self.size_scale = nn.Parameter(torch.tensor(0.))
        self.residual_gate = nn.Parameter(torch.tensor(-2.))
        self.trained_adapter = False

    def knowledge_metadata(self) -> dict:
        return {"mode": self.knowledge_mode, "seed": self.knowledge_seed,
                "permutation": self.knowledge_permutation.detach().cpu().tolist(),
                "permutation_applied": self.knowledge_mode == "shuffled",
                "permutation_rule": "condition_posterior[...,i]=predicted_posterior[...,permutation[i]]",
                "metric_statistics": self.metric_statistics_provenance}

    def _knowledge_posterior(self, posterior: Tensor) -> Tensor:
        if self.knowledge_mode == "agnostic":
            return torch.full_like(posterior, 1 / len(self.class_names))
        if self.knowledge_mode == "shuffled":
            return posterior.index_select(-1, self.knowledge_permutation)
        return posterior

    def _class_metric_prior(self, posterior: Tensor):
        weights = posterior * self.class_metric_valid.to(posterior)
        coverage = weights.sum(-1, keepdim=True)
        weights = weights / coverage.clamp_min(1e-8)
        means, deviations = self.class_metric_log_mean.to(posterior), self.class_metric_log_std.to(posterior)
        mean = weights @ means
        # Mixture uncertainty includes both within-class variation and ambiguity
        # between class means, instead of treating a weighted mean as certainty.
        second_moment = weights @ (deviations.square() + means.square())
        std = (second_moment - mean.square()).clamp_min(0).add(1e-8).sqrt()
        count = weights @ self.class_metric_counts.to(posterior).log1p().unsqueeze(-1)
        feature = self.class_metric_embedding(torch.cat((mean, std, count, coverage), -1))
        feature = feature * coverage
        return feature, mean, std, coverage

    def _size_compatibility(self, queries: Tensor, observed_dimensions: Tensor | None,
                            dimensions_valid: Tensor | None) -> tuple[Tensor, Tensor]:
        prefix = queries.shape[:-1]
        if observed_dimensions is None:
            return (queries.new_zeros((*prefix, len(self.bank_class_ids))),
                    queries.new_zeros((*prefix, self.query_key.out_features)))
        if dimensions_valid is None:
            raise ValueError("Observed dimensions require explicit metric validity")
        if observed_dimensions.shape != (*prefix, 3) or dimensions_valid.shape != (*prefix, 3):
            raise ValueError("Observed metric dimensions/validity must be B x Q x 3")
        observed_dimensions = observed_dimensions.to(queries)
        valid = dimensions_valid.to(device=queries.device, dtype=torch.bool)
        valid = valid & torch.isfinite(observed_dimensions) & (observed_dimensions > 0)
        obs_log = torch.where(valid, observed_dimensions, torch.ones_like(observed_dimensions)).log()
        candidate_log = self.bank_dimensions.to(queries).clamp_min(1e-6).log()
        shared = valid.unsqueeze(-2) & self.bank_dimensions_valid
        residual = (obs_log.unsqueeze(-2) - candidate_log).square()
        distance = (residual * shared).sum(-1) / shared.sum(-1).clamp_min(1)
        compatibility = -F.softplus(self.size_scale) * distance
        size_feature = self.size_embedding(torch.cat((obs_log * valid, valid.to(queries.dtype)), -1))
        size_feature = size_feature * valid.any(-1, keepdim=True)
        return compatibility, size_feature

    def forward(self, queries: Tensor, class_logits: Tensor | None = None,
                layer_index: int = 0, *, observed_dimensions: Tensor | None = None,
                dimensions_valid: Tensor | None = None,
                partfield_scores: Tensor | None = None) -> dict[str, Tensor]:
        if queries.ndim != 3 or queries.shape[-1] != self.query_dim:
            raise ValueError(f"queries must be B x Q x {self.query_dim}")
        if not 0 <= layer_index < self.max_decoder_layers:
            raise ValueError("Decoder layer index is outside configured range")
        normalized = self.query_norm(queries)
        posterior_logits = self.posterior_head(normalized)
        if class_logits is not None:
            if class_logits.shape != (*queries.shape[:2], len(self.class_names)):
                raise ValueError("Class logits must align with the bank's named classes, without no-object")
            posterior_logits = posterior_logits + class_logits
        predicted_posterior = posterior_logits.softmax(-1)
        posterior = self._knowledge_posterior(predicted_posterior)
        query_key = self.query_key(normalized)
        size_scores, size_feature = self._size_compatibility(queries, observed_dimensions, dimensions_valid)
        metric_feature, metric_mean, metric_std, metric_coverage = self._class_metric_prior(posterior)
        size_feature = size_feature + metric_feature
        if self.bank is None:
            selected_indices = torch.full((*queries.shape[:2], self.num_candidates), -1,
                                          dtype=torch.long, device=queries.device)
            selected_scores = queries.new_zeros(selected_indices.shape)
            weights = selected_scores.softmax(-1)
            candidate_valid = torch.zeros_like(selected_indices, dtype=torch.bool)
            fused_shape = torch.zeros_like(query_key)
        else:
            candidate_features = self.shape_key(self.bank_descriptors.to(queries))
            if self.partfield_key is not None:
                candidate_features = candidate_features + self.partfield_key(self.bank_partfield.to(queries))
            scores = torch.einsum("bqd,nd->bqn", F.normalize(query_key, dim=-1),
                                  F.normalize(candidate_features, dim=-1))
            scores = scores * self.logit_scale.exp().clamp(max=100)
            scores = scores + F.softplus(self.class_scale) * posterior.clamp_min(1e-8).log()[..., self.bank_class_ids]
            scores = scores + size_scores
            if partfield_scores is not None:
                if partfield_scores.shape != scores.shape:
                    raise ValueError("PartField proposal scores must be B x Q x N, aligned with the bank")
                scores = scores + partfield_scores.to(scores)
            count = min(self.num_candidates, len(self.bank.ids))
            selected_scores, selected_indices = scores.topk(count, dim=-1)
            selected_features = candidate_features[selected_indices]
            if count < self.num_candidates:
                padding = self.num_candidates - count
                selected_indices = F.pad(selected_indices, (0, padding), value=-1)
                selected_scores = F.pad(selected_scores, (0, padding), value=0)
                selected_features = F.pad(selected_features, (0, 0, 0, padding), value=0)
            # No cross-class stand-in when the leading category has no assets.
            # The backend fills these positions with actual SAM3D generations.
            has_shape = (torch.ones(queries.shape[:2], dtype=torch.bool, device=queries.device)
                         if self.knowledge_mode == "agnostic" else self.class_has_shape[posterior.argmax(-1)])
            candidate_valid = has_shape.unsqueeze(-1) & (selected_indices >= 0)
            selected_scores = selected_scores * has_shape.unsqueeze(-1)
            weights = selected_scores.softmax(-1)
            shape_weights = weights * candidate_valid
            shape_weights = shape_weights / shape_weights.sum(-1, keepdim=True).clamp_min(1e-8)
            fused_shape = (shape_weights.unsqueeze(-1) * selected_features).sum(-2)
        fused_class = posterior @ self.class_embedding.weight
        layer = self.layer_embedding.weight[layer_index].expand_as(fused_shape)
        fused = self.fusion(torch.cat((query_key + layer, fused_class, fused_shape, size_feature), -1))
        gate = self.residual_gate.sigmoid()
        delta = gate * self.query_projection(fused)
        return {"query_delta": delta, "queries": queries + delta,
                "class_posterior": posterior, "posterior_logits": posterior_logits,
                "predicted_class_posterior": predicted_posterior,
                "metric_log_mean": metric_mean, "metric_log_std": metric_std, "metric_coverage": metric_coverage,
                "selected_indices": selected_indices, "shape_weights": weights,
                "candidate_scores": selected_scores, "candidate_valid": candidate_valid,
                "shape_evidence": self.mask_projection(fused),
                "prior_gate": gate}

    def condition_delta(self, queries: Tensor, class_logits: Tensor | None = None,
                        layer_index: int = 0) -> Tensor:
        return self(queries, class_logits, layer_index)["query_delta"]

    def retrieve_candidates(self, evidence: Mapping[str, Tensor], *, device=None) -> dict:
        indices = evidence["selected_indices"]
        return {"shape_tokens": None if self.bank is None else self.bank.gather_tokens(indices.clamp_min(0), device=device),
                "shape_weights": evidence["shape_weights"], "candidate_indices": indices,
                "candidate_valid": evidence["candidate_valid"],
                "candidate_class_ids": (torch.full_like(indices, -1) if self.bank is None else
                                        torch.where(evidence["candidate_valid"], self.bank_class_ids[indices.clamp_min(0)], -1)),
                "class_posterior": evidence["class_posterior"]}

    def mask_prior_logits(self, evidence: Mapping[str, Tensor], mask_features: Tensor) -> Tensor:
        """Project shape evidence through the same 384-D mask-feature field.

        Input B,V,384,H,W -> output B,Q,V,H,W. The caller chooses whether this
        auxiliary evidence is supervised or fused into member logits.
        """
        if mask_features.ndim != 5 or mask_features.shape[2] != self.mask_feature_dim:
            raise ValueError(f"mask_features must be B x V x {self.mask_feature_dim} x H x W")
        return torch.einsum("bqc,bvchw->bqvhw", evidence["shape_evidence"], mask_features) / math.sqrt(self.mask_feature_dim)
