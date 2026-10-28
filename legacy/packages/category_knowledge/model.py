"""Small trainable heads over frozen PartField and dynamic text embeddings.

Scores are energies after negation, not calibrated probabilities. No category
index or category-specific parameter is used. Missing inputs have explicit masks.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .types import GEOMETRY_DIM, OBSERVATION_DIM, PART_DIM, KnowledgeGraph, RegionGraph


_SYMMETRIC_RELATION_KINDS = frozenset({
    "adjacent", "adjacency", "symmetry", "symmetric", "contact", "proximity",
    "geometric_adjacency", "reflection_symmetry", "rotational_symmetry", "translational_symmetry",
})


@dataclass
class ModelOutput:
    node_logits: torch.Tensor
    null_logits: torch.Tensor
    owner_logits: torch.Tensor
    region_embedding: torch.Tensor
    part_embedding: torch.Tensor
    feature_pair_valid: torch.Tensor


def relation_kinds(edges, a: int, b: int) -> set[str]:
    """Keep direction for hierarchy; geometric adjacency is undirected."""
    kinds = set()
    for edge in edges:
        if edge.source == a and edge.target == b:
            kinds.add(edge.kind)
        elif edge.source == b and edge.target == a:
            kinds.add(edge.kind if edge.kind in _SYMMETRIC_RELATION_KINDS else "reverse:" + edge.kind)
    return kinds


def _relation_kind_index(edges) -> dict[tuple[int, int], set[str]]:
    """Index both query directions once, preserving the scan's typed semantics."""
    lookup = {}
    for edge in edges:
        lookup.setdefault((edge.source, edge.target), set()).add(edge.kind)
        if edge.source != edge.target:
            reverse = edge.kind if edge.kind in _SYMMETRIC_RELATION_KINDS else "reverse:" + edge.kind
            lookup.setdefault((edge.target, edge.source), set()).add(reverse)
    return lookup


def query_pairs(regions: RegionGraph) -> list[tuple[int, int]]:
    return sorted({tuple(sorted((e.source, e.target))) for e in regions.edges})


class CategoryKnowledgeModel(nn.Module):
    """448→128→64 projection, pair correspondence, relation and global owner heads."""

    def __init__(self, text_dim: int = 512, relation_hierarchy: bool = True):
        super().__init__()
        if text_dim < 1:
            raise ValueError("text_dim must be positive")
        self.text_dim = int(text_dim)
        self.relation_hierarchy = bool(relation_hierarchy)
        self.part_projection = nn.Sequential(
            nn.Linear(PART_DIM, 128), nn.GELU(), nn.LayerNorm(128), nn.Linear(128, 64))
        self.text_projection = nn.Linear(text_dim, 64, bias=False)
        # Pair input: absolute difference, product, masked geometry difference,
        # geometry validity, feature/text cosines and their validity indicators.
        self.node_head = nn.Sequential(nn.Linear(128 + 2 * GEOMETRY_DIM + 4, 64),
                                       nn.GELU(), nn.Linear(64, 1))
        self.null_head = nn.Sequential(nn.Linear(64 + OBSERVATION_DIM + 2, 32),
                                       nn.GELU(), nn.Linear(32, 1))
        self.owner_head = nn.Sequential(nn.Linear(OBSERVATION_DIM, 32),
                                        nn.GELU(), nn.Linear(32, 3))
        self.relation_head = nn.Sequential(nn.Linear(128 + 20 + 8 * self.relation_hierarchy, 32),
                                           nn.GELU(), nn.Linear(32, 1))
        # Begin with interpretable similarities, then learn residuals. Equal
        # zero energies remain a legitimate null/unknown baseline.
        for head in (self.node_head, self.null_head, self.owner_head, self.relation_head):
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)

    @property
    def device(self):
        return next(self.parameters()).device

    def tensor(self, value, *, dtype=torch.float32):
        return torch.as_tensor(value, dtype=dtype, device=self.device)

    def _text(self, value: np.ndarray, count: int):
        if value.shape[1] == 0:
            return self.tensor(np.zeros((count, 64), np.float32)), self.tensor(np.zeros(count, bool), dtype=torch.bool)
        if value.shape[1] != self.text_dim:
            raise ValueError(f"text embedding dimension {value.shape[1]} differs from model {self.text_dim}")
        raw = self.tensor(value)
        valid = torch.linalg.vector_norm(raw, dim=-1) > 0
        return F.normalize(self.text_projection(raw), dim=-1) * valid[:, None], valid

    def score_owners(self, regions: RegionGraph):
        """Global observation calibration, also available without a reference graph."""
        observations = self.tensor(regions.observations)
        target = observations[:, 0] * observations[:, 6].clamp(0, 1)
        external = observations[:, 1] * observations[:, 7].clamp(0, 1)
        base = torch.stack((3 * (target - external), 3 * (external - target),
                            1 - 3 * torch.maximum(target, external)), dim=-1)
        return base + self.owner_head(observations)

    def forward(self, regions: RegionGraph, reference: KnowledgeGraph,
                *, pose: dict[str, Any] | None = None) -> ModelOutput:
        r, p = regions.region_count, len(reference.part_names)
        qvalid = self.tensor(regions.feature_valid & (np.linalg.norm(regions.region_features, axis=1) > 0), dtype=torch.bool)
        rvalid = self.tensor(reference.feature_valid & (np.linalg.norm(reference.part_features, axis=1) > 0), dtype=torch.bool)
        q = F.normalize(self.part_projection(self.tensor(regions.region_features)), dim=-1) * qvalid[:, None]
        z = F.normalize(self.part_projection(self.tensor(reference.part_features)), dim=-1) * rvalid[:, None]
        qt, qtv = self._text(regions.text_features, r)
        rt, rtv = self._text(reference.text_features, p)
        fv = qvalid[:, None] & rvalid[None, :]
        tv = qtv[:, None] & rtv[None, :]
        feature_cosine = (q @ z.T) * fv
        text_cosine = (qt @ rt.T) * tv
        qg = self.tensor(regions.region_geometry)
        rg = self.tensor(reference.part_geometry)
        gm = self.tensor(regions.geometry_valid, dtype=torch.bool)[:, None, :] & self.tensor(reference.geometry_valid, dtype=torch.bool)[None, :, :]
        gm = gm.clone()
        # The descriptors use each cloud's own normalization. Absolute centers
        # are comparable only after an explicitly supplied reference→query map.
        if pose is not None and pose.get("status") == "known":
            transform = self.tensor(pose.get("matrix"))
            if transform.shape != (4, 4) or not torch.isfinite(transform).all():
                raise ValueError("known pose requires a finite 4x4 normalized-coordinate matrix")
            rg = rg.clone()
            rg[:, :3] = rg[:, :3] @ transform[:3, :3].T + transform[:3, 3]
            scale = torch.linalg.vector_norm(transform[:3, :3], dim=0).mean()
            rg[:, 3:6] *= scale
            rg[:, 10] *= scale
        else:
            gm[:, :, :3] = False
        gd = torch.abs(qg[:, None, :] - rg[None, :, :]) * gm
        pair = torch.cat((torch.abs(q[:, None, :] - z[None, :, :]) * fv[:, :, None],
                          q[:, None, :] * z[None, :, :] * fv[:, :, None], gd, gm.float(),
                          feature_cosine[:, :, None], text_cosine[:, :, None],
                          fv[:, :, None].float(), tv[:, :, None].float()), dim=-1)
        geometry_distance = gd.sum(-1) / gm.sum(-1).clamp_min(1)
        node_logits = 2 * feature_cosine + text_cosine - geometry_distance + self.node_head(pair).squeeze(-1)
        available = fv | tv | gm.any(-1)
        # No content is evidence for a correspondence. A learned bias must not
        # turn a wholly missing pair into a confident matching reward.
        node_logits = torch.where(available, node_logits, torch.full_like(node_logits, -1e4))
        observations = self.tensor(regions.observations)
        null_input = torch.cat((q, observations, qvalid[:, None].float(), qtv[:, None].float()), dim=-1)
        null_logits = self.null_head(null_input).squeeze(-1)
        owner_logits = self.score_owners(regions)
        return ModelOutput(node_logits, null_logits, owner_logits, q, z, fv)

    def score_relations(self, regions: RegionGraph, reference: KnowledgeGraph,
                        output: ModelOutput, indices, *, pose=None):
        """Return compatibility logits for (query_i, query_k, part_j, part_l)."""
        if not len(indices):
            return output.node_logits.new_empty((0,))
        index = self.tensor(indices, dtype=torch.long)
        if index.ndim != 2 or index.shape[1] != 4:
            raise ValueError("relation indices must be [K,4]")
        i, k, j, l = index.T
        qd = output.region_embedding[i] - output.region_embedding[k]
        rd = output.part_embedding[j] - output.part_embedding[l]
        valid = output.feature_pair_valid[i, j] & output.feature_pair_valid[k, l]
        query_kinds = _relation_kind_index(regions.edges)
        reference_kinds = _relation_kind_index(reference.edges)
        empty_kinds = frozenset()
        descriptor = []
        for qi, qk, rj, rl in index.detach().cpu().tolist():
            qkinds = query_kinds.get((qi, qk), empty_kinds)
            rkinds = reference_kinds.get((rj, rl), empty_kinds)
            both = bool(qkinds and rkinds)
            agreement = bool(qkinds & rkinds)
            # Geometry-only absence is not proof that a reference relation is false.
            descriptor.append([float(rj == rl), float(both), float(agreement),
                               float(bool(qkinds)), float(bool(rkinds)),
                               float(any("parent" in x or "contain" in x for x in qkinds)),
                               float(any("parent" in x or "contain" in x for x in rkinds)),
                               float(any("symmetr" in x for x in qkinds)),
                               float(any("symmetr" in x for x in rkinds)), float(valid[len(descriptor)])])
        d = self.tensor(descriptor)
        qg = self.tensor(regions.region_geometry[:, :3])
        rg = self.tensor(reference.part_geometry[:, :3])
        qgv = self.tensor(regions.geometry_valid[:, :3].all(1), dtype=torch.bool)
        rgv = self.tensor(reference.geometry_valid[:, :3].all(1), dtype=torch.bool)
        q_delta, r_delta = qg[k] - qg[i], rg[l] - rg[j]
        q_valid, r_valid = qgv[i] & qgv[k], rgv[j] & rgv[l]
        both_valid = q_valid & r_valid
        pose_known = pose is not None and pose.get("status") == "known"
        if pose_known:
            transform = self.tensor(pose.get("matrix"))
            if transform.shape != (4, 4) or not torch.isfinite(transform).all():
                raise ValueError("known pose requires a finite 4x4 normalized-coordinate matrix")
            r_delta = r_delta @ transform[:3, :3].T
        q_distance = torch.linalg.vector_norm(q_delta, dim=1) * q_valid
        r_distance = torch.linalg.vector_norm(r_delta, dim=1) * r_valid
        direction_valid = both_valid & pose_known
        relative = torch.cat((q_distance[:, None], r_distance[:, None],
                              (torch.abs(q_distance - r_distance) * both_valid)[:, None],
                              q_valid[:, None].float(), r_valid[:, None].float(), both_valid[:, None].float(),
                              torch.abs(q_delta - r_delta) * direction_valid[:, None], direction_valid[:, None].float()), dim=1)
        pair = torch.cat((torch.abs(qd - rd) * valid[:, None], qd * rd * valid[:, None], d, relative), dim=-1)
        if self.relation_hierarchy:
            pair = torch.cat((pair, self._hierarchy_context(regions, reference, index)), dim=-1)
        # Different relation types need not conflict. In particular, geometric
        # adjacency is not the same claim as annotated physical contact.
        base = d[:, 2]
        return base + self.relation_head(pair).squeeze(-1)

    def _hierarchy_context(self, regions, reference, index):
        """Observed query groups and annotated reference ancestors are context.

        Parents never own Gaussians. A global root alone supplies no shared-part
        evidence. Query groups must come from observed frozen features; target
        part annotations are never read to construct them.
        """
        hierarchy = regions.metadata.get("hierarchy", {})
        if hierarchy and (hierarchy.get("source") != "frozen_region_features"
                          or hierarchy.get("annotation_input") is not False):
            raise ValueError("query hierarchy must derive from observed frozen features, not annotations")
        parents = hierarchy.get("parents", [])
        leaf_parents = hierarchy.get("leaf_parent_indices", [])
        root_index = hierarchy.get("root_index", 0)
        if hierarchy and (len(leaf_parents) != regions.region_count
                          or any(not isinstance(value, (int, np.integer)) or value < 0 or value >= len(parents)
                                 for value in leaf_parents)):
            raise ValueError("observed hierarchy parents must align with leaf regions")
        lookup = {part: i for i, part in enumerate(reference.part_ids)}
        ancestors = []
        for part in range(len(reference.part_names)):
            chain, seen = [], {part}
            parent = reference.parent_ids[part]
            while parent is not None:
                position = lookup[parent]
                if position in seen:
                    raise ValueError("reference hierarchy contains a cycle")
                seen.add(position)
                chain.append(position)
                parent = reference.parent_ids[position]
            ancestors.append(chain)
        qfeatures, rfeatures, rows = [], [], []
        for i, k, j, l in index.detach().cpu().tolist():
            qfeature, rfeature = np.zeros(PART_DIM, np.float32), np.zeros(PART_DIM, np.float32)
            shared_query = bool(hierarchy and leaf_parents[i] == leaf_parents[k]
                                and leaf_parents[i] != root_index)
            qvalid = False
            if shared_query:
                parent = parents[leaf_parents[i]]
                qfeature = np.asarray(parent.get("feature", []), np.float32)
                if qfeature.shape != (PART_DIM,) or not np.isfinite(qfeature).all():
                    raise ValueError("observed parent feature must be finite 448-dimensional")
                qvalid = bool(parent.get("feature_valid") and np.linalg.norm(qfeature) > 0)
            common = next((value for value in ancestors[j] if value in ancestors[l]
                           and reference.parent_ids[value] is not None), None)
            shared_reference = common is not None
            sibling = bool(shared_reference and reference.parent_ids[j] == reference.parent_ids[l])
            rvalid = False
            if shared_reference:
                rfeature = reference.part_features[common]
                rvalid = bool(reference.feature_valid[common] and np.linalg.norm(rfeature) > 0)
            qfeatures.append(qfeature)
            rfeatures.append(rfeature)
            rows.append([float(shared_query), float(qvalid), float(sibling), float(shared_reference),
                         float(rvalid), 0., float(qvalid and rvalid), float(bool(hierarchy))])
        context = self.tensor(rows)
        qparent = F.normalize(self.part_projection(self.tensor(np.asarray(qfeatures))), dim=-1)
        rparent = F.normalize(self.part_projection(self.tensor(np.asarray(rfeatures))), dim=-1)
        cosine = (qparent * rparent).sum(-1) * context[:, 6]
        return torch.cat((context[:, :5], cosine[:, None], context[:, 6:]), dim=1)


def build_costs(model: CategoryKnowledgeModel, regions: RegionGraph,
                reference: KnowledgeGraph | None, *, pose=None, top_k: int = 3,
                relation_weight: float = 1.0):
    """Build sparse signed energies; solver and training use the same scores."""
    from .solver import MatchCosts, PairTerm
    if top_k < 1 or not np.isfinite(relation_weight) or relation_weight < 0:
        raise ValueError("top_k must be positive and relation_weight finite/nonnegative")
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            if reference is None:
                return MatchCosts(owner=-model.score_owners(regions).cpu().numpy(),
                                  node=np.empty((regions.region_count, 0)), null=np.zeros(regions.region_count),
                                  metadata={"no_reference": True, "score_kind": "signed_energy"})
            output = model(regions, reference, pose=pose)
            # Use exactly the solver's stable order, including equal-score parts.
            candidate = np.argsort(-output.node_logits.cpu().numpy(), axis=1, kind="stable")[:, :top_k].tolist()
            indices = [(i, k, j, l) for i, k in query_pairs(regions) for j in candidate[i] for l in candidate[k]]
            scores = model.score_relations(regions, reference, output, indices, pose=pose).cpu().numpy()
            terms = [PairTerm(i, j, k, l, -float(score) * relation_weight)
                     for (i, k, j, l), score in zip(indices, scores)]
            return MatchCosts(owner=-output.owner_logits.cpu().numpy(), node=-output.node_logits.cpu().numpy(),
                              null=-output.null_logits.cpu().numpy(), pair_terms=terms,
                              metadata={"top_k": top_k, "relation_weight": relation_weight,
                                        "pose": pose or {"status": "unknown"}, "score_kind": "signed_energy",
                                        "relative_geometry_units": "each_graph_normalized; no metric size prior",
                                        "hierarchy_context": model.relation_hierarchy,
                                        "relation_types": "literal typed relations; adjacency is not physical contact"})
    finally:
        model.train(was_training)
