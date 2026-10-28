from copy import deepcopy
from itertools import product

import numpy as np
import torch

from category_priors.category_knowledge import model as learned
from category_priors.category_knowledge.types import KnowledgeGraph, RegionGraph, RelationEdge


def test_relation_lookup_preserves_typed_scores_and_input_parameter_gradients(monkeypatch):
    symmetric = ["adjacent", "adjacency", "symmetry", "symmetric", "contact", "proximity",
                 "geometric_adjacency", "reflection_symmetry", "rotational_symmetry", "translational_symmetry"]
    edges = [RelationEdge(0, 1, kind) for kind in symmetric]
    edges += [RelationEdge(1, 0, "parent"), RelationEdge(0, 1, "parent"),
              RelationEdge(1, 0, "contact"), RelationEdge(1, 0, "parent"),
              RelationEdge(2, 3, "contains"), RelationEdge(2, 3, "adjacent")]
    lookup = learned._relation_kind_index(edges)
    for pair in product(range(4), repeat=2):
        assert lookup.get(pair, set()) == learned.relation_kinds(edges, *pair)
    assert lookup[0, 1] == set(symmetric) | {"parent", "reverse:parent"}
    assert lookup[3, 2] == {"reverse:contains", "adjacent"}
    assert (2, 2) not in lookup

    rng = np.random.default_rng(7)
    features = rng.normal(size=(4, 448)).astype(np.float32)
    geometry = rng.normal(size=(4, 12)).astype(np.float32)
    regions = RegionGraph("query", np.arange(4), geometry[:, :3], features.copy(), np.arange(4),
                          features.copy(), geometry.copy(), np.ones((4, 8)), edges=edges)
    regions.metadata["hierarchy"] = {
        "source": "frozen_region_features", "annotation_input": False, "root_index": 0,
        "leaf_parent_indices": [1, 1, 2, 2],
        "parents": [{"feature": values.mean(0).tolist(), "feature_valid": True}
                    for values in (features, features[:2], features[2:])],
    }
    reference = KnowledgeGraph("reference", "chair", "whole", ["chair", "base", "leg", "leg"],
        rng.normal(size=(4, 448)).astype(np.float32), geometry[::-1].copy(),
        part_ids=["root", "base", "left", "right"], parent_ids=[None, "root", "base", "base"],
        edges=[RelationEdge(edge.target, edge.source, edge.kind) for edge in reversed(edges)])
    # Include reversed, absent, repeated-part, and same-node queries.
    indices = list(product(range(4), repeat=4))
    torch.manual_seed(11)
    model = learned.CategoryKnowledgeModel(text_dim=8)
    with torch.no_grad():
        model.relation_head[-1].weight.normal_(std=.1)
    scanned_model = deepcopy(model)

    def evaluate(candidate):
        inputs = {}
        original_tensor = candidate.tensor

        def tensor(value, *, dtype=torch.float32):
            result = original_tensor(value, dtype=dtype)
            name = ("query" if value is regions.region_features else
                    "reference" if value is reference.part_features else None)
            if name is not None:
                result = result.detach().clone().requires_grad_(True)
                inputs[name] = result
            return result

        monkeypatch.setattr(candidate, "tensor", tensor)
        output = candidate(regions, reference)
        scores = candidate.score_relations(regions, reference, output, indices)
        (scores.square().sum() + scores.sum()).backward()
        return scores.detach(), {name: value.grad for name, value in inputs.items()}

    actual_scores, actual_inputs = evaluate(model)

    class ScanLookup:
        def __init__(self, values):
            self.edges = values

        def get(self, pair, default=None):
            return learned.relation_kinds(self.edges, *pair)

    monkeypatch.setattr(learned, "_relation_kind_index", ScanLookup)
    expected_scores, expected_inputs = evaluate(scanned_model)
    torch.testing.assert_close(actual_scores, expected_scores, rtol=0, atol=0)
    for name in ("query", "reference"):
        assert actual_inputs[name] is not None and torch.count_nonzero(actual_inputs[name]) > 0
        torch.testing.assert_close(actual_inputs[name], expected_inputs[name], rtol=0, atol=0)
    for (name, actual), (expected_name, expected) in zip(model.named_parameters(), scanned_model.named_parameters()):
        assert name == expected_name
        assert (actual.grad is None) == (expected.grad is None)
        if actual.grad is not None:
            torch.testing.assert_close(actual.grad, expected.grad, rtol=0, atol=0)
