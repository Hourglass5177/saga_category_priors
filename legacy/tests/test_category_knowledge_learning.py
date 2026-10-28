from copy import deepcopy

import numpy as np
import pytest
import torch

from category_priors.category_knowledge.model import CategoryKnowledgeModel, build_costs, relation_kinds
from category_priors.category_knowledge.hierarchy import attach_observed_hierarchy
from category_priors.category_knowledge.training import (
    TrainingConfig, TrainingSample, fit_model, load_checkpoint, sample_loss,
    save_checkpoint, set_correspondence_loss,
    _ranking_assignments,
)
from category_priors.category_knowledge.types import KnowledgeGraph, RegionGraph, RelationEdge


def sample(uid="object-a"):
    features = np.eye(2, 448, dtype=np.float32)
    geometry = np.zeros((2, 12), np.float32)
    regions = RegionGraph("target", np.arange(2), np.zeros((2, 3)), features.copy(), np.arange(2),
                          features.copy(), geometry.copy(),
                          np.array([[.4, .1, 1, .7, 0, 1, 1, 1], [.3, .6, 1, .4, 0, 1, 1, 1]]),
                          edges=[RelationEdge(0, 1)])
    reference = KnowledgeGraph("reference", "open category", "whole", ["leg", "seat"],
                               features.copy(), geometry.copy(), edges=[RelationEdge(0, 1)])
    return TrainingSample(uid, regions, reference, np.array([0, 1]), [{0}, None],
                          "synthetic_annotated_fixture", [(0, 1, 0, 1, 0)])


def test_set_loss_respects_repeated_part_permutations():
    logits = torch.tensor([[2., 1., -1.]], requires_grad=True)
    null = torch.tensor([0.])
    first = set_correspondence_loss(logits, null, [{0, 1}])
    second = set_correspondence_loss(logits[:, [1, 0, 2]], null, [{0, 1}])
    assert first.item() == pytest.approx(second.item())
    first.backward()
    assert torch.isfinite(logits.grad).all()


def test_unknown_pose_and_missing_features_are_masked():
    torch.manual_seed(4)
    model = CategoryKnowledgeModel(text_dim=8)
    row = sample()
    before = model(row.regions, row.reference).node_logits.detach().clone()
    row.regions.region_geometry[:, :3] = 1000
    after = model(row.regions, row.reference).node_logits
    torch.testing.assert_close(before, after)
    known = model(row.regions, row.reference, pose={"status": "known", "matrix": np.eye(4)}).node_logits
    assert not torch.allclose(before, known)
    row.regions.feature_valid[:] = False
    row.regions.geometry_valid[:] = False
    absent = model(row.regions, row.reference).node_logits.detach().clone()
    row.regions.region_features[:] = 1e6
    torch.testing.assert_close(absent, model(row.regions, row.reference).node_logits)
    assert torch.all(absent < -1000)


def test_dynamic_text_uses_embeddings_without_fixed_category_indices():
    model = CategoryKnowledgeModel(text_dim=8)
    row = sample()
    row.regions.feature_valid[:] = False
    row.regions.geometry_valid[:] = False
    row.regions.text_features = np.eye(2, 8, dtype=np.float32)
    row.reference.text_features = np.eye(2, 8, dtype=np.float32)
    scores = model(row.regions, row.reference).node_logits
    assert scores[0, 0] > scores[0, 1]
    row.reference.concept = "previously unseen arbitrary category"
    row.reference.part_names = ["another dynamic name", "yet another name"]
    torch.testing.assert_close(scores, model(row.regions, row.reference).node_logits)
    costs = build_costs(model, row.regions, row.reference)
    assert np.isfinite(costs.owner).all() and len(costs.pair_terms) == 4


def test_all_four_losses_backpropagate_and_fit_restores_checkpoint(tmp_path):
    torch.manual_seed(2)
    model = CategoryKnowledgeModel(text_dim=8)
    row = sample()
    config = TrainingConfig(max_epochs=4, patience=3, ranking_margin=3.)
    loss, metrics = sample_loss(model, row, config)
    assert set(metrics) == {"loss", "correspondence", "owner", "relation", "ranking", "ranking_eligible"}
    assert metrics["ranking"] > 0
    loss.backward()
    for head in (model.node_head, model.owner_head, model.relation_head):
        assert head[-1].weight.grad is not None
        assert torch.isfinite(head[-1].weight.grad).all()
    result = fit_model(model, [row], [sample("object-b")], config)
    assert result.best_epoch >= 1 and np.isfinite(result.best_validation_loss)
    assert result.history[-1]["train_loss"] < result.history[0]["train_loss"]
    path = tmp_path / "light-model.pt"
    save_checkpoint(model, path, result=result, metadata={"purpose": "implementation test"})
    restored, info = load_checkpoint(path)
    torch.testing.assert_close(model(row.regions, row.reference).node_logits,
                               restored(row.regions, row.reference).node_logits)
    assert info["training"]["train_object_uids"] == ["object-a"]
    assert info["metadata"]["purpose"] == "implementation test"


def test_training_rejects_object_leakage_and_cluster_ground_truth():
    row = sample()
    with pytest.raises(ValueError, match="leakage"):
        fit_model(CategoryKnowledgeModel(text_dim=8), [row], [deepcopy(row)])
    with pytest.raises(ValueError, match="ground truth"):
        TrainingSample("bad", row.regions, row.reference, row.owner_labels,
                       row.correspondence_sets, "PartField clustering")


def test_relation_geometry_has_explicit_pose_and_missingness_masks():
    model = CategoryKnowledgeModel(text_dim=8)
    row = sample()
    row.regions.region_geometry[:, :3] = [[0, 0, 0], [1, 0, 0]]
    row.reference.part_geometry[:, :3] = [[0, 0, 0], [0, 1, 0]]
    captured = []
    hook = model.relation_head.register_forward_pre_hook(lambda module, args: captured.append(args[0].detach().clone()))
    output = model(row.regions, row.reference)
    model.score_relations(row.regions, row.reference, output, [(0, 1, 0, 1)])
    relative = captured[-1][0, 138:148]
    torch.testing.assert_close(relative[:3], torch.tensor([1., 1., 0.]))
    assert relative[-1] == 0 and torch.all(relative[6:9] == 0)
    model.score_relations(row.regions, row.reference, output, [(0, 1, 0, 1)],
                          pose={"status": "known", "matrix": np.eye(4)})
    assert captured[-1][0, 147] == 1
    assert torch.any(captured[-1][0, 144:147] > 0)
    row.reference.geometry_valid[:, :3] = False
    model.score_relations(row.regions, row.reference, output, [(0, 1, 0, 1)])
    assert captured[-1][0, 142] == 0  # Reference distance validity.
    hook.remove()


def test_ranking_positive_requires_observed_annotation_compatibility():
    row = sample()
    row.owner_labels[:] = 0
    row.correspondence_sets = [{0, 1}, {0, 1}]
    row.relation_labels = [(0, 1, 0, 0, 0), (0, 1, 0, 1, 1),
                           (0, 1, 1, 0, 1), (0, 1, 1, 1, 0)]
    model = CategoryKnowledgeModel(text_dim=8)
    output = model(row.regions, row.reference)
    output.node_logits = output.node_logits * 0 + output.node_logits.new_tensor([[2., 1.], [2., 1.]])
    positive, negative, _ = _ranking_assignments(row, output)
    assert negative is not None
    assert positive.parts.tolist() in ([0, 1], [1, 0])
    row.relation_labels = []  # Repeated-part identities are unknown, not a one-to-one constraint.
    _, negative, _ = _ranking_assignments(row, output)
    assert negative is None
    metrics = sample_loss(model, row, TrainingConfig())[1]
    assert metrics["ranking"] == 0 and not metrics["ranking_eligible"]
    assert metrics["correspondence"] > 0
    row.regions.edges = []  # No relation is scored; a many-to-one mapping is valid.
    positive, negative, _ = _ranking_assignments(row, output)
    assert positive.parts.tolist() == [0, 0] and negative is not None


@pytest.mark.parametrize("kind", ["reflection_symmetry", "rotational_symmetry", "translational_symmetry"])
def test_annotated_symmetry_is_undirected(kind):
    assert relation_kinds([RelationEdge(1, 0, kind)], 0, 1) == {kind}
    assert relation_kinds([RelationEdge(1, 0, "parent")], 0, 1) == {"reverse:parent"}


def test_parent_context_uses_observed_groups_and_excludes_global_roots():
    row = sample()
    row.regions.region_features[:] = row.regions.region_features[0]
    attach_observed_hierarchy(row.regions, maximum_groups=1)
    features = np.zeros((4, 448), np.float32)
    features[:, 0] = 1
    reference = KnowledgeGraph("tree", "chair", "root", ["chair", "base", "leg", "leg"], features,
        np.zeros((4, 12)), part_ids=["root", "base", "left", "right"],
        parent_ids=[None, "root", "base", "base"])
    model = CategoryKnowledgeModel(text_dim=8)
    index = torch.tensor([[0, 1, 2, 3]])
    context = model._hierarchy_context(row.regions, reference, index)
    torch.testing.assert_close(context[0, [0, 1, 2, 3, 4, 6, 7]], torch.ones(7))
    assert context[0, 5].item() == pytest.approx(1.)
    context.sum().backward()  # Parent projection remains differentiable.
    assert model.part_projection[0].weight.grad is not None
    reference.parent_ids[2:] = ["root", "root"]
    context = model._hierarchy_context(row.regions, reference, index)
    assert torch.all(context[0, 2:7] == 0)
    row.regions.metadata["hierarchy"]["leaf_parent_indices"] = [0, 0]
    context = model._hierarchy_context(row.regions, reference, index)
    assert torch.all(context[0, :7] == 0)
    row.regions.metadata["hierarchy"]["annotation_input"] = True
    with pytest.raises(ValueError, match="not annotations"):
        model._hierarchy_context(row.regions, reference, index)


def test_earlier_leaf_only_checkpoint_loads_without_inventing_parent_weights(tmp_path):
    previous = CategoryKnowledgeModel(text_dim=8, relation_hierarchy=False)
    path = tmp_path / "previous.pt"
    torch.save({"format": "category_knowledge_v1", "model_config": {"text_dim": 8},
                "state_dict": previous.state_dict(), "training": None, "metadata": {}}, path)
    restored, _ = load_checkpoint(path)
    assert not restored.relation_hierarchy
    row = sample()
    torch.testing.assert_close(build_costs(previous, row.regions, row.reference).owner,
                               build_costs(restored, row.regions, row.reference).owner)
