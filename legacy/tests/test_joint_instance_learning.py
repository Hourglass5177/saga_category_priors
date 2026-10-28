"""CPU regressions for set supervision, observed negatives and frozen outputs."""
from __future__ import annotations

from dataclasses import replace
import itertools
import json

import pytest
import torch
from torch import nn

from category_priors.joint_instance.evaluation import (
    FrozenPredictions, evaluate_paired_predictions, evaluate_predictions,
    export_scannet200, freeze_predictions, load_frozen_predictions,
    save_frozen_predictions,
)
from category_priors.joint_instance.losses import (
    JointInstanceCriterion, LossConfig, gaussian_visibility,
    ground_truth_assignment, hungarian_match, linear_sum_assignment,
    region_regularization, structural_counterexamples,
)
from category_priors.joint_instance.types import (
    InstanceState, ObservationGroup, RayBundle, SceneInput, SceneTargets,
)


def _scene_and_targets():
    xyz = torch.tensor([[0., 0., 0.], [0.2, 0., 0.], [0.4, 0., 0.], [0.6, 0., 0.],
                        [1., 0., 0.], [1.2, 0., 0.], [1.4, 0., 0.], [1.6, 0., 0.],
                        [4., 0., 0.], [9., 0., 0.]])
    # Point 3 is annotated but invisible. Point 9 is an ignored annotation.
    visible = torch.tensor([0, 1, 2, 4, 5, 6, 7, 8, 9])
    rays = RayBundle(torch.arange(len(visible)), visible, torch.full((len(visible),), 0.8),
                     torch.full((len(visible),), 0.2), torch.zeros(len(visible), dtype=torch.long))
    scene = SceneInput("training_scene", "physical_training_scene", xyz,
                       torch.stack((xyz[:, 0], xyz[:, 0].square()), -1), rays)
    targets = SceneTargets(torch.tensor([1, 1, 1, 1, 2, 2, 2, 2, 0, -1]), torch.tensor([0, 0]))
    return scene, targets


def _state(targets, *, slots=3):
    ids = targets.instance_ids.clamp_min(0)
    assignment = torch.nn.functional.one_hot(ids, slots + 1).float() * 0.96 + 0.04 / (slots + 1)
    assignment.requires_grad_()
    region_prob = torch.tensor([0.7, 0.3])[None, None, :]
    regions = assignment[:, 1:, None] * region_prob
    return InstanceState(assignment, regions, torch.tensor([[3., -3.]] * slots, requires_grad=True),
                          torch.tensor([3., 3., -3.][:slots], requires_grad=True),
                          torch.zeros(slots, 4), torch.zeros(slots, 2, 4))


def _supervised_only(**kwargs):
    return LossConfig(structure_weight=0, observation_weight=0, role_weight=0,
                      region_compactness_weight=0, region_entropy_weight=0, **kwargs)


def test_rectangular_hungarian_is_exact_not_greedy():
    cost = torch.tensor([[1., 2., 30.], [1.1, 20., 30.]])
    rows, cols = linear_sum_assignment(cost)
    optimum = min(sum(float(cost[r, c]) for r, c in enumerate(choice))
                  for choice in itertools.permutations(range(3), 2))
    assert float(cost[rows, cols].sum()) == pytest.approx(optimum)
    tr, tc = linear_sum_assignment(cost.T)
    assert float(cost.T[tr, tc].sum()) == pytest.approx(optimum)
    empty_rows, empty_cols = linear_sum_assignment(torch.empty(0, 3))
    assert empty_rows.numel() == empty_cols.numel() == 0


def test_set_loss_is_slot_permutation_invariant_and_unknown_stays_supervised():
    scene, targets = _scene_and_targets()
    targets = replace(targets, instance_classes=torch.tensor([0, -1]))
    state = _state(targets)
    criterion = JointInstanceCriterion(_supervised_only())
    original = criterion(nn.Identity(), scene, targets, state)
    permutation = torch.tensor([2, 0, 1])
    shifted = replace(state, assignment=torch.cat((state.assignment[:, :1], state.assignment[:, 1:][:, permutation]), -1),
                      regions=state.regions[:, permutation], class_logits=state.class_logits[permutation],
                      existence_logits=state.existence_logits[permutation])
    permuted = criterion(nn.Identity(), scene, targets, shifted)
    assert torch.allclose(original["total"], permuted["total"])
    assert int(original["matched_instances"]) == 2
    assert int(original["unknown_class_instances"]) == 1
    original["total"].backward()
    assert state.assignment.grad[targets.instance_ids == 2].abs().sum() > 0
    assert torch.equal(state.assignment.grad[-1], torch.zeros_like(state.assignment.grad[-1]))
    # Missing class supervision cannot erase the object or turn it into bg.
    bad = state.assignment.detach().clone()
    bad[targets.instance_ids == 2] = torch.tensor([0.97, 0.01, 0.01, 0.01])
    assert criterion(nn.Identity(), scene, targets, replace(state, assignment=bad))["assignment"] > original["assignment"]


def test_insufficient_capacity_is_explicit_and_all_ignore_does_not_teach_background():
    scene, targets = _scene_and_targets()
    state = _state(targets)
    too_small = replace(state, assignment=state.assignment[:, :2],
                        class_logits=state.class_logits[:1], existence_logits=state.existence_logits[:1])
    with pytest.raises(ValueError, match="exceed.*slots"):
        hungarian_match(too_small, targets)
    ignored = replace(targets, instance_ids=torch.full_like(targets.instance_ids, -1))
    losses = JointInstanceCriterion(_supervised_only())(nn.Identity(), scene, ignored, state)
    assert float(losses["total"]) == 0


def test_chunked_regularization_preserves_full_scene_values_and_gradients():
    scene, targets = _scene_and_targets()
    scene = replace(scene, xyz=scene.xyz.double(), rays=replace(scene.rays, weight=scene.rays.weight.double()))
    state = _state(targets)
    generator = torch.Generator().manual_seed(17)
    regions = torch.rand(10, 3, 2, generator=generator, dtype=torch.double)
    regions[:, 2] = 0  # An empty region/object must remain numerically harmless.
    regions[0, 1] = 0
    dense_regions = regions.clone().requires_grad_()
    chunk_regions = regions.clone().requires_grad_()
    visible = gaussian_visibility(scene)
    visible = visible / visible.max().clamp_min(1e-6)
    joint = dense_regions * visible[:, None, None]
    mass = joint.sum(0)
    centres = torch.einsum("nkr,nd->krd", joint, scene.xyz) / mass[..., None].clamp_min(1e-6)
    second = torch.einsum("nkr,n->kr", joint, scene.xyz.square().sum(-1))
    within = (second - mass * centres.square().sum(-1)).clamp_min(0).sum(-1)
    ownership = joint.sum(-1)
    object_mass = ownership.sum(0)
    centre = ownership.T @ scene.xyz / object_mass[:, None].clamp_min(1e-6)
    total = (ownership.T @ scene.xyz.square().sum(-1) - object_mass * centre.square().sum(-1)).clamp_min(0)
    valid = (object_mass > 1e-6) & (total > 1e-6)
    dense_compactness = (within[valid] / total[valid].clamp_min(1e-6)).mean()
    region_mass = dense_regions.sum(-1, keepdim=True)
    conditional = torch.where(region_mass > 0, dense_regions / region_mass.clamp_min(torch.finfo(torch.double).tiny),
                              torch.full_like(dense_regions, 0.5))
    entropy = -(conditional * conditional.clamp_min(1e-6).log()).sum(-1)
    dense_entropy = (entropy * ownership).sum() / ownership.sum().clamp_min(1e-6)
    actual = region_regularization(scene, replace(state, assignment=state.assignment.double(), regions=chunk_regions),
                                   point_chunk_size=3)
    expected = (dense_compactness, dense_entropy)
    for value, reference in zip(actual, expected):
        assert torch.allclose(value, reference, atol=1e-12, rtol=1e-10)
    sum(actual).backward()
    sum(expected).backward()
    assert torch.isfinite(chunk_regions.grad).all()
    assert torch.allclose(chunk_regions.grad, dense_regions.grad, atol=1e-12, rtol=1e-9)


def test_chunked_supervision_preserves_dense_matching_loss_and_gradients():
    scene, targets = _scene_and_targets()
    state = _state(targets)
    probabilities = state.assignment.detach().double()
    probabilities[0, 1] = 1e-8  # A weak target slot still needs a recovery gradient.
    dense = probabilities.clone().requires_grad_()
    chunked = probabilities.clone().requires_grad_()
    config = _supervised_only(existence_weight=0, class_weight=0, point_chunk_size=3)
    match = hungarian_match(replace(state, assignment=chunked), targets, config)
    dense_match = hungarian_match(replace(state, assignment=dense), targets,
                                  replace(config, point_chunk_size=len(dense)))
    assert torch.equal(match.slots, dense_match.slots)
    assert torch.equal(match.instance_ids, dense_match.instance_ids)
    weights = (targets.instance_ids >= 0).to(dense)
    expected_ids = torch.zeros_like(targets.instance_ids)
    for slot, instance_id in zip(match.slots, match.instance_ids):
        expected_ids[targets.instance_ids == instance_id] = slot + 1
    floored = dense.clamp_min(config.eps)
    ce = -(dense.clamp_min(torch.finfo(dense.dtype).tiny).log().gather(1, expected_ids[:, None]).squeeze(1) * weights).sum() / weights.sum()
    gt = (targets.instance_ids[:, None] == match.instance_ids[None]).to(dense)
    pred = floored[:, match.slots + 1]
    intersection = (pred * gt * weights[:, None]).sum(0)
    denominator = ((pred + gt) * weights[:, None]).sum(0)
    dice = (1 - (2 * intersection + config.eps) / (denominator + config.eps)).mean()
    expected = ce + dice
    actual = JointInstanceCriterion(config)(nn.Identity(), scene, targets, replace(state, assignment=chunked))["total"]
    assert torch.allclose(actual, expected, atol=1e-12, rtol=1e-10)
    actual.backward()
    expected.backward()
    assert torch.allclose(chunked.grad, dense.grad, atol=1e-12, rtol=1e-10)
    assert int(expected_ids[0]) == 1
    assert float(chunked.grad[0, 1]) < -1e6


def test_structure_negatives_only_change_visible_points_and_include_same_class_swap():
    scene, targets = _scene_and_targets()
    state = _state(targets)
    match = hungarian_match(state, targets)
    positive = ground_truth_assignment(state, targets, match)
    examples = list(structural_counterexamples(scene, targets, state, match))
    assert {item.kind for item in examples} == {
        "visible_region_deletion", "visible_region_split", "neighbour_attachment", "equal_count_boundary_swap"}
    for item in examples:
        assert (gaussian_visibility(scene)[item.changed_points] > 0).all()
        assert (targets.instance_ids[item.changed_points] > 0).all()
        assert 3 not in item.changed_points.tolist()  # Occluded GT is unknown, never a deletion negative.
        assert torch.equal(item.assignment.sum(-1), torch.ones(len(item.point_indices)))
        assert len(item.point_indices) < len(scene.xyz)
        assert item.assignment.shape[1] <= 3  # Local object(s), never every model slot.
        assert (targets.instance_ids[item.point_indices] > 0).all()
        assert item.source == "training_instance_annotations_and_observed_ray_contributions"
        if item.neighbour_instance_id is not None:
            assert item.same_class_neighbour
        if item.kind == "equal_count_boundary_swap":
            assert item.removed_points.numel() == item.added_points.numel()
            assert item.assignment[:, 1].sum() == positive[:, item.slot + 1].sum()


def test_no_visible_object_does_not_generate_missing_part_negatives():
    scene, targets = _scene_and_targets()
    empty_rays = replace(scene.rays, ray_index=torch.empty(0, dtype=torch.long),
                         gaussian_index=torch.empty(0, dtype=torch.long), weight=torch.empty(0),
                         residual=torch.empty(0), view_index=torch.empty(0, dtype=torch.long))
    scene = replace(scene, rays=empty_rays)
    state = _state(targets)
    assert list(structural_counterexamples(scene, targets, state, hungarian_match(state, targets))) == []


def test_role_loss_supervises_prior_without_overwriting_posterior():
    scene, targets = _scene_and_targets()
    scene = replace(scene, observations=[ObservationGroup("prompt", "view", torch.tensor([0, 1]),
                    torch.tensor([[1., 0.], [1., 1.]]), torch.zeros(2, 3))])
    labels = torch.tensor([[0., 1., 0., 0.], [1., 0., 0., 0.]])
    targets = replace(targets, role_labels={"prompt": labels})
    class RolePrior(nn.Module):
        def __init__(self):
            super().__init__()
            self.logits = nn.Parameter(torch.zeros(2, 4))
        def role_supervision_loss(self, observed_scene, supervised_labels):
            assert observed_scene is scene
            return -(supervised_labels["prompt"] * self.logits.log_softmax(-1)).sum(-1).mean()
    model = nn.Module()
    model.observation_model = RolePrior()
    state = _state(targets)
    posterior = {"prompt": torch.tensor([0., 0., 0., 1.])}
    state.diagnostics["role_posteriors"] = posterior
    config = replace(_supervised_only(), role_weight=1, auto_role_labels=False)
    losses = JointInstanceCriterion(config)(model, scene, targets, state)
    losses["total"].backward()
    assert model.observation_model.logits.grad.abs().sum() > 0
    assert state.diagnostics["role_posteriors"] is posterior


def test_actual_model_has_cpu_training_step_with_set_and_structure_gradients(monkeypatch):
    from category_priors.joint_instance.model import JointInstanceConfig, JointInstanceModel
    torch.manual_seed(17)
    scene, targets = _scene_and_targets()
    model = JointInstanceModel(JointInstanceConfig(input_dim=2, num_classes=2, num_objects=3,
                               num_regions=2, hidden_dim=8, iterations=1, point_chunk_size=4))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    state = model(scene)
    structure_score = model.structure_score
    scored_shapes = []

    def tracked_score(local_scene, local_state, **kwargs):
        scored_shapes.append(local_state.regions.shape)
        assert local_scene.features.shape == (len(local_scene.xyz), 0)
        assert kwargs["point_features"].shape[0] == len(local_scene.xyz)
        assert kwargs["visibility"].shape == (len(local_scene.xyz),)
        result = structure_score(local_scene, local_state, **kwargs)
        # The cached encoding is the only feature input. Reinstating even a
        # DINO-width raw feature matrix cannot change the counterfactual score.
        with torch.no_grad():
            full_features = local_scene.features.new_full((len(local_scene.xyz), 392), 7.)
            reference = structure_score(replace(local_scene, features=full_features), local_state, **kwargs)
        assert torch.allclose(result, reference)
        return result

    monkeypatch.setattr(model, "structure_score", tracked_score)
    losses = JointInstanceCriterion(LossConfig(role_weight=0))(model, scene, targets, state)
    assert int(losses["structural_examples"]) > 0
    assert torch.isfinite(losses["total"])
    losses["total"].backward()
    assert scored_shapes and all(points < len(scene.xyz) and objects <= 2
                                 for points, objects, _ in scored_shapes)
    structure_gradients = [parameter.grad for parameter in model.structure.parameters() if parameter.grad is not None]
    assert structure_gradients and sum(float(value.abs().sum()) for value in structure_gradients) > 0
    assert all(torch.isfinite(value).all() for value in structure_gradients)
    before = model.class_head[-1].weight.detach().clone()
    optimizer.step()
    assert not torch.equal(before, model.class_head[-1].weight)


def test_frozen_unknown_instances_survive_roundtrip_and_geometric_denominator(tmp_path):
    scene, targets = _scene_and_targets()
    targets = replace(targets, instance_classes=torch.tensor([0, -1]))
    state = _state(targets)
    state.class_logits = torch.zeros_like(state.class_logits)
    frozen = freeze_predictions(state, scene_id=scene.scene_id,
                                physical_scene_id=scene.physical_scene_id, class_threshold=0.8)
    assert frozen.class_ids.tolist() == [-1, -1, -1]
    assert set(frozen.instance_ids.tolist()) == {0, 1, 2}
    saved = save_frozen_predictions(frozen, tmp_path / "outputs.npz")
    loaded = load_frozen_predictions(saved)
    state.assignment.detach().zero_()  # Snapshot is independent of later model updates.
    assert torch.equal(loaded.instance_ids, frozen.instance_ids)
    metrics = evaluate_predictions(loaded, targets)
    assert metrics["gt_instances"] == 2
    assert metrics["unknown_class_gt_instances"] == 1
    assert metrics["unknown_class_prediction_instances"] == 2
    assert metrics["mean_matched_iou"] == 1
    assert metrics["thresholds"]["0.5"]["recall"] == 1
    assert metrics["protocol"].endswith("not_official_ap")


def test_paired_evaluation_reports_merges_losses_and_unknown_classes():
    targets = SceneTargets(torch.tensor([1, 1, 2, 2, 0, -1]), torch.tensor([0, -1]))
    baseline = FrozenPredictions(torch.tensor([1, 1, 2, 2, 0, 3]),
                                  torch.tensor([0, -1, 1]), torch.ones(3), "same_scene", "same_physical")
    merged = FrozenPredictions(torch.tensor([1, 1, 1, 1, 0, 0]), torch.tensor([0]),
                                torch.ones(1), "same_scene", "same_physical")
    report = evaluate_paired_predictions(baseline, merged, targets)
    assert report["baseline"]["ignored_only_prediction_instances"] == 1
    assert report["updated"]["merged_prediction_count"] == 1
    assert report["updated"]["gt_instances"] == 2
    assert report["updated"]["thresholds"]["0.5"]["recall"] == 0.5
    assert report["lost"] == 1
    assert report["delta_mean_iou"] == -0.75
    split = FrozenPredictions(torch.tensor([1, 2, 3, 3, 0, 0]), torch.tensor([0, 0, -1]), torch.ones(3))
    assert evaluate_predictions(split, targets)["split_gt_count"] == 1


def test_scannet_export_keeps_slot_ids_separate_from_official_semantics(tmp_path):
    frozen = FrozenPredictions(torch.tensor([1, 2, 0, 1]), torch.tensor([1, -1]),
                                torch.tensor([0.8, 0.6]), "scene0001_00", "scene0001")
    # Explicit official-ID mapping: contiguous class 1 maps to semantic ID 1163.
    index = torch.tensor([3, 1, -1, 0, 2])
    path = export_scannet200(frozen, tmp_path, label_ids=[1, 1163], point_indices=index)
    lines = [row.split() for row in path.read_text().splitlines()]
    assert [int(row[1]) for row in lines] == [1163, 0]
    assert (tmp_path / lines[0][0]).read_text().splitlines() == ["1", "0", "0", "1", "0"]
    assert (tmp_path / lines[1][0]).read_text().splitlines() == ["0", "1", "0", "0", "0"]
    sidecar = json.loads((tmp_path / "scene0001_00.predictions.json").read_text())
    assert sidecar["num_vertices"] == 5
    assert sidecar["instances"][1]["class_id"] == -1
    assert "official" in sidecar["evaluation"]
    with pytest.raises(ValueError, match="mapping"):
        export_scannet200(frozen, tmp_path, label_ids=[1])
