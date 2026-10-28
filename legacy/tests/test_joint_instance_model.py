"""Mechanism checks for joint inference; these are not segmentation results."""
from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")

from category_priors.joint_instance.model import JointInstanceConfig, JointInstanceModel
from category_priors.joint_instance.structure import ClassStructure, gaussian_visibility, summarize_geometry
from category_priors.joint_instance.types import InstanceState, ObservationResult, RayBundle, SceneInput


def make_scene():
    torch.manual_seed(13)
    xyz = torch.tensor([[0.01, 0.01, 0.01], [0.02, 0.02, 0.02],
                        [0.09, 0.01, 0.01], [0.10, 0.03, 0.02],
                        [0.50, 0.01, 0.01], [0.52, 0.04, 0.03],
                        [0.58, 0.02, 0.01], [0.60, 0.03, 0.03]])
    count = len(xyz)
    return SceneInput("unit", "unit", xyz, torch.randn(count, 5),
        RayBundle(torch.arange(count), torch.arange(count), torch.full((count,), 0.8),
                  torch.full((count,), 0.2), torch.arange(count) % 2))


def make_model(observation=None, chunk=3):
    torch.manual_seed(27)
    return JointInstanceModel(JointInstanceConfig(input_dim=5, num_classes=3, num_objects=3,
        num_regions=2, hidden_dim=16, iterations=2, point_chunk_size=chunk), observation)


class ControlledObservation(torch.nn.Module):
    def __init__(self, gain):
        super().__init__()
        self.gain = torch.nn.Parameter(torch.tensor(float(gain)))
        self.calls = 0

    def evaluate(self, scene, state):
        self.calls += 1
        k, r = state.regions.shape[1:]
        object_pattern = state.assignment.new_zeros(k, 2)
        object_pattern[0, 0] = 1
        region_pattern = state.assignment.new_zeros(k, r, 2)
        region_pattern[0, 0, 1] = 1
        return ObservationResult(state.assignment.sum() * 0,
            object_pattern * self.gain, region_pattern * self.gain, {}, {})


def test_all_gaussians_have_free_conserved_object_and_region_memberships():
    scene = make_scene()
    model = make_model()
    state = model(scene)
    assert state.assignment.shape == (8, 4)
    assert state.regions.shape == (8, 3, 2)
    torch.testing.assert_close(state.assignment.sum(-1), torch.ones(8))
    torch.testing.assert_close(state.regions.sum(-1), state.assignment[:, 1:])
    # These two points occupy the same encoder voxel; it is not a fixed atom.
    assert not torch.allclose(state.assignment[0], state.assignment[1])
    state.assignment[:, 1].sum().backward()
    assert model.point_encoder[0].weight.grad.abs().sum() > 0
    assert all(parameter is not scene.xyz for parameter in model.parameters())
    assert scene.xyz.grad is None


def test_observation_messages_change_assignments_on_every_iteration():
    scene = make_scene()
    zero_observation = ControlledObservation(0)
    positive_observation = ControlledObservation(3)
    baseline = make_model(zero_observation)
    changed = make_model(positive_observation)
    first, second = baseline(scene), changed(scene)
    assert zero_observation.calls == baseline.config.iterations + 1
    assert positive_observation.calls == changed.config.iterations + 1
    assert not torch.allclose(first.assignment, second.assignment, atol=1e-6, rtol=1e-6)
    second.assignment[:, 1].sum().backward()
    assert positive_observation.gain.grad is not None
    assert positive_observation.gain.grad.abs() > 1e-7


def test_voxel_neighbours_exchange_information_without_freezing_points():
    scene = make_scene()
    model = make_model()
    original = model.encode_points(scene)
    features = scene.features.clone()
    features[2] += torch.tensor([3., -2., 1., 4., -3.])  # adjacent voxel to point zero
    adjacent = model.encode_points(replace(scene, features=features))
    assert not torch.allclose(original[0], adjacent[0], atol=1e-6, rtol=1e-6)
    # Far feature changes cannot alter an unchanged point's local encoder field.
    far_features = scene.features.clone()
    far_features[7] += 5
    far = model.encode_points(replace(scene, features=far_features))
    torch.testing.assert_close(original[0], far[0])


def test_empty_slots_do_not_force_a_point_into_every_object():
    model = make_model()
    with torch.no_grad():
        model.existence_head.weight.zero_(); model.existence_head.bias.fill_(-80)
        model.background_head.weight.zero_(); model.background_head.bias.zero_()
    state = model(make_scene())
    assert state.assignment[:, 1:].amax() < 1e-20
    assert torch.isfinite(state.diagnostics["structure_scores"]).all()


def test_binding_interventions_share_components_and_preserve_semantic_logits():
    scene, model = make_scene(), make_model()
    state = model(scene)
    sharp = replace(state, class_logits=torch.tensor([[25., -25., -25.]]).expand(3, -1))
    prior = torch.tensor([0.1, 0.2, 0.7])
    model.set_class_prior(prior)
    category, confidence = model.structure.routing(sharp, "category", model.class_prior)
    shuffled, _ = model.structure.routing(sharp, "shuffled", model.class_prior, torch.tensor([2, 0, 1]))
    fixed, _ = model.structure.routing(sharp, "fixed", model.class_prior)
    binding = model.structure.class_component_distribution()
    assert confidence.min() > 0.99
    assert binding.shape == (3, 6)
    torch.testing.assert_close(binding.sum(-1), torch.ones(3))
    torch.testing.assert_close(category, binding[0:1].expand(3, -1))
    torch.testing.assert_close(shuffled, binding[2:3].expand(3, -1))
    assert category[:, :2].sum(-1).min() > .99
    assert (category[:, :2] > .49).all()  # A confident class keeps multiple modes.
    torch.testing.assert_close(fixed, (prior @ binding)[None].expand(3, -1))
    changed_semantics = replace(sharp, class_logits=sharp.class_logits.flip(-1))
    fixed_again, _ = model.structure.routing(changed_semantics, "fixed", model.class_prior)
    torch.testing.assert_close(fixed, fixed_again)
    unknown, _ = model.structure.routing(sharp, "category", model.class_prior,
                                         class_probs=torch.zeros(3, 3))
    generic, _ = model.structure.routing(sharp, "generic", model.class_prior)
    torch.testing.assert_close(unknown, generic)
    torch.testing.assert_close(sharp.class_logits, torch.tensor([[25., -25., -25.]]).expand(3, -1))


def test_relation_and_scale_ablation_remove_the_actual_geometric_channels():
    scene = make_scene()
    regions = torch.zeros(8, 1, 2)
    regions[:4, 0, 0] = 1; regions[4:, 0, 1] = 1
    visibility = gaussian_visibility(scene)
    original = summarize_geometry(scene.xyz, regions, visibility, chunk_size=3)
    ablated = summarize_geometry(scene.xyz, regions, visibility, chunk_size=3,
                                 destroy_scale=True, destroy_relations=True)
    assert not torch.equal(original.values, ablated.values)
    assert ablated.weights.sum() < original.weights.sum()
    node = ablated.values[:, :22].reshape(1, 2, 11)
    assert torch.count_nonzero(node[..., :6]) == 0
    assert torch.count_nonzero(ablated.values[:, 22:]) == 0
    # Changing a relative placement is visible without changing point counts.
    moved = scene.xyz.clone(); moved[4:, 1] += 0.7
    displaced = summarize_geometry(moved, regions, visibility, chunk_size=3)
    assert not torch.allclose(original.values[:, 22:-1], displaced.values[:, 22:-1])
    repartitioned = torch.zeros_like(regions)
    repartitioned[::2, 0, 0] = 1; repartitioned[1::2, 0, 1] = 1
    different_parts = summarize_geometry(scene.xyz, repartitioned, visibility, chunk_size=3)
    # Identical whole-object points and bbox, different internal relationships.
    torch.testing.assert_close(regions.sum(-1), repartitioned.sum(-1))
    assert not torch.allclose(original.values[:, 22:-1], different_parts.values[:, 22:-1])


def test_counterfactual_scores_recompute_memberships_and_are_differentiable_compatibilities():
    scene, model = make_scene(), make_model()
    state = model(scene)
    original = model.structure_score(scene, state)
    membership = state.assignment.detach().clone().requires_grad_(True)
    retained = torch.ones_like(membership)
    retained[:4, 1] = 0
    altered = membership * retained
    altered = torch.cat((1 - altered[:, 1:].sum(-1, keepdim=True), altered[:, 1:]), -1)
    score = model.structure_score(scene, state, assignment=altered)
    assert torch.all(score <= 1e-6)
    assert not torch.allclose(score[0], original[0])
    (-score.sum()).backward()
    assert torch.isfinite(membership.grad).all()
    assert membership.grad.abs().sum() > 0
    assert model.structure.component_mean.grad.abs().sum() > 0


def test_chunking_preserves_the_same_scene_inference():
    scene = make_scene()
    small, large = make_model(chunk=2), make_model(chunk=64)
    large.load_state_dict(small.state_dict())
    first, second = small(scene), large(scene)
    torch.testing.assert_close(first.assignment, second.assignment, atol=3e-5, rtol=3e-5)
    torch.testing.assert_close(first.regions, second.regions, atol=3e-5, rtol=3e-5)


def test_binding_intervention_can_hold_the_entire_semantic_trajectory_fixed():
    scene, model = make_scene(), make_model()
    trajectory = [torch.tensor([[25., -25., -25.]]).expand(3, -1)
                  for _ in range(model.config.iterations + 1)]
    with torch.no_grad():
        model.structure.component_mean[:2].zero_()
        model.structure.component_mean[2:4].fill_(2)
        model.structure.component_mean[4:].fill_(-2)
        model.structure.class_to_component_logits.mul_(5)
    reference = model(scene, class_trajectory=trajectory)
    changed = model(scene, structure_mode="shuffled", class_permutation=torch.tensor([2, 0, 1]),
                    class_trajectory=reference.diagnostics["class_trajectory"])
    torch.testing.assert_close(reference.class_logits, changed.class_logits)
    for first, second in zip(reference.diagnostics["class_trajectory"], changed.diagnostics["class_trajectory"]):
        torch.testing.assert_close(first.softmax(-1), second.softmax(-1))
    assert not torch.allclose(reference.assignment, changed.assignment, atol=1e-6, rtol=1e-6)
    assert changed.diagnostics["semantic_output_source"] == "reference_class_trajectory"


def test_point_block_checkpoint_preserves_forward_and_parameter_gradients():
    scene = make_scene()
    recomputed = make_model()
    ordinary = JointInstanceModel(replace(recomputed.config, checkpoint_point_blocks=False,
                                          checkpoint_iterations=False))
    ordinary.load_state_dict(recomputed.state_dict())
    first, second = recomputed(scene), ordinary(scene)
    torch.testing.assert_close(first.assignment, second.assignment)
    torch.testing.assert_close(first.regions, second.regions)
    ownership_weight = torch.arange(first.assignment.numel()).reshape_as(first.assignment).float()
    region_weight = torch.arange(first.regions.numel()).reshape_as(first.regions).float().sin()
    for state in (first, second):
        loss = (state.assignment * ownership_weight).mean() + (state.regions * region_weight).mean()
        loss.backward()
    for (name, before), (other_name, after) in zip(recomputed.named_parameters(), ordinary.named_parameters()):
        assert name == other_name
        if before.grad is None or after.grad is None:
            assert before.grad is None and after.grad is None, name
        else:
            torch.testing.assert_close(before.grad, after.grad, atol=2e-5, rtol=2e-4, msg=name)
    assert recomputed.structure.component_mean.grad.abs().sum() > 0


def test_structural_descriptor_preserves_gravity_relations_without_world_yaw():
    xyz = make_scene().xyz.double()
    regions = torch.zeros(8, 1, 2, dtype=torch.float64)
    regions[:4, 0, 0] = 1; regions[4:, 0, 1] = 1
    angle = torch.tensor(.731, dtype=torch.float64)
    c, s = angle.cos(), angle.sin()
    rotation = torch.stack((torch.stack((c, -s, c * 0)),
                            torch.stack((s, c, c * 0)), xyz.new_tensor([0., 0., 1.])))
    original = summarize_geometry(xyz, regions, torch.ones(8, dtype=torch.float64), chunk_size=3)
    rotated = summarize_geometry(xyz @ rotation.T + xyz.new_tensor([4., -7., 3.]),
                                 regions, torch.ones(8, dtype=torch.float64), chunk_size=3)
    torch.testing.assert_close(original.values, rotated.values, atol=2e-8, rtol=2e-7)
    torch.testing.assert_close(original.weights, rotated.weights)
    raised = xyz.clone(); raised[4:, 2] += .3
    changed_height = summarize_geometry(raised, regions, torch.ones(8, dtype=torch.float64))
    # Rotation invariance does not erase signed gravity or part relations.
    assert not torch.allclose(original.values[:, 22:-1], changed_height.values[:, 22:-1])


def test_one_confident_class_can_support_two_modes_without_accepting_their_average():
    regions = torch.zeros(8, 1, 2)
    regions[:4, 0, 0] = 1; regions[4:, 0, 1] = 1
    jitter = torch.tensor([[-.05, -.03, -.02], [.05, -.03, .02],
                           [-.05, .03, .02], [.05, .03, -.02]])
    def description(separation):
        xyz = torch.cat((jitter + torch.tensor([-separation, 0., 0.]),
                         jitter + torch.tensor([separation, 0., 0.])))
        return summarize_geometry(xyz, regions, torch.ones(8))
    first, second, intermediate = [description(distance) for distance in (1., 3., 2.)]
    structure = ClassStructure(num_classes=1, num_regions=2, hidden_dim=4, num_components=2)
    with torch.no_grad():
        structure.component_mean.copy_(torch.cat((first.values, second.values)))
        structure.component_log_scale.fill_(-4)
        structure.class_to_component_logits.zero_()
    state = InstanceState(torch.tensor([[0., 1.]]).expand(8, -1), regions,
        torch.zeros(1, 1), torch.ones(1), torch.zeros(1, 4), torch.zeros(1, 2, 4))
    results = [structure(geometry, state, mode="category", class_prior=torch.ones(1))
               for geometry in (first, second, intermediate)]
    for result in results:
        torch.testing.assert_close(result["routing"], torch.tensor([[.5, .5]]))
        assert result["category_confidence"].item() == 1
    assert results[0]["component_posterior"].argmax(-1).item() == 0
    assert results[1]["component_posterior"].argmax(-1).item() == 1
    assert min(result["scores"].item() for result in results[:2]) > results[2]["scores"].item() + 1
    (-results[0]["scores"].sum()).backward()
    assert structure.class_to_component_logits.grad.abs().sum() > 0
