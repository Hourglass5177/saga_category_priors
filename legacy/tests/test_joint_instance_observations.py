import math
from itertools import combinations

import pytest

torch = pytest.importorskip("torch")

from category_priors.joint_instance.observations import (
    ObservationRoleModel, infer_training_role_labels, _DetachedParentRegions,
)
from category_priors.joint_instance.rendering import (
    PinholeCamera, project_assignments, project_memberships,
    rasterize_gaussians, validate_ray_bundle,
)
from category_priors.joint_instance.types import (
    InstanceState, ObservationGroup, RayBundle, SceneInput, SceneTargets,
)


def identity_rays(n):
    ids = torch.arange(n, dtype=torch.long)
    return RayBundle(ids, ids.clone(), torch.ones(n), torch.zeros(n), torch.zeros(n, dtype=torch.long))


def test_part_exterior_gradient_stays_finite_at_tiny_joint_mass():
    mass = torch.tensor([0., 1e-40, 1e-30, 1e-20, 1., .3])[:, None, None]
    regions = (mass * torch.tensor([.1, .2, .3, .4])).requires_grad_()
    parent = mass.clone().requires_grad_()
    weights = torch.tensor([-.7, 1.3, .2, -1.1]).expand_as(regions)
    actual = _DetachedParentRegions.apply(regions, parent)
    total = regions.sum(-1, keepdim=True)
    legacy = parent.detach() * (regions / torch.where(total > 0, total, torch.ones_like(total)))
    assert torch.equal(actual, legacy)
    (actual * weights).sum().backward()
    assert torch.isfinite(regions.grad).all()
    assert parent.grad is None
    reference = regions.detach().double().requires_grad_()
    reference_total = reference.sum(-1, keepdim=True)
    expected = parent.detach().double() * (reference / torch.where(
        reference_total > 0, reference_total, torch.ones_like(reference_total)))
    (expected * weights.double()).sum().backward()
    torch.testing.assert_close(regions.grad, reference.grad.float(), rtol=2e-5, atol=1e-6)


def test_part_exterior_gradient_matches_unfused_normal_and_empty_rows():
    torch.manual_seed(31)
    regions = torch.rand(8193, 2, 4, dtype=torch.float64)
    regions[0] = 0.
    regions.requires_grad_()
    reference = regions.detach().clone().requires_grad_()
    parent = torch.rand(8193, 2, 1, dtype=torch.float64)
    weights = torch.randn_like(regions)
    actual = _DetachedParentRegions.apply(regions, parent)
    total = reference.sum(-1, keepdim=True)
    expected = parent * (reference / torch.where(total > 0, total, torch.ones_like(total)))
    (actual * weights).sum().backward()
    (expected * weights).sum().backward()
    assert torch.equal(actual, expected)
    torch.testing.assert_close(regions.grad, reference.grad, rtol=1e-12, atol=1e-12)


def scene_with_masks(masks, *, ray_bundle=None, n=None, features=None):
    masks = torch.as_tensor(masks, dtype=torch.float32)
    if masks.ndim == 1:
        masks = masks[None]
    rays = ray_bundle or identity_rays(masks.shape[1])
    n = n or masks.shape[1]
    group = ObservationGroup("prompt-a", "view-a", torch.arange(masks.shape[1]), masks,
                             torch.zeros((masks.shape[0], 2)) if features is None else features)
    return SceneInput("test", "test", torch.zeros(n, 3), torch.zeros(n, 2), rays, [group])


def state_for(assignment, regions):
    assignment = torch.as_tensor(assignment, dtype=torch.float32)
    regions = torch.as_tensor(regions, dtype=torch.float32)
    k, r = regions.shape[1:]
    return InstanceState(assignment, regions, torch.zeros(k, 2), torch.zeros(k),
                         torch.zeros(k, 2), torch.zeros(k, r, 2))


def force_role(model, role):
    with torch.no_grad():
        model.role_head[-1].weight.zero_()
        model.role_head[-1].bias.fill_(-30.)
        model.role_head[-1].bias[role] = 30.
    return model


def camera():
    return PinholeCamera(torch.eye(4), torch.tensor([[1., 0., 1.], [0., 1., 1.], [0., 0., 1.]]), 3, 3)


def test_low_dominance_contributors_still_explain_foreground():
    # Every contributor is below the old maximum/total >= 0.5 criterion.
    rays = RayBundle(torch.zeros(4, dtype=torch.long), torch.arange(4), torch.full((4,), .2),
                     torch.tensor([.2]), torch.zeros(1, dtype=torch.long))
    assignment = torch.tensor([[0., 1.]]).expand(4, 2)
    projection = project_assignments(rays, assignment)
    assert projection.objects.item() == pytest.approx(.8)
    assert projection.residual.item() == pytest.approx(.2)
    torch.testing.assert_close(projection.conservation_mass, torch.ones(1))


def test_background_and_residual_are_distinct_physical_channels():
    rays = RayBundle(torch.tensor([0, 0]), torch.tensor([0, 1]), torch.tensor([.3, .4]),
                     torch.tensor([.3]), torch.tensor([0]))
    projection = project_assignments(rays, torch.eye(2))
    torch.testing.assert_close(projection.all_channels, torch.tensor([[.3, .4, .3]]))
    with pytest.raises(ValueError, match="conserve"):
        validate_ray_bundle(RayBundle(rays.ray_index, rays.gaussian_index, rays.weight,
                                       torch.tensor([.1]), rays.view_index))


def test_reference_rasterizer_composites_every_depth_including_across_chunks():
    xyz = torch.tensor([[0., 0., 2.], [0., 0., 3.]], requires_grad=True)
    covariance = torch.eye(3).repeat(2, 1, 1) * .1
    opacity = torch.tensor([.8, .5], requires_grad=True)
    rays = rasterize_gaussians(xyz, covariance, opacity, [camera()], [torch.tensor([[1., 1.]])],
                               gaussian_chunk_size=1, ray_chunk_size=1)
    per_gaussian = project_memberships(rays, torch.eye(2))
    torch.testing.assert_close(per_gaussian, torch.tensor([[.8, .1]]))
    torch.testing.assert_close(rays.residual, torch.tensor([.1]))
    rays.weight.sum().backward()
    torch.testing.assert_close(opacity.grad, torch.tensor([.5, .2]))
    assert xyz.grad is not None and torch.isfinite(xyz.grad).all()


def test_rasterizer_chunks_preserve_mass_and_covariance_gradients():
    xyz = torch.tensor([[.1, .1, 2.], [-.2, .1, 3.]], requires_grad=True)
    covariance = (torch.eye(3).repeat(2, 1, 1)*.1).requires_grad_()
    opacity = torch.tensor([.4, .6], requires_grad=True)
    pixels = [torch.tensor([[1., 1.], [0., 0.], [2., 1.]])]
    a = rasterize_gaussians(xyz, covariance, opacity, [camera()], pixels,
                            gaussian_chunk_size=1, ray_chunk_size=1)
    b = rasterize_gaussians(xyz, covariance, opacity, [camera()], pixels,
                            gaussian_chunk_size=8, ray_chunk_size=8)
    torch.testing.assert_close(project_memberships(a, torch.eye(2)), project_memberships(b, torch.eye(2)))
    torch.testing.assert_close(a.residual, b.residual)
    a.weight.sum().backward()
    assert covariance.grad is not None and torch.isfinite(covariance.grad).all()
    assert covariance.grad.abs().sum() > 0


def test_near_camera_anisotropic_float32_covariance_does_not_discard_splat():
    # Its tiny eigenvalue cannot survive float32 perspective projection.
    covariance = torch.tensor([[[1e20, 1e20, 0.], [1e20, 1e20, 0.], [0., 0., 1e-8]]])
    rays = rasterize_gaussians(torch.tensor([[0., 0., .001]]), covariance, torch.tensor([.7]),
                               [camera()], [torch.tensor([[1., 1.]])])
    assert rays.gaussian_index.tolist() == [0]
    torch.testing.assert_close(rays.weight, torch.tensor([.7]))
    torch.testing.assert_close(rays.residual, torch.tensor([.3]))


def test_fully_occluded_rear_splat_and_behind_camera_have_no_visible_evidence():
    rays = rasterize_gaussians(torch.tensor([[0., 0., 2.], [0., 0., 3.], [0., 0., -1.]]),
                               torch.eye(3).repeat(3, 1, 1), torch.tensor([1., .9, .8]),
                               [camera()], [torch.tensor([[1., 1.]])])
    torch.testing.assert_close(project_memberships(rays, torch.eye(3)), torch.tensor([[1., 0., 0.]]))
    assert rays.residual.item() == 0.


def test_duplicate_alternatives_in_one_prompt_do_not_add_votes():
    original = scene_with_masks([[1., 0.], [0., 1.]])
    duplicated = scene_with_masks([[1., 0.], [1., 0.], [0., 1.], [1., 0.]])
    state = state_for([[0., 1.], [0., 1.]], [[[.8, .2]], [[.1, .9]]])
    model = ObservationRoleModel(feature_dim=2)
    a, b = model.evaluate(original, state), model.evaluate(duplicated, state)
    torch.testing.assert_close(a.loss, b.loss)
    torch.testing.assert_close(a.object_messages, b.object_messages)
    torch.testing.assert_close(a.region_messages, b.region_messages)
    torch.testing.assert_close(a.role_posteriors["prompt-a"], b.role_posteriors["prompt-a"])
    assert b.diagnostics["group_details"]["prompt-a"]["alternatives"] == 2


def test_duplicate_group_record_is_still_one_observation():
    scene = scene_with_masks([[1., 0.]])
    state = state_for([[0., 1.], [0., 1.]], [[[1., 0.]], [[0., 1.]]])
    model = ObservationRoleModel(feature_dim=2)
    first = model.evaluate(scene, state)
    scene.observations.append(scene.observations[0])
    repeated = model.evaluate(scene, state)
    torch.testing.assert_close(first.loss, repeated.loss)
    assert repeated.diagnostics["groups"] == 1


def test_part_outside_mask_does_not_send_parent_background_evidence():
    scene = scene_with_masks([[1., 0.]])
    state = state_for([[0., 1.], [0., 1.]], [[[1., 0.]], [[0., 1.]]])
    model = force_role(ObservationRoleModel(feature_dim=2, noise_prior=0.), 1)
    result = model.evaluate(scene, state)
    assert result.role_posteriors["prompt-a"][1] > .999
    assert result.object_messages[0, 1] < 1e-10
    # Both observed halves continue to belong to their parent.
    torch.testing.assert_close(state.assignment[:, 1], torch.ones(2))


def test_part_exterior_loss_updates_child_without_shrinking_parent():
    scene = scene_with_masks([[1., 0.]])
    parent_logits = torch.tensor([[0., 1.], [0., 1.]], requires_grad=True)
    child_logits = torch.tensor([[[2., -2.]], [[.7, -.7]]], requires_grad=True)
    assignment = parent_logits.softmax(-1)
    regions = assignment[:, 1:, None] * child_logits.softmax(-1)
    state = state_for(assignment, regions)
    model = force_role(ObservationRoleModel(feature_dim=2, noise_prior=0.), 1)
    result = model.evaluate(scene, state)
    result.loss.backward()
    # The positive pixel still recruits its parent; the exterior cannot delete it.
    assert parent_logits.grad[0, 1] < -1e-5
    assert parent_logits.grad[1].abs().max() < 1e-7
    # Exterior evidence must still reach the latent child assignment.
    assert child_logits.grad[1].abs().max() > 1e-5


def test_merged_observation_explains_multiple_objects_without_merging_identity():
    scene = scene_with_masks([[1., 1.]])
    state = state_for([[0., 1., 0.], [0., 0., 1.]],
                      [[[1., 0.], [0., 0.]], [[0., 0.], [0., 1.]]])
    before = state.assignment.clone()
    model = force_role(ObservationRoleModel(feature_dim=2, noise_prior=0.), 2)
    result = model.evaluate(scene, state)
    assert result.role_posteriors["prompt-a"][2] > .999
    torch.testing.assert_close(state.assignment, before)
    assert result.object_messages.shape == (2, 2)
    assert result.object_messages[:, 1].max() == 0.


def test_candidate_mismatch_cannot_recalibrate_noise_prior():
    scene = scene_with_masks([[1., 0.]])
    good = state_for([[0., 1.], [1., 0.]], [[[1., 0.]], [[0., 0.]]])
    bad = state_for([[1., 0.], [0., 1.]], [[[0., 0.]], [[0., 1.]]])
    model = ObservationRoleModel(feature_dim=2, noise_prior=.07)
    original_prior = model.noise_prior.clone()
    a, b = model.evaluate(scene, good), model.evaluate(scene, bad)
    torch.testing.assert_close(model.noise_prior, original_prior)
    torch.testing.assert_close(a.diagnostics["group_details"]["prompt-a"]["role_prior"],
                               b.diagnostics["group_details"]["prompt-a"]["role_prior"])


def test_observation_loss_and_feedback_messages_remain_differentiable():
    scene = scene_with_masks([[1., 0., 1.]])
    logits = torch.tensor([[0., 1., -1.], [0., -.5, .5], [0., .3, -.3]], requires_grad=True)
    region_logits = torch.randn(3, 2, 2, generator=torch.Generator().manual_seed(9), requires_grad=True)
    assignment = logits.softmax(-1)
    regions = assignment[:, 1:, None]*region_logits.softmax(-1)
    state = state_for(assignment, regions)
    model = ObservationRoleModel(feature_dim=2)
    result = model.evaluate(scene, state)
    (result.loss + .1*result.object_messages.sum()+.1*result.region_messages.sum()).backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    assert region_logits.grad is not None and torch.isfinite(region_logits.grad).all()
    assert logits.grad.abs().sum() > 0 and region_logits.grad.abs().sum() > 0


def test_unrepresented_ray_mass_does_not_demand_hallucinated_members():
    rays = RayBundle(torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.long),
                     torch.empty(0), torch.ones(2), torch.zeros(2, dtype=torch.long))
    scene = scene_with_masks([[1., 0.]], ray_bundle=rays)
    state = state_for([[0., 1.], [0., 1.]], [[[1., 0.]], [[0., 1.]]])
    result = ObservationRoleModel(feature_dim=2).evaluate(scene, state)
    torch.testing.assert_close(result.object_messages, torch.zeros(1, 2))
    torch.testing.assert_close(result.region_messages, torch.zeros(1, 2, 2))
    assert result.loss.item() == pytest.approx(torch.log(torch.tensor(2.)).item())


def test_empty_observations_return_shape_correct_zero_messages():
    scene = scene_with_masks([[1., 0.]])
    scene.observations = []
    state = state_for([[0., 1.], [0., 1.]], [[[1., 0.]], [[0., 1.]]])
    result = ObservationRoleModel(feature_dim=2).evaluate(scene, state)
    assert result.loss.item() == 0.
    assert result.object_messages.shape == (1, 2)
    assert result.region_messages.shape == (1, 2, 2)


def role_training_example():
    scene = scene_with_masks([[1., 1., 0., 0.], [1., 0., 0., 0.],
                              [1., 1., 1., 0.], [0., 0., 0., 1.]])
    targets = SceneTargets(torch.tensor([1, 1, 2, 0]), torch.tensor([0, 0]))
    return scene, targets


def test_training_gt_derives_whole_partial_merged_and_noise_roles():
    scene, targets = role_training_example()
    labels = infer_training_role_labels(scene, targets)
    torch.testing.assert_close(labels["prompt-a"], torch.eye(4))


def test_gt_role_coverage_includes_visible_outside_crop_not_occluded_mass():
    scene = scene_with_masks([[1., 1.]])
    scene.observations[0].ray_indices = torch.tensor([0])
    scene.observations[0].masks = torch.tensor([[1.]])
    targets = SceneTargets(torch.tensor([1, 1]), torch.tensor([0]))
    assert infer_training_role_labels(scene, targets)["prompt-a"].argmax() == 1
    scene.rays = RayBundle(torch.tensor([0]), torch.tensor([0]), torch.tensor([1.]),
                           torch.tensor([0., 1.]), torch.tensor([0, 0]))
    assert infer_training_role_labels(scene, targets)["prompt-a"].argmax() == 0


def test_ignored_training_surface_is_not_a_noise_label():
    scene = scene_with_masks([[1., 1.]])
    labels = infer_training_role_labels(scene, SceneTargets(torch.tensor([-1, -1]), torch.empty(0, dtype=torch.long)))
    assert labels["prompt-a"].sum() == 0


def test_sampling_can_miss_real_foreground_without_providing_negative_evidence():
    scene = scene_with_masks([[0., 0.]])
    targets = SceneTargets(torch.tensor([1, 1]), torch.tensor([0]))
    assert infer_training_role_labels(scene, targets)["prompt-a"].sum() == 0
    state = state_for([[0., 1.], [0., 1.]], [[[1., 0.]], [[0., 1.]]])
    result = ObservationRoleModel(feature_dim=2).evaluate(scene, state)
    assert result.loss.item() == 0.
    assert result.object_messages.abs().sum() == 0
    assert result.region_messages.abs().sum() == 0
    assert result.diagnostics["uninformative_groups"] == ["prompt-a"]


def test_empty_sampled_alternative_does_not_reward_an_empty_explanation():
    scene = scene_with_masks([[1., 0.]])
    missed = scene_with_masks([[1., 0.], [0., 0.]])
    state = state_for([[0., 1.], [0., 1.]], [[[1., 0.]], [[0., 1.]]])
    model = ObservationRoleModel(feature_dim=2)
    a, b = model.evaluate(scene, state), model.evaluate(missed, state)
    torch.testing.assert_close(a.loss, b.loss)
    torch.testing.assert_close(a.object_messages, b.object_messages)


def test_noise_calibration_can_freeze_while_role_classifier_learns():
    scene, targets = role_training_example()
    model = ObservationRoleModel(feature_dim=2)
    labels = infer_training_role_labels(scene, targets)
    calibration = model.calibrate([(scene, labels)])
    assert calibration["noise_prior"] == pytest.approx(.25)
    model.freeze_calibration(freeze_classifier=False)
    loss = model.role_supervision_loss(scene, targets)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.role_head[-1].bias.grad is not None
    with pytest.raises(RuntimeError, match="frozen"):
        model.calibrate([(scene, labels)])


def test_group_checkpoint_preserves_loss_feedback_and_gradients():
    scene = scene_with_masks([[1., 0., 1.], [0., 1., 0.]])
    scene.observations.append(ObservationGroup("prompt-b", "view-a", torch.tensor([0, 1]),
                              torch.tensor([[0., 1.]]), torch.zeros(1, 2)))
    template = ObservationRoleModel(feature_dim=2)
    outputs = []
    for enabled in (False, True):
        model = ObservationRoleModel(feature_dim=2, checkpoint_groups=enabled)
        model.load_state_dict(template.state_dict())
        logits = torch.tensor([[0., 1., -1.], [0., -.5, .5], [0., .3, -.3]], requires_grad=True)
        child_logits = torch.randn(3, 2, 2, generator=torch.Generator().manual_seed(8), requires_grad=True)
        assignment = logits.softmax(-1)
        state = state_for(assignment, assignment[:, 1:, None]*child_logits.softmax(-1))
        result = model.evaluate(scene, state)
        (result.loss + .1*result.object_messages.square().sum() +
         .1*result.region_messages.square().sum()).backward()
        outputs.append([result.loss, result.object_messages, result.region_messages,
                        logits.grad, child_logits.grad,
                        *(parameter.grad for parameter in model.parameters())])
    for eager, recomputed in zip(*outputs):
        torch.testing.assert_close(eager, recomputed)


def test_final_evaluate_checkpoint_does_not_retain_hypothesis_by_pixel_tensors():
    scene = scene_with_masks([[1., 0., 1., 0., 1., 0., 1.]])
    assignment = torch.full((7, 4), .25, requires_grad=True)
    regions = assignment[:, 1:, None].expand(-1, -1, 3) / 3
    state = state_for(assignment, regions)
    # K=3, R=3: 3 whole + 3*6 part subsets + 3 merged = 24 hypotheses.
    retained = []
    for enabled in (False, True):
        shapes = []
        def pack(tensor):
            shapes.append(tuple(tensor.shape))
            return tensor
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
            result = ObservationRoleModel(feature_dim=2, checkpoint_groups=enabled).evaluate(scene, state)
        assert torch.isfinite(result.loss)
        retained.append((24, 7) in shapes)
    assert retained == [True, False]


def _scalar_observation_reference(model, scene, state):
    """Small identity-ray oracle retaining the original per-hypothesis sums."""
    group = scene.observations[0]
    masks, objects, child = group.masks, state.assignment[:, 1:], state.regions
    k, r = child.shape[1:]
    total = child.sum(-1, keepdim=True)
    negative_child = objects[:, :, None].detach() * child / total
    visible = state.assignment.sum(-1)
    hypotheses = [(0, (parent,), ()) for parent in range(k)]
    hypotheses += [(1, (parent,), subset) for parent in range(k)
                   for size in range(1, r) for subset in combinations(range(r), size)]
    hypotheses += [(2, parents, ()) for parents in combinations(range(k), 2)]
    counts = [sum(role == i for role, _, _ in hypotheses) for i in range(3)]
    prior = model.role_log_priors(group.features)
    values, masses = [], []
    for role, parents, subset in hypotheses:
        mass = (child[:, parents[0], list(subset)].sum(-1) if role == 1
                else objects[:, list(parents)].sum(-1))
        negative_mass = (negative_child[:, parents[0], list(subset)].sum(-1) if role == 1 else mass)
        likelihood = (masks * mass.clamp(1e-6, 1-1e-6).log() +
                      (1-masks) * torch.log1p(-negative_mass.clamp(1e-6, 1-1e-6))).mean(-1)
        values.append(prior[:, role] - math.log(counts[role]) + model.likelihood_scale*likelihood)
        masses.append(mass)
    values.append(prior[:, 3] - model.likelihood_scale*math.log(2.))
    joint = torch.stack(values, 1) - math.log(masks.shape[0])
    evidence = torch.logsumexp(joint.flatten(), 0)
    posterior = (joint-evidence).exp()
    object_messages = objects.new_zeros(k, 2)
    region_messages = objects.new_zeros(k, r, 2)
    for h, (role, parents, subset) in enumerate(hypotheses):
        responsibility = posterior[:, h]
        if role == 1:
            parent = parents[0]
            missing_parent = masks @ (visible-objects[:, parent]).clamp_min(0) / masks.shape[1]
            object_messages[parent, 0] = object_messages[parent, 0] + (responsibility*missing_parent).sum()
            selected = child[:, parent, list(subset)]
            share = (selected+1e-8)/(selected.sum(-1, keepdim=True)+1e-8*len(subset))
            positive = masks @ (share*(objects[:, parent]-masses[h]).clamp_min(0)[:, None]) / masks.shape[1]
            negative = (1-masks) @ negative_child[:, parent, list(subset)] / masks.shape[1]
            for j, region in enumerate(subset):
                region_messages[parent, region, 0] = region_messages[parent, region, 0] + (responsibility*positive[:, j]).sum()
                region_messages[parent, region, 1] = region_messages[parent, region, 1] + (responsibility*negative[:, j]).sum()
        else:
            selected = objects[:, list(parents)]
            share = (selected+1e-8)/(selected.sum(-1, keepdim=True)+1e-8*len(parents))
            positive = masks @ (share*(visible-masses[h]).clamp_min(0)[:, None]) / masks.shape[1]
            negative = (1-masks) @ selected / masks.shape[1]
            for j, parent in enumerate(parents):
                object_messages[parent, 0] = object_messages[parent, 0] + (responsibility*positive[:, j]).sum()
                object_messages[parent, 1] = object_messages[parent, 1] + (responsibility*negative[:, j]).sum()
    return -evidence, object_messages, region_messages


def test_vectorized_hypotheses_match_scalar_values_and_gradients():
    scene = scene_with_masks([[1., 0., 1., 0.], [0., 1., 1., 0.]])
    template = ObservationRoleModel(feature_dim=2)
    outputs = []
    for scalar in (True, False):
        model = ObservationRoleModel(feature_dim=2)
        model.load_state_dict(template.state_dict())
        logits = torch.randn(4, 4, generator=torch.Generator().manual_seed(3), requires_grad=True)
        child_logits = torch.randn(4, 3, 3, generator=torch.Generator().manual_seed(4), requires_grad=True)
        assignment = logits.softmax(-1)
        state = state_for(assignment, assignment[:, 1:, None]*child_logits.softmax(-1))
        if scalar:
            loss, objects, regions = _scalar_observation_reference(model, scene, state)
        else:
            result = model.evaluate(scene, state)
            loss, objects, regions = result.loss, result.object_messages, result.region_messages
        (loss + .1*objects.square().sum() + .1*regions.square().sum()).backward()
        outputs.append([loss, objects, regions, logits.grad, child_logits.grad,
                        *(parameter.grad for parameter in model.parameters())])
    for scalar, vectorized in zip(*outputs):
        torch.testing.assert_close(scalar, vectorized, atol=2e-7, rtol=2e-5)


def test_prepared_observations_preserve_repeated_gradients_and_invalidate_edits():
    scene = scene_with_masks([[1., 0., 1.], [1., 0., 1.], [0., 1., 0.]])
    model = ObservationRoleModel(feature_dim=2)
    assignment = torch.tensor([[.1, .9], [.2, .8], [.3, .7]])

    def evaluate(cache):
        model.cache_prepared_groups = cache
        regions = (assignment[:, 1:, None] * torch.tensor([.6, .4])).requires_grad_()
        state = state_for(assignment, regions)
        result = model.evaluate(scene, state)
        value = result.loss + result.object_messages.sum() + result.region_messages.sum()
        gradients = torch.autograd.grad(value, (regions, *model.parameters()), allow_unused=True)
        return value.detach(), gradients

    baseline = evaluate(False)
    for _ in range(2):
        cached = evaluate(True)
        torch.testing.assert_close(cached[0], baseline[0], rtol=0, atol=0)
        for a, b in zip(cached[1], baseline[1]):
            if a is None:
                assert b is None
            else:
                torch.testing.assert_close(a, b, rtol=0, atol=0)
    scene.observations[0].masks[0, 0] = .25
    cached, baseline = evaluate(True), evaluate(False)
    torch.testing.assert_close(cached[0], baseline[0], rtol=0, atol=0)
    scene.observations[0].masks[0, 0] = -1
    with pytest.raises(ValueError, match="mask values"):
        evaluate(True)


def test_prepared_observations_preserve_outer_checkpoint_recomputation():
    from category_priors.joint_instance.model import JointInstanceConfig, JointInstanceModel
    torch.manual_seed(31)
    scene = scene_with_masks([[1., 0., 1.], [0., 1., 0.]])
    scene.xyz = torch.randn(3, 3)
    model = JointInstanceModel(JointInstanceConfig(2, 2, num_objects=2, num_regions=2,
                               hidden_dim=8, iterations=2), ObservationRoleModel(feature_dim=2))
    gradients, losses = [], []
    for cache in (False, True):
        model.zero_grad(set_to_none=True)
        model.observation_model.cache_prepared_groups = cache
        state = model(scene)
        loss = state.assignment.square().sum() + state.regions.square().sum() + state.diagnostics['observation_loss']
        loss.backward()
        losses.append(loss.detach())
        gradients.append([None if p.grad is None else p.grad.clone() for p in model.parameters()])
    torch.testing.assert_close(losses[0], losses[1], rtol=0, atol=0)
    for a, b in zip(*gradients):
        if a is None:
            assert b is None
        else:
            torch.testing.assert_close(a, b, rtol=0, atol=0)
