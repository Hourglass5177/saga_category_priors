"""Missing evidence must not delete objects or manufacture background labels."""
from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")

from category_priors.joint_instance.augmentation import augment_evidence
from category_priors.joint_instance.losses import JointInstanceCriterion, LossConfig
from category_priors.joint_instance.observations import ObservationRoleModel
from category_priors.joint_instance.rendering import project_assignments
from category_priors.joint_instance.types import InstanceState, ObservationGroup, RayBundle, SceneInput, SceneTargets


@pytest.mark.parametrize("rectangles", [False, True])
def test_common_ray_dropout_preserves_contributors_and_observation_domains(rectangles):
    count = 12
    rays = RayBundle(torch.arange(count).repeat_interleave(2),
        torch.stack((torch.arange(count), (torch.arange(count) + 1) % count), -1).flatten(),
        torch.tensor([.6, .3]).repeat(count), torch.full((count,), .1),
        torch.arange(count) // 6)
    groups = []
    for view in range(2):
        domain = torch.arange(view * 6, (view + 1) * 6)
        groups.extend([
            ObservationGroup(f"{view}-whole", str(view), domain, torch.ones(1, 6), torch.zeros(2)),
            ObservationGroup(f"{view}-alternatives", str(view), domain,
                torch.tensor([[1., 1., 1., 1., 1., 1.], [1., 1., 0., 0., 0., 0.]]),
                torch.zeros(2, 2), torch.tensor([.4, .6])),
        ])
    metadata = {"ray_pixels": [[x, y] for _ in range(2) for y in range(2) for x in range(3)],
                "view_image_sizes": [[3, 2], [3, 2]]} if rectangles else {}
    # prepare_scene declares these keys as null for geometry/RGB-only inputs.
    metadata.update(feature_source="geometry_rgb_only", dense_feature_slice=None,
                    dense_support_index=None)
    scene = SceneInput("synthetic", "synthetic", torch.arange(count * 3).reshape(count, 3).float(),
                       torch.ones(count, 2), rays, groups, metadata)
    torch.manual_seed(19)
    changed = augment_evidence(scene, view_dropout=0., ray_dropout=.5)
    torch.manual_seed(19)
    repeated = augment_evidence(scene, view_dropout=0., ray_dropout=.5)
    assert changed.xyz is scene.xyz and changed.features is scene.features
    assert 0 < changed.rays.num_rays < count
    assert torch.unique(changed.rays.view_index).numel() == 2
    torch.testing.assert_close(changed.rays.gaussian_index, repeated.rays.gaussian_index)
    old_rays = changed.rays.gaussian_index[::2]
    torch.testing.assert_close(changed.rays.ray_index, torch.arange(len(old_rays)).repeat_interleave(2))
    torch.testing.assert_close(changed.rays.weight, torch.tensor([.6, .3]).repeat(len(old_rays)))
    torch.testing.assert_close(changed.rays.residual, rays.residual[old_rays])
    assignment = torch.full((count, 3), 1 / 3)
    projected = project_assignments(changed.rays, assignment)
    torch.testing.assert_close(projected.conservation_mass, torch.ones(len(old_rays)))
    old_to_new = {int(old): new for new, old in enumerate(old_rays)}
    expected = {}
    for original in groups:
        columns = torch.tensor([int(ray) in old_to_new for ray in original.ray_indices])
        subset = original.masks[:, columns]
        if columns.any() and not ((original.masks > 0).any(-1) & ~(subset > 0).any(-1)).any():
            expected[original.group_id] = (original, columns, subset)
    assert {group.group_id for group in changed.observations} == set(expected)
    for group in changed.observations:
        original, columns, subset = expected[group.group_id]
        torch.testing.assert_close(group.masks, subset)
        torch.testing.assert_close(group.ray_indices,
            torch.tensor([old_to_new[int(ray)] for ray in original.ray_indices[columns]]))
        assert group.features is original.features
        assert group.alternative_weights is original.alternative_weights
    assert scene.rays.num_rays == 12 and len(scene.observations) == 4
    if rectangles:
        assert changed.metadata["ray_pixels"] == [metadata["ray_pixels"][int(i)] for i in old_rays]
        assert len(scene.metadata["ray_pixels"]) == 12
    extreme = augment_evidence(scene, view_dropout=1., ray_dropout=1.)
    assert extreme.rays.num_rays == 1 and torch.unique(extreme.rays.view_index).numel() == 1


def test_invisible_training_instance_keeps_its_foreground_target_without_negative_observation():
    rays = RayBundle(torch.arange(2), torch.arange(2), torch.full((2,), .8),
                     torch.full((2,), .2), torch.arange(2))
    groups = [ObservationGroup(str(i), str(i), torch.tensor([i]), torch.ones(1, 1), torch.zeros(2))
              for i in range(2)]
    scene = SceneInput("synthetic", "synthetic", torch.tensor([[0., 0., 0.], [1., 0., 0.]]),
                       torch.zeros(2, 2), rays, groups)
    torch.manual_seed(31)
    changed = augment_evidence(scene, view_dropout=1., ray_dropout=0.)
    observed = int(changed.rays.gaussian_index[0])
    missing = 1 - observed
    assert len(changed.observations) == 1 and changed.observations[0].group_id == str(observed)
    logits = torch.tensor([[0., 4., -4.], [0., -4., 4.]], requires_grad=True)
    assignment = logits.softmax(-1)
    state = InstanceState(assignment, assignment[:, 1:, None], torch.tensor([[5., -5.], [-5., 5.]]),
                          torch.ones(2), torch.zeros(2, 4), torch.zeros(2, 1, 4))
    observation = ObservationRoleModel(feature_dim=2).evaluate(changed, state)
    observation.loss.backward(retain_graph=True)
    torch.testing.assert_close(logits.grad[missing], torch.zeros(3))
    logits.grad.zero_()
    targets = SceneTargets(torch.tensor([1, 2]), torch.tensor([0, 1]))
    config = LossConfig(dice_weight=0, existence_weight=0, class_weight=0, observation_weight=0,
        role_weight=0, structure_weight=0, region_compactness_weight=0, region_entropy_weight=0)
    values = JointInstanceCriterion(config)(torch.nn.Identity(), changed, targets, state)
    values["total"].backward()
    assert int(values["matched_instances"]) == 2
    assert logits.grad[missing, 0] > 0  # Optimization reduces background probability.
    assert logits.grad[missing, missing + 1] < 0  # The original instance remains supervised.
    torch.testing.assert_close(targets.instance_ids, torch.tensor([1, 2]))


def test_dropped_view_cannot_survive_in_lifted_semantic_features():
    rays = RayBundle(torch.tensor([0, 0, 1, 1]), torch.tensor([0, 2, 1, 2]),
        torch.tensor([.5, .25, .5, .25]), torch.tensor([.25, .25]), torch.tensor([0, 1]))
    ray_features = torch.tensor([[10., 20.], [30., 40.]])
    features = torch.tensor([[.1, .2, .3, 10., 20., 1.], [.4, .5, .6, 30., 40., 1.],
                             [.7, .8, .9, 20., 30., 1.]])
    scene = SceneInput("synthetic", "synthetic", torch.zeros(3, 3), features, rays,
        metadata={"feature_source": "dense_frozen_images", "dense_feature_slice": [3, 5],
                  "dense_support_index": 5}, ray_features=ray_features)
    torch.testing.assert_close(scene.to("cpu").ray_features, ray_features)
    torch.manual_seed(31)
    changed = augment_evidence(scene, view_dropout=1., ray_dropout=0.)
    retained = int(changed.rays.view_index[0])
    missing = 1 - retained
    torch.testing.assert_close(changed.ray_features, ray_features[retained:retained + 1])
    torch.testing.assert_close(changed.features[retained, 3:5], ray_features[retained])
    torch.testing.assert_close(changed.features[2, 3:5], ray_features[retained])
    torch.testing.assert_close(changed.features[missing, 3:5], torch.zeros(2))
    assert changed.features[missing, 5] == 0
    assert changed.features[retained, 5] == changed.features[2, 5] == 1
    torch.testing.assert_close(changed.features[:, :3], features[:, :3])
    torch.testing.assert_close(scene.features[2, 3:5], torch.tensor([20., 30.]))
    assert changed.xyz is scene.xyz and changed.features is not scene.features
    assert changed.metadata["evidence_augmentation"]["feature_policy"] == "relift_retained_semantic_rays"
    legacy = replace(scene, ray_features=None, metadata={"feature_source": "frozen_saga_features"})
    with pytest.raises(ValueError, match="scene-trained SAGA"):
        augment_evidence(legacy, view_dropout=.2)
    with pytest.raises(ValueError, match="cached per-ray features"):
        augment_evidence(replace(scene, ray_features=None), view_dropout=.2)
