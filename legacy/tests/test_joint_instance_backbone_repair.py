"""Counterexamples behind the approved shared-backbone repair."""
import copy
import json
from dataclasses import replace
import numpy as np
import pytest
torch = pytest.importorskip("torch")

from category_priors.joint_instance.types import SceneInput, SceneTargets, RayBundle, ObservationGroup, InstanceState
from category_priors.joint_instance.repaired_observations import (RepairedObservationModel,
    responsibilities, spatial_messages, infer_role_labels)
from category_priors.joint_instance.full_image import FullImageCache, fingerprint
from category_priors.joint_instance.native_rendering import rasterize_native_gaussians
from category_priors.joint_instance.rendering import PinholeCamera
from category_priors.joint_instance.model import JointInstanceConfig, JointInstanceModel
from category_priors.joint_instance.augmentation import augment_evidence


def example(k=2, duplicate=False):
    mask = torch.tensor([[1., 1., 0., 0.], [0., 0., 1., 1.]])
    groups = [ObservationGroup("g0", "v0", torch.arange(4), mask[:1], torch.zeros(1, 8)),
              ObservationGroup("g1", "v0", torch.arange(4), mask[1:], torch.zeros(1, 8))]
    view = dict(indices=np.arange(4), mass=np.ones(4, np.float32), coverage=mask.T.numpy(),
                role_features=np.zeros((2, 12), np.float32), group_rows={"g0": [0], "g1": [1]})
    if duplicate:
        groups[0] = replace(groups[0], masks=mask[:1].repeat(2, 1), features=torch.zeros(2, 8))
        groups.append(replace(groups[0], group_id="duplicate"))
        view["group_rows"].update(g0=[0, 0], duplicate=[0, 0])
    scene = SceneInput("training", "training", torch.randn(4, 3), torch.randn(4, 3),
        RayBundle(torch.arange(4), torch.arange(4), torch.ones(4), torch.zeros(4), torch.zeros(4, dtype=torch.long)),
        groups, {"_full_image_statistics": [view]})
    assignment = torch.zeros(4, k+1)
    assignment[:2, 1], assignment[2:, 2] = .9, .9
    assignment[:, 0] = .1
    assignment.requires_grad_()
    regions = assignment[:, 1:, None].expand(-1, -1, 4)/4
    state = InstanceState(assignment, regions, torch.zeros(k, 2), torch.ones(k), torch.zeros(k, 4), torch.zeros(k, 4, 4))
    head = RepairedObservationModel(12)
    head.initialize_frequencies(torch.tensor([100., 0., 0., 0., 0.]))
    return scene, state, head


def test_empty_slots_do_not_dilute_quality_or_feedback_and_duplicates_do_not_vote():
    scene, state, head = example()
    a = head.evaluate(scene, state)
    scene32, state32, head32 = example(32, duplicate=True)
    head32.load_state_dict(head.state_dict())
    b = head32.evaluate(scene32, state32)
    torch.testing.assert_close(a.role_posteriors["g0"], b.role_posteriors["g0"])
    torch.testing.assert_close(a.diagnostics["point_messages"], b.diagnostics["point_messages"][:, :3])
    torch.testing.assert_close(a.loss, b.loss)
    assert torch.count_nonzero(b.diagnostics["point_messages"][:, 3:]) == 0
    fallback = responsibilities(torch.zeros(1, 32), torch.full((32,), -1000.))
    assert torch.isfinite(fallback).all() and fallback.sum() == 1


def test_background_and_ignored_labels_remain_distinct():
    scene, _, _ = example()
    labels = infer_role_labels(scene, SceneTargets(torch.tensor([0, 0, -1, -1]), torch.empty(0, dtype=torch.long)))
    assert labels["g0"].tolist() == [[0, 0, 0, 0, 1]]
    assert labels["g1"].sum() == 0


def test_local_mask_changes_spatial_message_and_next_assignment():
    scene, state, head = example()
    first = head.evaluate(scene, state).diagnostics["point_messages"]
    changed = copy.deepcopy(scene)
    changed.metadata["_full_image_statistics"][0]["coverage"][1] = [0, 0]
    second = head.evaluate(changed, state).diagnostics["point_messages"]
    assert not torch.equal(first[1], second[1])
    torch.testing.assert_close(first[[0, 2, 3]], second[[0, 2, 3]])
    model = JointInstanceModel(JointInstanceConfig(3, 2, num_objects=2, hidden_dim=4, iterations=2,
                                repair_backbone=True, checkpoint_iterations=False), head)
    enabled = model(scene).assignment
    head.disable_messages = True
    disabled = model(scene).assignment
    assert (enabled-disabled).abs().max() > 1e-4


def test_role_head_receives_only_role_supervision_gradients():
    scene, state, head = example()
    head.evaluate(scene, state).loss.backward()
    assert all(p.grad is None for p in head.role_head.parameters())
    labels = infer_role_labels(scene, SceneTargets(torch.tensor([1, 1, 0, 0]), torch.tensor([0])))
    head.role_supervision_loss(scene, labels).backward()
    assert head.role_head[-1].bias.grad.abs().sum() > 0


def test_part_exterior_does_not_delete_parent_and_merged_keeps_identities():
    coverage = torch.tensor([[1.], [0.]])
    resp = torch.tensor([[.4, .6]])
    for role_index in (1, 2):
        roles = torch.zeros(1, 5); roles[0, role_index] = 1
        msg, norm = spatial_messages(coverage, torch.ones(2), roles, resp, torch.ones(1))
        torch.testing.assert_close(msg[0, 1:], resp[0])
        assert msg[1].abs().sum() == 0
    scene, state, head = example()
    state.assignment.data[:, 1:] *= 1e-30
    result = head.evaluate(scene, state)
    result.loss.backward()
    assert torch.isfinite(state.assignment.grad).all()


def test_part_loss_exterior_gradient_cannot_delete_parent():
    from category_priors.joint_instance.observations import _DetachedParentRegions
    parent = torch.tensor([[.7], [.6]], requires_grad=True)
    conditional = torch.tensor([[[.6, .4]], [[.4, .6]]], requires_grad=True)
    child = parent[..., None] * conditional
    exterior = _DetachedParentRegions.apply(child, parent[..., None].detach())
    loss = RepairedObservationModel._mask_loss(parent, child, exterior, 1-parent[:, 0],
        torch.tensor([1., 0.]), torch.ones(1),
        (torch.eye(2), torch.tensor([[1., 0.]])), torch.tensor([0., 1., 0., 0., 0.]))
    loss.backward()
    assert abs(float(parent.grad[1])) < 1e-6
    assert conditional.grad[1].abs().sum() > 0


def test_compact_exterior_projection_matches_full_values_and_gradients():
    from category_priors.joint_instance.repaired_observations import project_exterior_children
    from category_priors.joint_instance.observations import _DetachedParentRegions
    from category_priors.joint_instance.rendering import project_memberships
    torch.manual_seed(7)
    logits = torch.randn(21, 4, requires_grad=True)
    assignment = logits.softmax(-1)
    region_logits = torch.randn(21, 3, 4, requires_grad=True)
    regions = assignment[:, 1:, None] * region_logits.softmax(-1)
    rays = RayBundle(torch.tensor([0, 0, 1, 1, 1]), torch.tensor([0, 8, 8, 9, 20]),
                     torch.tensor([.6, .3, .4, .2, .1]), torch.tensor([.1, .3]), torch.zeros(2, dtype=torch.long))
    reference = project_memberships(rays, _DetachedParentRegions.apply(regions, assignment[:, 1:, None].detach()).flatten(1)).reshape(2, 3, 4)
    actual = project_exterior_children(rays, regions, assignment)
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    probe = torch.randn_like(actual)
    ref_grad = torch.autograd.grad((reference*probe).sum(), (logits, region_logits), retain_graph=True)
    new_grad = torch.autograd.grad((actual*probe).sum(), (logits, region_logits))
    for a, b in zip(ref_grad, new_grad):
        torch.testing.assert_close(a, b, rtol=2e-6, atol=2e-7)


def test_initialization_copies_common_weights_but_not_optimizer_or_new_head(tmp_path):
    from category_priors.joint_instance.observations import ObservationRoleModel
    from category_priors.joint_instance.repair_training import initialize_model
    from dataclasses import asdict
    config = JointInstanceConfig(3, 2, num_objects=32, num_regions=4, hidden_dim=32, iterations=2, structure_mode="generic")
    source = JointInstanceModel(config, ObservationRoleModel())
    path = tmp_path / "source.pt"
    torch.save(dict(step=1000, training_scenes=["scene0191_00", "scene0119_00"], model_config=asdict(config),
                    model=source.state_dict(), observation_dim=8, optimizer={"sentinel": "must not be loaded"}), path)
    a, _ = initialize_model(path, False, None, "cpu")
    b, _ = initialize_model(path, True, [1, 2, 3, 4, 5], "cpu")
    for name, value in source.state_dict().items():
        torch.testing.assert_close(a.state_dict()[name], value, atol=0, rtol=0)
        if not name.startswith("observation_model."):
            torch.testing.assert_close(b.state_dict()[name], value, atol=0, rtol=0)
    expected = torch.tensor([2., 3., 4., 5., 6.])/20
    torch.testing.assert_close(b.observation_model.role_head(torch.zeros(1, 776)).softmax(-1)[0], expected)
    assert not torch.optim.AdamW(b.parameters()).state


def test_new_false_positive_report_uses_geometry_not_slot_names():
    from category_priors.joint_instance.evaluation import FrozenPredictions
    from experiments.joint_instance.report_repair import new_false_positives
    def pred(ids):
        return FrozenPredictions(torch.tensor(ids), torch.zeros(3, dtype=torch.long), torch.ones(3))
    def report(ids):
        return {"thresholds": {"0.5": {"false_positive_prediction_ids": ids}}}
    result = new_false_positives(pred([1, 1, 0, 0]), pred([2, 2, 3, 3]), report([1]), report([2, 3]))
    assert result["new_false_positive_ids"] == [3]
    assert not result["removed_false_positive_ids"]


def test_streaming_native_lift_matches_independent_chunked_recomputation():
    xyz = torch.tensor([[0., 0., 1.], [.1, .1, 1.2], [-.15, 0., 1.]])
    covariance = torch.eye(3).repeat(3, 1, 1)*.01
    opacity = torch.tensor([.7, .8, .5])
    camera = PinholeCamera(torch.eye(4), torch.tensor([[4.5, 0, 4.5], [0, 4.5, 4.5], [0, 0, 1.]]), 9, 9)
    dense, masks = torch.randn(81, 3), (torch.arange(81) % 3 == 0).float()[:, None]
    rays = rasterize_native_gaussians(xyz, covariance, opacity, [camera], principal_point_shift=False,
                                       ray_chunk_size=7, gaussian_chunk_size=1)
    expected = torch.zeros(3, 4)
    expected.index_add_(0, rays.gaussian_index, torch.cat((dense, masks), -1)[rays.ray_index]*rays.weight[:, None])
    actual = torch.zeros_like(expected)
    def sink(ri, gi, weight):
        actual.index_add_(0, gi, torch.cat((dense, masks), -1)[ri]*weight[:, None])
    empty = rasterize_native_gaussians(xyz, covariance, opacity, [camera], principal_point_shift=False,
                                      ray_chunk_size=19, gaussian_chunk_size=2, contribution_sink=sink)
    torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-6)
    assert empty.weight.numel() == 0


def test_full_cache_dropped_view_is_removed_and_unseen_points_stay_empty(tmp_path):
    scene, _, _ = example()
    scene.features.zero_()
    scene.metadata = dict(views=["a", "b"], dense_feature_slice=[0, 2], dense_support_index=2,
                          full_image_cache=str(tmp_path))
    scene.ray_features = torch.zeros(4, 2)
    scene.rays.view_index = torch.tensor([0, 0, 1, 1])
    for v in range(2):
        root = tmp_path / str(v); root.mkdir()
        for name, array in dict(indices=np.array([v]), mass=np.array([2.], np.float32),
                feature_sum=np.array([[2.+v, 4.+v]], np.float32), coverage=np.zeros((1, 0), np.float32),
                role_features=np.zeros((0, 12), np.float32)).items():
            np.save(root/(name+".npy"), array)
    (tmp_path / "cache.json").write_text(json.dumps(dict(schema="full_image_talpha_v1", scene_id=scene.scene_id,
                        xyz_sha256=fingerprint(scene.xyz.numpy()), views=[{}, {}])))
    cache = FullImageCache(tmp_path)
    both = cache.aggregate(scene, [0, 1])
    one = cache.aggregate(scene, [0])
    assert both.features[1, 2] == 1 and one.features[1].abs().sum() == 0
    assert both.features[2:].abs().sum() == 0
    torch.manual_seed(0)
    augmented = augment_evidence(scene, 1., 0.)
    assert augmented.metadata["full_image_views"] in ([0], [1])
    assert augmented.features[:, 2].sum() == 1
