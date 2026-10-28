"""Native scene formats and physical membership paths; large CUDA runs stay on L40."""
from __future__ import annotations

import io
import json
from pathlib import Path
import runpy
import struct
import sys
import zipfile
import zlib

import numpy as np
from PIL import Image
import pytest
import torch
from torch import nn

from category_priors.instance_formation.data import (
    camera_from_view, instance_class_map, load_scene_views, make_splits,
    physical_id, prepare_rgbd_scene, semantic_from_instances, taxonomy,
)
from category_priors.instance_formation.gaussians import GaussianState
from category_priors.instance_formation.model import InstanceFormationModel
from category_priors.instance_formation.rendering import GaussianRenderer, render_sparse_memberships
from category_priors.joint_instance.rendering import PinholeCamera, rasterize_gaussians


WORKSPACE = Path(__file__).resolve().parents[3]
UPSTREAM = WORKSPACE / '.agents/reference-code/20261027'


def _small_state(*, sh_degree=0, device='cpu'):
    # The middle point is behind the camera, so visible global IDs are [0, 2].
    return GaussianState(
        torch.tensor([[0., 0., 2.], [0., 0., -2.], [0., 0., 3.]], device=device),
        torch.full((3, 3), np.log(.3), device=device),
        torch.tensor([[1., 0., 0., 0.]] * 3, device=device),
        torch.logit(torch.tensor([.6, .8, .3], device=device)),
        torch.arange(3 * (sh_degree + 1) ** 2 * 3, device=device, dtype=torch.float32)
            .reshape(3, (sh_degree + 1) ** 2, 3) / 100,
        torch.tensor([201, 202, 207], device=device),
    )


def test_real_native_801399_point_ply_load_and_sampled_round_trip(tmp_path):
    """Read the original scene, preserving raw parameter values and DC SH."""
    from plyfile import PlyData
    path = WORKSPACE / 'SAGAViewerData/output_models/point_cloud/iteration_30000/point_cloud.ply'
    if not path.is_file():
        pytest.skip('Original local 801399-point SAGA PLY is required')
    vertex = PlyData.read(str(path))['vertex']
    state = GaussianState.from_ply(path)
    assert len(vertex) == len(state.means) == 801399
    assert state.sh_degree == 0  # This particular native export has DC only.
    indices = torch.tensor([0, 1, 15, 333, 12001, 205111, 400699, 700000, 801398])
    rows = indices.numpy()
    fields = {
        'means': ['x', 'y', 'z'],
        'log_scales': [f'scale_{i}' for i in range(3)],
        'rotations': [f'rot_{i}' for i in range(4)],
    }
    for name, columns in fields.items():
        expected = torch.from_numpy(np.column_stack([vertex[c][rows] for c in columns]))
        torch.testing.assert_close(getattr(state, name)[indices], expected, rtol=0, atol=0)
    torch.testing.assert_close(state.opacity_logits[indices], torch.from_numpy(vertex['opacity'][rows].copy()), rtol=0, atol=0)
    expected_dc = torch.from_numpy(np.column_stack([vertex[f'f_dc_{i}'][rows] for i in range(3)]))
    torch.testing.assert_close(state.sh[indices, 0], expected_dc, rtol=0, atol=0)
    torch.testing.assert_close(state.original_ids[indices], indices)
    state.reindex(indices)
    output = tmp_path / 'native_sample.ply'
    state.save_ply(output)
    restored = GaussianState.from_ply(output)
    for name, value in state.named_parameters():
        torch.testing.assert_close(getattr(restored, name), value, rtol=0, atol=0)


def test_high_order_sh_uses_native_channel_major_ply_layout(tmp_path):
    """The real local scene has no rest SH, so exercise those columns explicitly."""
    from plyfile import PlyData
    state = _small_state(sh_degree=3)
    output = tmp_path / 'higher_order.ply'
    state.save_ply(output)
    vertex = PlyData.read(str(output))['vertex']
    for channel in range(3):
        for coefficient in range(15):
            actual = torch.from_numpy(vertex[f'f_rest_{channel * 15 + coefficient}'].copy())
            torch.testing.assert_close(actual, state.sh[:, coefficient + 1, channel], rtol=0, atol=0)
    restored = GaussianState.from_ply(output)
    assert restored.sh_degree == 3
    torch.testing.assert_close(restored.sh, state.sh, rtol=0, atol=0)


def test_reindex_keeps_ancestry_and_retained_adam_moments_resets_children():
    state = _small_state(sh_degree=1)
    optimizer = torch.optim.Adam(state.optimizer_groups(), amsgrad=True)
    sum(parameter.square().sum() for parameter in state.parameters()).backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    old_parameters = dict(state.named_parameters())
    old_values = {name: value.detach().clone() for name, value in old_parameters.items()}
    old_moments = {name: {key: value.clone() for key, value in optimizer.state[p].items()}
                   for name, p in old_parameters.items()}
    keep, children = torch.tensor([2, 0]), torch.tensor([1, 1])
    child_means = torch.tensor([[.1, .2, 2.5], [-.1, -.2, 2.5]])
    parents = state.reindex(keep, children, optimizer=optimizer, child_means=child_means)
    torch.testing.assert_close(parents, torch.tensor([2, 0, 1, 1]))
    torch.testing.assert_close(state.original_ids, torch.tensor([207, 201, 202, 202]))
    for name, parameter in state.named_parameters():
        expected = old_values[name][parents].clone()
        if name == 'means':
            expected[len(keep):] = child_means
        torch.testing.assert_close(parameter, expected)
        assert old_parameters[name] not in optimizer.state
        assert any(parameter is p for group in optimizer.param_groups for p in group['params'])
        for key in ('exp_avg', 'exp_avg_sq', 'max_exp_avg_sq'):
            torch.testing.assert_close(optimizer.state[parameter][key][:len(keep)], old_moments[name][key][keep])
            assert torch.count_nonzero(optimizer.state[parameter][key][len(keep):]) == 0
        torch.testing.assert_close(optimizer.state[parameter]['step'], old_moments[name]['step'])
    sum(parameter.square().sum() for parameter in state.parameters()).backward()
    optimizer.step()
    assert all(torch.isfinite(parameter).all() for parameter in state.parameters())


def test_physical_sparse_projection_lifting_and_feature_query_gradients():
    """Actual CPU EWA rays feed the model's sampled-feature/membership path."""
    state = _small_state().requires_grad_(False)
    K = torch.diag(torch.tensor([4., 4., 1.]))
    camera = PinholeCamera(torch.eye(4), K, 3, 1, 0)
    pixels = torch.tensor([[0, 0], [1, 0], [2, 0]])
    rays = rasterize_gaussians(state.means, torch.diag_embed(state.scales.square()),
                              state.opacities, [camera], [pixels])
    # Independent projected covariance and front-to-back alpha calculation.
    variance = (4 * .3 / torch.tensor([2., 3.])).square() + .3
    alpha = torch.tensor([.6, .3])[None] * torch.exp(-.5 * pixels[:, :1].float().square() / variance)
    weights = torch.stack((alpha[:, 0], (1 - alpha[:, 0]) * alpha[:, 1]), -1)
    actual_weights = torch.zeros(3, 3).index_put((rays.ray_index, rays.gaussian_index), rays.weight, accumulate=True)
    torch.testing.assert_close(actual_weights[:, [0, 2]], weights)
    assert not actual_weights[:, 1].any()
    torch.testing.assert_close(rays.residual, 1 - weights.sum(-1))
    assert (weights[:, 1] > 0).all()  # The non-dominant contributor survives.

    maps = torch.tensor([[[.2, 1., 1.3]], [[1.1, .7, .3]]], requires_grad=True)
    embeddings = torch.tensor([[1.2, -.1], [-.3, 1.]], requires_grad=True)
    perception = dict(mask_features=[maps], mask_embeddings=embeddings,
                      pred_logits=torch.zeros(1, 2, 2), queries=torch.zeros(1, 2, 4))
    view = dict(true_shape=torch.tensor([1, 3]), camera_pose=torch.eye(4),
                camera_intrinsics=K, camera_id=0)
    model = InstanceFormationModel(nn.Identity(), mask_dim=2)
    prediction, combined, _ = model.form_memberships(perception, [view], state,
                                                    pixels=[pixels], ray_bundles=[rays])
    torch.testing.assert_close(prediction.gaussian_ids, torch.tensor([0, 2]))
    expected_maps = maps.detach().clone().requires_grad_()
    expected_embeddings = embeddings.detach().clone().requires_grad_()
    lifted = (weights.T @ expected_maps[:, 0].T) / weights.sum(0)[:, None]
    expected_logits = torch.cat((torch.zeros(2, 1), lifted @ expected_embeddings.T), -1)
    torch.testing.assert_close(prediction.logits, expected_logits)
    projected = render_sparse_memberships(combined, prediction.gaussian_ids, prediction.probabilities)
    expected_projection = weights @ expected_logits.softmax(-1)
    torch.testing.assert_close(projected, expected_projection)
    torch.testing.assert_close(projected.sum(-1), 1 - rays.residual)
    projected[:, 1].sum().backward()
    expected_projection[:, 1].sum().backward()
    torch.testing.assert_close(maps.grad, expected_maps.grad)
    torch.testing.assert_close(embeddings.grad, expected_embeddings.grad)
    assert maps.grad.abs().sum() > 0 and embeddings.grad.abs().sum() > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason='Actual gsplat sparse CUDA kernels are run on L40')
def test_actual_gsplat_sparse_contributors_equal_dense_feature_render():
    """No rasterizer stubs: match native sparse T*alpha against native dense rendering."""
    if (UPSTREAM / 'gsplat/gsplat/__init__.py').is_file():
        sys.path.insert(0, str(UPSTREAM / 'gsplat'))
    state = _small_state(device='cuda').requires_grad_(False)
    K = torch.tensor([[20., 0., 16.], [0., 20., 16.], [0., 0., 1.]], device='cuda')
    camera = PinholeCamera(torch.eye(4, device='cuda'), K, 32, 32, 0)
    pixels = torch.tensor([[16, 16], [12, 16], [17, 15], [0, 0]], device='cuda')
    renderer = GaussianRenderer()
    features = torch.tensor([[.1, .7, .2], [.3, .3, .4], [.2, .1, .7]], device='cuda', requires_grad=True)
    dense, dense_alpha, _ = renderer.render(state, camera, features)
    # Both visible Gaussians lie on the optical axis. Integer calibration
    # centers require a unique peak at (16,16), not the old four-pixel tie.
    assert int(dense_alpha.argmax()) == 16 * 32 + 16
    assert dense_alpha[16, 16] > dense_alpha[15, 15]
    torch.testing.assert_close(camera.intrinsics, K)
    rays = renderer.contributions(state, camera, pixels)
    ids = torch.unique(rays.gaussian_index, sorted=True)
    sparse = render_sparse_memberships(rays, ids, features[ids])
    torch.testing.assert_close(sparse, dense[pixels[:, 1], pixels[:, 0]], atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(1 - rays.residual, dense_alpha[pixels[:, 1], pixels[:, 0]], atol=2e-5, rtol=2e-5)
    assert set(rays.gaussian_index[rays.ray_index == 0].tolist()) == {0, 2}
    sparse[:, 1].sum().backward()
    assert features.grad[[0, 2], 1].min() > 0
    assert features.grad[1].abs().sum() == 0


def test_scannet200_raw_mapping_and_physical_scene_splits(tmp_path):
    """PNG object IDs and the 200-category TSV ID space are distinct from NYU40."""
    tax = taxonomy()
    official = WORKSPACE / 'saga/tmp/scannet-evaluator/3830fce7f8b2e48ef047ef7fd76ea5f62903f51c/BenchmarkScripts/ScanNet200/scannet200_constants.py'
    if official.is_file():
        constants = runpy.run_path(str(official))
        assert tax['label_ids'] == list(constants['VALID_CLASS_IDS_200'])
        assert tax['class_names'] == list(constants['CLASS_LABELS_200'])
    tsv = tmp_path / 'labels.tsv'
    tsv.write_text(f'id\traw_category\tnyu40id\n1\twall raw\t40\n{tax["label_ids"][-1]}\ttail raw\t1\n99999\tignored\t5\n', encoding='utf-8')
    aggregation = tmp_path / 'aggregation.json'
    aggregation.write_text(json.dumps({'segGroups': [
        dict(id=90, objectId=0, label='wall raw'), dict(id=91, objectId=8, label='tail raw'),
        dict(id=92, objectId=12, label='ignored'), dict(id=93, objectId=14, label='unmapped'),
    ]}), encoding='utf-8')
    mapping = instance_class_map(aggregation, tsv)
    assert mapping == {1: 0, 9: 199, 13: -1, 15: -1}
    np.testing.assert_array_equal(semantic_from_instances(np.array([[0, 1, 9, 13, 15, 77]]), mapping),
                                  [[-1, 0, 199, -1, -1, -1]])
    train = [f'scene{i:04d}_{j:02d}' for i in range(6) for j in range(2)]
    validation = ['scene0100_00', 'scene0100_01']
    split = make_splits(train, validation, development_count=2)
    reversed_split = make_splits(list(reversed(train)), validation, development_count=2)
    for key in ('train', 'development'):
        assert set(split[key]) == set(reversed_split[key])
    identities = {key: {physical_id(s) for s in split[key]} for key in ('train', 'development', 'evaluation')}
    assert len(identities['development']) == 2
    assert not identities['train'] & identities['development']
    assert not (identities['train'] | identities['development']) & identities['evaluation']
    assert set(split['train'] + split['development']) == set(train)
    assert split['final_train'] == train and split['evaluation'] == validation


def _write_sens_fixture(path, pose, depth_to_color):
    """Small real v4 binary stream, PNG color and zlib uint16 depth; no mocked reader."""
    rgb_stream = io.BytesIO()
    Image.new('RGB', (16, 16), (30, 70, 120)).save(rgb_stream, format='PNG')
    color = rgb_stream.getvalue()
    depth = np.zeros((16, 16), dtype='<u2')
    depth[3, 2] = 2000
    packed_depth = zlib.compress(depth.tobytes())
    K = np.diag([4., 4., 1., 1.]).astype('<f4')
    with path.open('wb') as stream:
        stream.write(struct.pack('<IQ', 4, 4))
        stream.write(b'test')
        for matrix in (K, np.eye(4), K, depth_to_color):
            stream.write(np.asarray(matrix, dtype='<f4').tobytes())
        stream.write(struct.pack('<ii4IfQ', 1, 1, 16, 16, 16, 16, 1000., 1))
        stream.write(np.asarray(pose, dtype='<f4').tobytes())
        stream.write(struct.pack('<4Q', 0, 0, len(color), len(packed_depth)))
        stream.write(color)
        stream.write(packed_depth)


def test_sens_depth_to_color_registration_and_rgb_camera_pose(tmp_path):
    # Official SensorData.h::saveToPointCloud applies frame pose to depth-camera
    # points, and depth extrinsic to obtain color-camera points. Nonidentity
    # extrinsics must therefore also change the RGB camera-to-world transform.
    # https://github.com/ScanNet/ScanNet/blob/master/SensReader/c%2B%2B/src/sensorData.h#L1439-L1455
    depth_to_color, pose, alignment = np.eye(4), np.eye(4), np.eye(4)
    depth_to_color[0, 3], pose[0, 3] = .5, 10.
    alignment[:2, :2] = [[0., -1.], [1., 0.]]
    alignment[1, 3] = 20.
    sens = tmp_path / 'scene.sens'
    _write_sens_fixture(sens, pose, depth_to_color)
    labels = tmp_path / 'labels.tsv'
    labels.write_text('id\traw_category\tnyu40id\n1\twall\t40\n', encoding='utf-8')
    aggregation = tmp_path / 'aggregation.json'
    aggregation.write_text(json.dumps({'segGroups': [dict(id=0, objectId=0, label='wall')]}))
    ids = np.zeros((16, 16), dtype=np.uint16)
    ids[3, 3] = 1
    png = io.BytesIO()
    Image.fromarray(ids).save(png, format='PNG')
    archive = tmp_path / 'instance-filt.zip'
    with zipfile.ZipFile(archive, 'w') as stream:
        stream.writestr('instance-filt/0.png', png.getvalue())
    manifest = prepare_rgbd_scene(sens, tmp_path / 'prepared', scene_id='scene0000_00',
        aggregation_path=aggregation, label_map_path=labels, instance_archive=archive,
        axis_alignment=alignment, frame_stride=1)
    views, meta = load_scene_views(manifest, long_side=16)
    view = views[0]
    np.testing.assert_allclose(meta['depth_to_color'], depth_to_color)
    assert view['depthmap'][3, 3] == 2 and view['valid_depth'].sum() == 1
    assert view['pan_cls_id'][3, 3] == 0 and view['pan_valid_mask'].sum() == 1
    assert view['pan_cls_id'][0, 0] == -1 and not view['pan_valid_mask'][0, 0]
    camera = camera_from_view(view)
    depth_point = np.array([1., 1.5, 2., 1.])
    world_point = torch.tensor(alignment @ pose @ depth_point, dtype=torch.float32)
    camera_point = (camera.world_to_camera @ world_point)[:3]
    projected = camera.intrinsics @ camera_point
    torch.testing.assert_close(projected[:2] / projected[2], torch.tensor([3., 3.]))
    np.testing.assert_allclose(view['camera_pose'], alignment @ pose @ np.linalg.inv(depth_to_color))


def test_membership_loss_ignores_unknown_sampled_pixels():
    if not (UPSTREAM / 'panst3r/src/panst3r/panst3r.py').is_file():
        pytest.skip('Patched real PanSt3R criterion is required')
    from category_priors.instance_formation.panst3r_adapter import add_upstream_paths
    add_upstream_paths(UPSTREAM / 'panst3r', UPSTREAM / 'must3r')
    from category_priors.instance_formation.panoptic_supervision import PanopticSupervision
    from category_priors.instance_formation.training import membership_supervision
    classes = ['chair', 'table']
    perception = dict(pred_logits=torch.tensor([[[8., -8.], [-8., 8.]]]),
                      pred_masks=[torch.tensor([[[8., -8., 0.]], [[-8., 8., 0.]]]),
                                  torch.tensor([[[-8., 0.]], [[8., 0.]]])])
    views = [dict(pan_inst_id=torch.tensor([[1, 2, 0]]), pan_cls_id=torch.tensor([[0, 1, -1]]),
                  pan_valid_mask=torch.tensor([[True, True, False]])),
             dict(pan_inst_id=torch.tensor([[2, -1]]), pan_cls_id=torch.tensor([[1, -1]]),
                  pan_valid_mask=torch.tensor([[True, False]]))]
    pixels = [torch.tensor([[0, 0], [1, 0], [2, 0]]), torch.tensor([[0, 0], [1, 0]])]
    criterion = PanopticSupervision(num_points=16)
    probabilities = torch.tensor([[.1, .6, .1], [.1, .15, .65], [.4, .3, .2],
                                  [.1, .1, .7], [.6, .05, .2]], requires_grad=True)
    result = dict(perception=perception, pixels=pixels, rendered_memberships=probabilities)
    torch.manual_seed(23)
    loss = membership_supervision(result, views, classes, criterion)
    loss.backward()
    assert probabilities.grad[[0, 1, 3], 1:].abs().sum() > 0
    assert probabilities.grad[[2, 4]].abs().sum() == 0
    changed = probabilities.detach().clone()
    changed[[2, 4]] = torch.tensor([[.01, .98, .01], [.01, .01, .98]])
    torch.manual_seed(23)
    altered = membership_supervision(result | dict(rendered_memberships=changed), views, classes, criterion)
    torch.testing.assert_close(altered, loss.detach())
