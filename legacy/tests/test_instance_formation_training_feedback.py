"""Actual tiny PanSt3R heads + differentiable feedback; GenIA evidence is a fixture.

No test here claims generated geometry or pretrained GenIA/SAM3D execution.
"""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from category_priors.instance_formation.data import camera_from_view
from category_priors.instance_formation.gaussians import GaussianState
from category_priors.instance_formation.genia_adapter import RenderEvidence
from category_priors.instance_formation.model import InstanceFormationModel
from category_priors.instance_formation.panst3r_adapter import SharedQueryPanSt3R, add_upstream_paths
from category_priors.instance_formation.shape_bank import ShapeBank
from category_priors.instance_formation.shape_priors import ShapePriorConditioner
from category_priors.instance_formation.rendering import pixel_grid
from category_priors.joint_instance.rendering import rasterize_gaussians

from test_instance_formation_panst3r import tiny_real_model


UPSTREAM = Path(__file__).resolve().parents[3] / '.agents/reference-code/20261027'


@pytest.fixture(autouse=True)
def upstream_sources():
    if not (UPSTREAM / 'panst3r/src/panst3r/panst3r.py').is_file():
        pytest.skip('Actual pinned PanSt3R/MUSt3R source is required')
    add_upstream_paths(UPSTREAM / 'panst3r', UPSTREAM / 'must3r')
    torch.set_num_threads(2)


class EvidenceFixture:
    """Only the expensive fitted evidence boundary is replaced for this CPU test."""
    def __init__(self, output):
        self.config = SimpleNamespace(output_dir=str(output))
        self.calls = []

    def fit_objects(self, views, logits, candidates, *, object_ids, iteration):
        assert logits.dtype == torch.float32
        assert not torch.is_autocast_enabled(logits.device.type)
        assert len(views) == logits.shape[1]
        assert all(not any(key.startswith('pan_') or key == 'valid_mask' for key in view) for view in views)
        weights = candidates['shape_weights']
        weights.retain_grad()
        self.calls.append(dict(logits=logits.detach().clone(), weights=weights,
                               directory=self.config.output_dir, iteration=iteration))
        # Distinct fitted candidates have different alpha; only their mixture
        # weights are differentiable, as with the actual detached inner solver.
        alpha = (weights @ weights.new_tensor([.2, .75]))[:, None, None, None].expand_as(logits)
        depth = torch.full_like(alpha, 2.)
        zeros = torch.zeros_like(alpha)
        return RenderEvidence(tuple(object_ids), alpha[..., None].expand(*alpha.shape, 3) * .4,
                              alpha, depth, torch.ones_like(alpha), zeros + .03, zeros,
                              weights, weights.new_tensor([.1, .2]).expand_as(weights),
                              weights.detach().argmax(-1), provenance={'backend': 'CPU_evidence_fixture'})


def _views(count=5):
    output = []
    for index in range(count):
        rgb = torch.rand(3, 32, 32)
        instance = torch.ones(32, 32, dtype=torch.long)
        instance[:, 16:] = 2
        semantic = instance - 1
        valid = torch.ones(32, 32, dtype=torch.bool)
        valid[-2:] = False
        pose = torch.eye(4)
        pose[0, 3] = index * .01
        K = torch.tensor([[24., 0., 16.], [0., 24., 16.], [0., 0., 1.]])
        output.append(dict(img=rgb * 2 - 1, image=rgb.permute(1, 2, 0).numpy(),
                           true_shape=torch.tensor([32, 32]), camera_pose=pose, c2w=pose,
                           camera_intrinsics=K, K=K, camera_id=index,
                           depthmap=torch.full((32, 32), 3.), valid_depth=torch.ones(32, 32, dtype=torch.bool),
                           pan_inst_id=instance, pan_cls_id=semantic, pan_valid_mask=valid,
                           valid_mask=valid, scene_id='scene0000_00'))
    return output


def _state_and_rays(views):
    state = GaussianState(torch.tensor([[-.1, 0., 2.], [0., 0., -2.], [.1, 0., 2.5]]),
                          torch.full((3, 3), np.log(.3)),
                          torch.tensor([[1., 0., 0., 0.]] * 3),
                          torch.logit(torch.tensor([.6, .5, .4])), torch.zeros(3, 1, 3)).requires_grad_(False)
    cameras = [camera_from_view(view) for view in views]
    pixels = [pixel_grid(camera, stride=8) for camera in cameras]
    bundles = [rasterize_gaussians(state.means, torch.diag_embed(state.scales.square()),
                                  state.opacities, [camera], [p]) for camera, p in zip(cameras, pixels)]
    return state, pixels, bundles


@pytest.mark.parametrize('with_gaussians', [False, True])
def test_real_pan_three_round_feedback_reaches_final_losses(monkeypatch, tmp_path, with_gaussians):
    from category_priors.instance_formation.panoptic_supervision import PanopticSupervision
    from category_priors.instance_formation.training import membership_supervision
    backbone = tiny_real_model(monkeypatch)
    perception = SharedQueryPanSt3R(backbone, low_resolution=32, coarse_mask_resolution=8)
    # Synthetic encoded-token fixtures exercise the prior adapter's actual
    # retrieval and mixture graph; they are not an encoded CAD claim.
    bank = ShapeBank(torch.randn(2, 4096, 8), torch.tensor([0, 1]), ['fixture-a', 'fixture-b'], ['chair', 'table'])
    prior = ShapePriorConditioner(bank, query_dim=32, mask_feature_dim=16, hidden_dim=16, num_candidates=2)
    model = InstanceFormationModel(perception, mask_dim=16, conditioner=prior)
    backend = EvidenceFixture(tmp_path / 'fits')
    model.configure_feedback(backend, rounds=3, size=8, perturbation_std=.2)
    original_encode, encodes = perception._encode, []

    def counted_encode(image, shape):
        encodes.append(tuple(image.shape))
        return original_encode(image, shape)

    monkeypatch.setattr(perception, '_encode', counted_encode)
    views = _views()
    state, pixels, bundles = _state_and_rays(views) if with_gaussians else (None, None, None)
    kwargs = dict(pixels=pixels, ray_bundles=bundles) if with_gaussians else {}
    result = model(views, ['chair', 'table'], state, **kwargs)
    assert len(encodes) == 5  # Three feedback rounds never rerun a backbone view.
    assert len(backend.calls) == len(result['feedback'].rounds) == 3
    assert all(call['logits'].shape == (3, 5, 8, 8) for call in backend.calls)
    assert all('scene0000_00' in call['directory'] and 'train-call-00000001' in call['directory'] for call in backend.calls)
    assert backend.config.output_dir == str(tmp_path / 'fits')
    final = result['perception']
    assert len(final['aux_outputs']) == 2  # Original real coarse-layer supervision survives.
    assert all(mask.shape == (3, 32, 32) for mask in final['pred_masks'])
    assert not torch.allclose(backend.calls[0]['logits'], backend.calls[-1]['logits'])
    criterion = PanopticSupervision(num_points=16, dec_layers=2)
    loss, details = criterion(final, views, ['chair', 'table'])
    assert 'loss_mask_0' in details
    if with_gaussians:
        loss = loss + membership_supervision(result, views, ['chair', 'table'], criterion)
        assert final['feedback_shape_evidence'].shape == (2, 3)
        torch.testing.assert_close(final['feedback_gaussian_ids'], torch.tensor([0, 2]))
    loss.backward()
    assert all(call['weights'].grad is not None and call['weights'].grad.abs().sum() > 0 for call in backend.calls)
    assert model.feedback.query_adapter[-1].weight.grad.abs().sum() > 0
    assert model.feedback.positive_strength.grad.abs() > 0
    assert prior.mask_projection.weight.grad.abs().sum() > 0
    assert prior.shape_key[0].weight.grad.abs().sum() > 0
    assert backbone.panoptic_decoder.mask_transformer.query_feat.weight.grad.abs().sum() > 0
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_softmax_category_only_refresh_reuses_real_heads_without_language_encoder(monkeypatch):
    backbone = tiny_real_model(monkeypatch)
    backbone.panoptic_decoder.label_mode = 'softmax'
    backbone.panoptic_decoder.nocls_token = nn.Parameter(torch.randn(768))
    perception = SharedQueryPanSt3R(backbone, low_resolution=32, coarse_mask_resolution=8)
    prior = ShapePriorConditioner(class_names=['chair', 'table'], query_dim=32,
                                  mask_feature_dim=16, hidden_dim=16, num_candidates=2)
    model = InstanceFormationModel(perception, mask_dim=16, conditioner=prior).eval()
    with torch.no_grad():
        initial = model.perceive(_views(1), ['chair', 'table'])
        assert initial['pred_logits'].shape == (1, 3, 3)
        assert initial['prior_evidence']['class_posterior'].shape == (1, 3, 2)
        first = model.conditioned_mask_embeddings(initial).clone()
        torch.testing.assert_close(model.conditioned_mask_embeddings(initial), first)

        def no_language_call(*args, **kwargs):
            raise AssertionError('Query refresh must use the captured original class embeddings')

        monkeypatch.setattr(backbone.panoptic_decoder.text_encoder, 'forward', no_language_call)
        refreshed = model.refresh_queries(initial, torch.full((1, 3, 32), .02))
        head = backbone.panoptic_decoder.mask_transformer
        logits, masks, _ = head.forward_prediction_heads(
            refreshed['queries'].transpose(0, 1), refreshed['mask_features'][0][None, None],
            refreshed['class_embeddings'], max_bs=1)
        torch.testing.assert_close(refreshed['pred_logits'], logits)
        raw_masks = torch.einsum('qc,chw->qhw', refreshed['raw_mask_embeddings'], refreshed['mask_features'][0])
        torch.testing.assert_close(raw_masks, masks[0, 0])
        assert not refreshed['prior_evidence']['candidate_valid'].any()
        assert prior.retrieve_candidates(refreshed['prior_evidence'])['shape_tokens'] is None
