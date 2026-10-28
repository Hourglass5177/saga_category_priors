"""Real upstream tiny networks: gradient/interface tests, not pretrained inference."""
from pathlib import Path
import weakref

import pytest
import torch
from torch import nn

from category_priors.instance_formation.panst3r_adapter import (
    SharedQueryPanSt3R, add_upstream_paths, load_panst3r_checkpoint,
)


UPSTREAM = Path(__file__).resolve().parents[3] / ".agents/reference-code/20261027"


@pytest.fixture(scope="module", autouse=True)
def real_upstream():
    if not (UPSTREAM / "panst3r/src/panst3r/panst3r.py").is_file():
        pytest.skip("Pinned PanSt3R/MUSt3R checkouts are required for real upstream tests")
    add_upstream_paths(UPSTREAM / "panst3r", UPSTREAM / "must3r")


def tiny_real_model(monkeypatch, *, projected_fpn=False):
    """Actual PanSt3R, MUSt3R, DINOv2 and upscaler classes at tiny dimensions.

    Random initialization is explicit test data. No model downloads, substitute
    forward functions, or claim of pretrained inference are involved.
    """
    from transformers import Dinov2Config, Dinov2Model
    from panst3r import PanSt3R
    from panst3r.model import DinoV2Encoder, PanopticDecoder, PixelShuffleUpscaler
    import panst3r.model.dino as dino_module
    from must3r.model import Dust3rEncoder, MUSt3R

    torch.manual_seed(72)
    encoder = Dust3rEncoder(img_size=(64, 64), patch_size=16, embed_dim=32,
                            depth=1, num_heads=4, mlp_ratio=2, patch_embed='ManyAR_PatchEmbed')
    decoder = MUSt3R(img_size=(64, 64), enc_embed_dim=32, embed_dim=32,
                     depth=1, num_heads=4, mlp_ratio=2, landscape_only=True)
    dino = Dinov2Model(Dinov2Config(image_size=56, patch_size=14, hidden_size=32,
        num_hidden_layers=1, num_attention_heads=4, intermediate_size=64))
    monkeypatch.setattr(dino_module, 'get_dinov2_model', lambda model_path: dino)
    dino = DinoV2Encoder(landscape_only=True)
    fpn_dim = 48 if projected_fpn else 32
    upscaler = PixelShuffleUpscaler(input_dim=96, hidden_dim_factor=1,
                                   fp_dim=[fpn_dim, 32, 16, 16])
    panoptic = PanopticDecoder(upscaler=upscaler, fpn_dim=[fpn_dim], hidden_dim=32,
        mask_dim=16, ff_dim=64, num_queries=3, num_heads=4, dec_layers=2,
        label_mode='sigmoid', text_encoder='siglip', fixed_vocab=True,
        landscape_only=True, deep_supervision=False)
    # Fixed deterministic test vectors stand in for the externally cached
    # language inputs, not for a pretrained text model evaluation.
    panoptic.text_encoder.class_embeddings = {'chair': torch.eye(768)[0], 'table': torch.eye(768)[1]}
    return PanSt3R(encoder, decoder, dino, panoptic,
                   must3r_encoder_requires_grad=True, must3r_decoder_requires_grad=True)


def test_real_all_view_decoder_gradients_and_original_mask_head(monkeypatch):
    torch.set_num_threads(2)
    model = tiny_real_model(monkeypatch, projected_fpn=True)
    adapter = SharedQueryPanSt3R(model, low_resolution=32, coarse_mask_resolution=8,
                                checkpoint_features=True)
    views = [torch.rand(3, 32, 48) * 2 - 1, torch.rand(3, 48, 64) * 2 - 1, torch.rand(3, 48, 32) * 2 - 1]
    conditioner = nn.Linear(32, 32, bias=False)
    calls = []

    def condition(queries, logits, layer):
        calls.append((queries.shape, logits.shape, layer, logits.requires_grad))
        return .01 * conditioner(queries) + .001 * logits.sigmoid().mean(-1, keepdim=True)

    result = adapter.forward_scene(views, ['chair', 'table'], condition)
    assert result['all_view_count'] == 3
    assert result['queries'].shape == (1, 3, 32)
    assert result['pred_logits'].shape == (1, 3, 2)
    assert [x.shape for x in result['pred_masks']] == [torch.Size((3, *x.shape[-2:])) for x in views]
    assert result['mask_embeddings'].shape == (3, 16)
    assert len(result['aux_outputs']) == 2
    assert [call[2] for call in calls] == [0, 1]  # once globally per layer, not per view
    assert all(call[3] for call in calls)
    assert result['queries'].requires_grad
    for mask, features in zip(result['pred_masks'], result['mask_features']):
        native_mask = torch.einsum('qc,chw->qhw', result['mask_embeddings'], features)
        projected = torch.nn.functional.interpolate(native_mask[None], mask.shape[-2:], mode='bilinear', align_corners=False)[0]
        torch.testing.assert_close(projected, mask, atol=2e-6, rtol=2e-5)
    from category_priors.instance_formation.panoptic_supervision import PanopticSupervision, pack_panoptic_supervision
    annotations = []
    for view in views:
        h, w = view.shape[-2:]
        ids = torch.zeros(h, w, dtype=torch.long)
        ids[:, :w // 2] = 1
        valid = torch.ones(h, w, dtype=torch.bool)
        valid[-2:] = False
        annotations.append({'pan_inst_id': ids, 'pan_cls_id': torch.zeros_like(ids), 'pan_valid_mask': valid})
    packed, _ = pack_panoptic_supervision(result, annotations, ['chair', 'table'])
    assert max(packed['aux_outputs'][0]['pred_masks'].shape[-2:]) <= 8
    supervised, details = PanopticSupervision(num_points=16, dec_layers=2)(result, annotations, ['chair', 'table'])
    assert 'loss_mask_0' in details and 'loss_mask_1' in details
    loss = supervised + sum(x.square().mean() for x in result['pred_masks'])
    loss.backward()
    assert conditioner.weight.grad is not None and conditioner.weight.grad.abs().sum() > 0
    assert model.panoptic_decoder.mask_transformer.query_feat.weight.grad.abs().sum() > 0
    assert model.must3r_encoder.patch_embed.proj.weight.grad.abs().sum() > 0
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_last_view_changes_shared_queries_and_other_view_masks(monkeypatch):
    model = tiny_real_model(monkeypatch).eval()
    adapter = SharedQueryPanSt3R(model, low_resolution=32, coarse_mask_resolution=8)
    first, second, last = [torch.randn(3, 32, 32) for _ in range(3)]
    with torch.no_grad():
        before = adapter([first, second, last], ['chair', 'table'])
        after = adapter([first, second, -last], ['chair', 'table'])
    assert not torch.allclose(before['queries'], after['queries'], atol=1e-6, rtol=1e-5)
    assert not torch.allclose(before['pred_masks'][0], after['pred_masks'][0], atol=1e-6, rtol=1e-5)


def test_stream_matches_original_view_outputs_and_releases_each_view(monkeypatch):
    torch.set_num_threads(2)
    model = tiny_real_model(monkeypatch)
    adapter = SharedQueryPanSt3R(model, low_resolution=32, coarse_mask_resolution=8).eval()
    views = [torch.rand(3, 32, 48) * 2 - 1, torch.rand(3, 48, 64) * 2 - 1,
             torch.rand(3, 48, 32) * 2 - 1]
    snapshots, references, metadata = [], [], []

    def consume(index, features, mask, final_info):
        # Prior high-resolution callback tensors have no adapter-owned owner.
        assert all(reference() is None for reference in references)
        references.extend((weakref.ref(features), weakref.ref(mask)))
        assert index == len(snapshots)
        assert mask.shape == (3, *views[index].shape[-2:])
        assert 'pred_masks' not in final_info and 'mask_features' not in final_info
        assert 'aux_outputs' not in final_info
        assert not features.requires_grad and not mask.requires_grad
        snapshots.append((features.clone(), mask.clone()))
        metadata.append(final_info)

    with torch.inference_mode():
        expected = adapter.forward_scene(views, ['chair', 'table'])
        actual = adapter.stream_scene(views, ['chair', 'table'], view_callback=consume)
    assert all(reference() is None for reference in references)
    assert len(snapshots) == len(views)
    assert all(info is actual for info in metadata)
    assert actual['all_view_count'] == len(views)
    assert actual['view_shapes'] == [tuple(view.shape[-2:]) for view in views]
    for name in ('pred_logits', 'queries', 'mask_embeddings'):
        torch.testing.assert_close(actual[name], expected[name])
    for index, (features, mask) in enumerate(snapshots):
        torch.testing.assert_close(features, expected['mask_features'][index])
        torch.testing.assert_close(mask, expected['pred_masks'][index])


def test_missing_checkpoint_never_falls_back_to_random(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_panst3r_checkpoint(tmp_path / 'absent.pth')
