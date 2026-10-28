"""CPU contracts, gradient routes and unknown/occlusion semantics.

Synthetic tensors here are isolated test fixtures, never pretrained weight or
GenIA execution substitutes. CUDA fitting is not asserted by these tests.
"""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from category_priors.instance_formation.shape_bank import (
    ShapeBank, FrozenSSShapeEncoder, latent_to_tokens, tokens_to_latent,
    points_to_occupancy, register_genia_source,
)
from category_priors.instance_formation.shape_priors import ShapePriorConditioner
from category_priors.instance_formation.genia_adapter import (
    SequenceFrameData, adapt_sequence, downsample_render, GenIABackend,
    GenIAFitConfig, RenderEvidence,
    exclusive_member_probabilities,
)
from category_priors.instance_formation.feedback import VisibilityAwareFeedback, ThreeRoundFeedbackLoop


SOURCE = Path(__file__).resolve().parents[3] / ".agents/reference-code/20261027/GenIA"


def test_voxelization_token_order_and_bank_integrity(tmp_path):
    points = np.array([[-2, -1, 0], [2, 1, 1], [-2, 1, 1]], np.float32)
    occupancy, info = points_to_occupancy(points)
    assert occupancy.shape == (1, 1, 64, 64, 64) and occupancy.sum() == 3
    assert not info["physical_dimensions_known"]
    latent = torch.arange(8 * 16**3, dtype=torch.float32).reshape(1, 8, 16, 16, 16)
    tokens = latent_to_tokens(latent)
    assert torch.equal(tokens_to_latent(tokens), latent)
    bank = ShapeBank(tokens, torch.tensor([0]), ["fixture-a"], ["chair", "table"])
    bank.save(tmp_path)
    loaded = ShapeBank.load(tmp_path)
    assert torch.equal(loaded.tokens, tokens)
    assert not loaded.dimensions_valid.any()
    with (tmp_path / "bank.npz").open("ab") as stream:
        stream.write(b"altered")
    with pytest.raises(ValueError, match="checksum"):
        ShapeBank.load(tmp_path)


def test_no_encoder_weight_fallback(tmp_path):
    with pytest.raises(FileNotFoundError, match="Nonempty"):
        FrozenSSShapeEncoder(SOURCE, tmp_path / "absent.ckpt")


def test_prior_gradients_candidate_alignment_and_unknown_category():
    torch.manual_seed(4)
    tokens = torch.randn(5, 4096, 8)  # explicitly synthetic retrieval fixture
    bank = ShapeBank(tokens, torch.tensor([0, 0, 1, 1, 1]), list("abcde"), ["chair", "table", "lamp"])
    prior = ShapePriorConditioner(bank, query_dim=16, mask_feature_dim=8, hidden_dim=12, num_candidates=4)
    queries = torch.randn(1, 2, 16, requires_grad=True)
    class_logits = torch.tensor([[[4., 2., -20.], [2., 4., -20.]]], requires_grad=True)
    output = prior(queries, class_logits, layer_index=2)
    candidates = prior.retrieve_candidates(output)
    assert candidates["shape_tokens"].shape == (1, 2, 4, 4096, 8)
    assert candidates["candidate_valid"].all()
    assert torch.allclose(output["shape_weights"].sum(-1), torch.ones(1, 2))
    loss = output["query_delta"].square().mean() + (output["shape_weights"] * torch.arange(4)).sum()
    loss.backward()
    assert queries.grad.abs().sum() > 0 and class_logits.grad.abs().sum() > 0
    assert prior.posterior_head.weight.grad.abs().sum() > 0
    assert prior.shape_key[0].weight.grad.abs().sum() > 0
    assert not bank.tokens.requires_grad
    absent = prior(queries.detach(), torch.tensor([[[-50., -50., 50.], [-50., -50., 50.]]]))
    assert not absent["candidate_valid"].any()
    assert torch.allclose(absent["shape_weights"], torch.full((1, 2, 4), .25))


def test_semantic_only_prior_has_no_fabricated_shape_tokens():
    prior = ShapePriorConditioner(class_names=["chair", "table"], query_dim=8, hidden_dim=8)
    result = prior(torch.randn(1, 2, 8), torch.zeros(1, 2, 2))
    candidates = prior.retrieve_candidates(result)
    assert candidates["shape_tokens"] is None
    assert not candidates["candidate_valid"].any()
    assert candidates["candidate_indices"].eq(-1).all()


def view(H=6, W=8, view_id=7):
    return {"image": np.zeros((H, W, 3), np.uint8),
            "K": np.array([[8, 0, W / 2], [0, 8, H / 2], [0, 0, 1]], np.float32),
            "c2w": np.eye(4, dtype=np.float32), "depth": np.full((H, W), 2, np.float32),
            "observation_weight": np.ones((H, W), np.float32), "view_id": view_id}


def test_real_framedata_soft_lowres_masks_keep_original_camera():
    if not SOURCE.is_dir():
        pytest.skip("Requires pinned GenIA source checkout")
    one, two = view(), view(9, 10, 2)
    one["observation_weight"][:2] = 0
    probabilities = torch.tensor([[[[.1, .3], [.7, .9]], [[.2, .4], [.6, .8]]]])
    sequence, observations = adapt_sequence([one, two], probabilities, SOURCE, object_ids=[42])
    from genia.core.utils.sequence import FrameData
    assert isinstance(sequence[sequence.input_frame_keys[0]], FrameData)
    assert [key.view for key in sequence.input_frame_keys] == [7, 2]
    for index, key in enumerate(sequence.input_frame_keys):
        frame = sequence[key]
        expected = F.interpolate(probabilities[:, index].unsqueeze(1), size=observations[index].image.shape[:2],
                                 mode="bilinear", align_corners=False)[0, 0]
        assert np.allclose(frame.masks[42], expected.numpy())
        assert np.array_equal(frame.K_matrix, [one, two][index]["K"])
        # The inherited dict stores the small field; expanded masks are temporary.
        assert dict.__getitem__(frame.masks, 42).shape == (2, 2)
    assert (sequence[sequence.input_frame_keys[0]].observation_weights[42][:2] == 0).all()
    assert np.isnan(SequenceFrameData.from_mapping({**one, "valid_depth": np.zeros((6, 8), bool)}).pointmap).all()


def test_render_downsample_preserves_alpha_weighted_depth():
    alpha = torch.tensor([[1., 0.], [1., 0.]])
    depth = torch.tensor([[2., 100.], [4., 100.]])
    rgb = alpha[..., None].expand(2, 2, 3)
    color, opacity, distance = downsample_render(rgb, alpha, depth, (1, 1))
    assert color.shape == (1, 1, 3) and opacity.item() == .5 and distance.item() == 3


def evidence(alpha, depth=None, weight=None, errors=None, object_ids=None):
    zero = torch.zeros_like(alpha)
    return RenderEvidence(tuple(range(len(alpha))) if object_ids is None else tuple(object_ids),
                          alpha[..., None].expand(*alpha.shape, 3), alpha,
                          torch.ones_like(alpha) if depth is None else depth,
                          torch.ones_like(alpha) if weight is None else weight,
                          zero if errors is None else errors, zero,
                          torch.ones(len(alpha), 1), torch.zeros(len(alpha), 1), torch.zeros(len(alpha), dtype=torch.long))


def test_feedback_unknown_and_occlusion_are_not_negative_and_gradients_flow():
    member = torch.zeros((2, 1, 2, 2), requires_grad=True)
    alpha = torch.ones_like(member)
    depth = torch.stack((torch.ones(1, 2, 2), torch.full((1, 2, 2), 2.)))
    weight = torch.ones_like(member)
    weight[:, :, 0, 0] = 0
    module = VisibilityAwareFeedback(query_dim=8, hidden_dim=8)
    result = module(member, evidence(alpha, depth, weight))
    assert torch.equal(result.member_logits[:, :, 0, 0], member[:, :, 0, 0])
    assert result.member_logits[1].eq(0).all()  # nearer object hides this one
    assert result.member_logits[0, 0, 1, 1] > 0
    assert torch.allclose(result.exclusive_probabilities.sum(0), torch.ones(1, 2, 2))
    (result.member_logits.square().mean() + result.query_feedback.square().mean()).backward()
    assert member.grad is not None and module.positive_strength.grad.abs() > 0
    assert module.query_adapter[0].weight.grad.abs().sum() > 0
    entirely_unknown = module(member.detach(), evidence(alpha, weight=torch.zeros_like(alpha)))
    assert entirely_unknown.query_feedback.eq(0).all()


def test_three_round_callback_protocol_and_identity_preservation():
    calls, callback_calls = [], []
    def fit(views, member_logits, candidates, *, object_ids, iteration):
        calls.append((iteration, tuple(object_ids), member_logits.detach().clone()))
        return evidence(torch.full_like(member_logits, .8), object_ids=object_ids)
    # Protocol spy only: this test checks orchestration, not real GenIA fitting.
    backend = SimpleNamespace(fit_objects=fit)
    module = VisibilityAwareFeedback(query_dim=8, hidden_dim=8)
    loop = ThreeRoundFeedbackLoop(backend, module)
    def rerun(iteration, update, render_evidence):
        callback_calls.append(iteration)
        return {"member_logits": update.member_logits, "query_feedback": update.query_feedback}
    initial = torch.zeros(2, 1, 2, 2)
    output = loop.run([view()], initial, object_ids=[9, 3], member_callback=rerun)
    assert [call[0] for call in calls] == callback_calls == [0, 1, 2]
    assert all(call[1] == (9, 3) for call in calls)
    assert output.object_ids == (9, 3) and len(output.rounds) == 3
    assert torch.all(output.member_logits > initial)


def test_actual_genia_soft_loss_ignores_unknown_and_nearer_occluders():
    if not (SOURCE / "core/observation_loss.py").exists():
        pytest.skip("Requires GenIA soft-observation patch")
    register_genia_source(SOURCE)
    from genia.core.observation_loss import soft_observation_loss
    rgb = torch.zeros(2, 2, 3, requires_grad=True)
    alpha = torch.full((2, 2), .4, requires_grad=True)
    weights = torch.tensor([[0., 1.], [1., 1.]])
    rendered_depth = torch.tensor([[2., 2.], [2., 2.]])
    observed_depth = torch.tensor([[2., 1.], [2., 2.]])
    terms = soft_observation_loss(rgb, alpha, torch.ones_like(rgb), torch.full((2, 2), .75), weights,
                                  rendered_depth=rendered_depth, depth=observed_depth)
    (terms["rgb_loss"] + terms["silhouette_iou"]).backward()
    assert alpha.grad[0].eq(0).all() and rgb.grad[0].eq(0).all()
    assert alpha.grad[1].abs().sum() > 0


def test_real_backend_rejects_cpu_surrogate(tmp_path):
    backend = GenIABackend(GenIAFitConfig(str(SOURCE), str(SOURCE), str(tmp_path), str(tmp_path), device="cpu"))
    with pytest.raises(RuntimeError, match="no CPU surrogate"):
        backend._load()


def test_membership_normalization_competes_with_unknown_and_all_queries():
    logits = torch.zeros(3, 1, 2, 2)
    probabilities = exclusive_member_probabilities(logits)
    assert probabilities.eq(.25).all()
    assert probabilities.sum(0).eq(.75).all()
    target = torch.tensor([.1, .2, .3, .4])[:, None, None, None].expand(4, 1, 2, 2)
    log_odds = target[1:].log() - target[:1].log()
    assert torch.allclose(exclusive_member_probabilities(log_odds), target[1:])
