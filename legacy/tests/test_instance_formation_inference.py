from types import SimpleNamespace
import numpy as np
import torch
from category_priors.instance_formation.data import resize_affine
from category_priors.instance_formation.gaussians import GaussianState
from category_priors.instance_formation.inference import SceneInference
from category_priors.instance_formation.model import GaussianMembershipDecoder
from category_priors.instance_formation.streaming import StreamingMembershipAccumulator
from category_priors.joint_instance.rendering import PinholeCamera
from category_priors.joint_instance.types import RayBundle


def test_blocked_current_membership_render_includes_unknown_transmittance():
    """CPU contributor fixture checks streaming math, not gsplat CUDA kernels."""
    state = GaussianState(torch.tensor([[0., 0., 1.], [.1, 0., 1.], [0., .1, 1.]]),
                          torch.zeros(3, 3), torch.tensor([[1., 0., 0., 0.]] * 3),
                          torch.zeros(3), torch.zeros(3, 1, 3))
    rays = RayBundle(torch.tensor([0, 1, 0]), torch.tensor([1, 2, 0]),
                     torch.tensor([.3, .9, .5]), torch.tensor([.2, .1]), torch.zeros(2, dtype=torch.long))
    model = SimpleNamespace(membership=GaussianMembershipDecoder(2),
                            renderer=SimpleNamespace(contributions=lambda *args: rays))
    runner = SceneInference(model, state, gaussian_chunk_size=1)
    runner.visual = StreamingMembershipAccumulator(3, 2)
    runner.visual.support[:] = torch.tensor([1., 2., 1.])
    features = torch.tensor([[2., -1.], [.3, 1.], [-1., 2.]])
    runner.visual.feature_sum[:] = features * runner.visual.support[:, None]
    embeddings = torch.tensor([[1., 0.], [0., 1.]])
    runner.perception = dict(mask_embeddings=embeddings)
    actual = runner.pixel_memberships(PinholeCamera(torch.eye(4), torch.eye(3), 2, 1, 0))[0]
    logits = model.membership(state, torch.arange(3), features, runner.visual.support, embeddings)
    weights = torch.tensor([[.5, .3, 0.], [0., 0., .9]])
    expected = weights @ logits.softmax(-1)
    expected[:, 0] += rays.residual
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual.sum(-1), torch.ones(2))


def test_resize_affine_follows_pixel_centers():
    transform = resize_affine(640, 480, 512, 384)
    points = np.array([[0., 0., 1.], [319.5, 239.5, 1.], [639., 479., 1.]])
    mapped = points @ transform.T
    np.testing.assert_allclose(mapped[:, :2], (points[:, :2] + .5) * .8 - .5, atol=1e-5)
    K = np.array([[550., 0., 320.], [0., 550., 240.], [0., 0., 1.]])
    xyz = np.array([.4, -.1, 2.])
    expected = transform @ (K @ xyz / xyz[-1])
    np.testing.assert_allclose((transform @ K) @ xyz / xyz[-1], expected)


def test_real_query_heads_stream_alternate_and_decode_complete_scene(monkeypatch, tmp_path):
    """Real tiny PanSt3R heads and CPU EWA; generated evidence is a fixture.

    This exercises the inference interface and feedback iteration, without
    claiming pretrained GenIA output or CUDA rasterizer coverage.
    """
    from pathlib import Path
    import pytest
    from category_priors.instance_formation.genia_adapter import RenderEvidence
    from category_priors.instance_formation.model import InstanceFormationModel
    from category_priors.instance_formation.panst3r_adapter import SharedQueryPanSt3R, add_upstream_paths
    from category_priors.instance_formation.shape_bank import ShapeBank
    from category_priors.instance_formation.shape_priors import ShapePriorConditioner
    from category_priors.instance_formation.training import FormationTrainer
    from category_priors.joint_instance.rendering import rasterize_gaussians
    from test_instance_formation_panst3r import tiny_real_model

    upstream = Path(__file__).resolve().parents[3] / ".agents/reference-code/20261027"
    if not (upstream / "panst3r/src/panst3r/panst3r.py").is_file():
        pytest.skip("Pinned actual PanSt3R/MUSt3R sources are required")
    add_upstream_paths(upstream / "panst3r", upstream / "must3r")
    torch.set_num_threads(2)
    backbone = tiny_real_model(monkeypatch)
    perception = SharedQueryPanSt3R(backbone, low_resolution=32, coarse_mask_resolution=8)
    bank = ShapeBank(torch.randn(2, 4096, 8), torch.tensor([0, 1]),
                     ["synthetic-token-a", "synthetic-token-b"], ["chair", "table"])
    prior = ShapePriorConditioner(bank, query_dim=32, mask_feature_dim=16, hidden_dim=16, num_candidates=2)
    model = InstanceFormationModel(perception, mask_dim=16, conditioner=prior).eval()

    class CPURenderer:
        def prepare_contributions(self, state, camera):
            return None

        def contributions(self, state, camera, pixels, *, projection=None):
            return rasterize_gaussians(state.means, torch.diag_embed(state.scales.square()),
                                       state.opacities, [camera], [pixels])

    class EvidenceFixture:
        def __init__(self):
            self.calls = []

        def fit_objects(self, views, logits, candidates, *, iteration):
            assert torch.is_grad_enabled()  # the real GenIA inner optimizer needs this
            assert not logits.requires_grad
            assert candidates["shape_tokens"].shape[:2] == (3, 2)
            self.calls.append(logits.detach().clone())
            weights = candidates["shape_weights"]
            alpha = (weights @ weights.new_tensor([.25, .8]))[:, None, None, None].expand_as(logits)
            depth, zeros = torch.full_like(alpha, 2.), torch.zeros_like(alpha)
            return RenderEvidence(tuple(range(len(logits))), alpha[..., None].expand(*alpha.shape, 3) * .4,
                                  alpha, depth, torch.ones_like(alpha), zeros + .03, zeros,
                                  weights, weights.new_tensor([.1, .2]).expand_as(weights),
                                  weights.argmax(-1), provenance={"backend": "CPU_evidence_fixture"})

    model.renderer = CPURenderer()
    state = GaussianState(torch.tensor([[-.1, 0., 2.], [0., 0., -2.], [.1, 0., 2.5]]),
                          torch.full((3, 3), np.log(.3)), torch.tensor([[1., 0., 0., 0.]] * 3),
                          torch.logit(torch.tensor([.6, .5, .4])), torch.zeros(3, 1, 3)).requires_grad_(False)
    views = []
    for index in range(2):
        rgb = torch.rand(3, 32, 32)
        pose = torch.eye(4)
        pose[0, 3] = .02 * index
        K = torch.tensor([[24., 0., 16.], [0., 24., 16.], [0., 0., 1.]])
        views.append(dict(img=rgb * 2 - 1, image=rgb.permute(1, 2, 0).numpy(),
                          camera_pose=pose, c2w=pose, camera_intrinsics=K, K=K,
                          true_shape=torch.tensor([32, 32]), camera_id=index,
                          depthmap=torch.full((32, 32), 3.), valid_depth=torch.ones(32, 32, dtype=torch.bool)))
    runner = SceneInference(model, state, pixel_stride=4, pixel_chunk_size=17, gaussian_chunk_size=1)
    initial = runner.perceive(views, ["chair", "table"])
    queries_before = initial["queries"].clone()
    visual_before = runner.visual.feature_sum.clone()
    assert "mask_features" not in initial and "pred_masks" not in initial
    assert runner.visual.num_views == 2
    assert runner.visual.support[1] == 0
    backend = EvidenceFixture()
    summaries = runner.alternate(views, backend, model.feedback, rounds=3, size=8)
    assert len(summaries) == len(backend.calls) == 3
    assert not torch.allclose(backend.calls[0], backend.calls[-1])
    assert not torch.allclose(runner.perception["queries"], queries_before)
    torch.testing.assert_close(runner.visual.feature_sum, visual_before)
    assert runner.shape.feature_sum.abs().sum() > 0
    result = runner.decode(unobserved="unknown")
    assert result.owners.shape == (3,) and result.topk_probabilities.shape == (3, 4)
    assert result.owners[1] == 0 and result.confidence[1] == 1
    assert result.observed_gaussians == 2
    assert torch.isfinite(result.instance_scores).all()
    with torch.no_grad():
        dense = runner._decode(torch.arange(3)).softmax(-1)
        dense[1] = torch.tensor([1., 0., 0., 0.])
    torch.testing.assert_close(result.owners, dense.argmax(-1))
    torch.testing.assert_close(result.confidence, dense.max(-1).values)
    torch.testing.assert_close(result.probability_sums, dense.sum(0))

    # A changed trainable MUSt3R block must survive the same checkpoint format
    # consumed by the inference entry point; frozen DINO weights stay external.
    for name, parameter in backbone.named_parameters():
        parameter.requires_grad_(name.startswith("panoptic_decoder."))
    backbone.must3r_decoder.blocks_dec[-1].requires_grad_(True)
    trainer = FormationTrainer(model, ["chair", "table"], dict(mask_points=16), device="cpu")
    save_path = tmp_path / "trainable-backbone.pt"
    trainer.save(save_path, 0)
    saved = torch.load(save_path, weights_only=False)["model"]
    trained = {name for name, parameter in model.named_parameters()
               if name.startswith("perception.backbone.must3r_decoder.") and parameter.requires_grad}
    assert trained and trained <= saved.keys()
    assert not any(name.startswith("perception.backbone.dino_encoder.") for name in saved)
