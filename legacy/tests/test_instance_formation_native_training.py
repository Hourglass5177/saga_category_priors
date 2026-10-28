"""CPU optimizer closure with real criterion; raster math here is an explicit stub."""
from pathlib import Path
import sys
from types import SimpleNamespace
import weakref

import pytest
import torch
from torch import nn

from category_priors.instance_formation.gaussians import GaussianState
from category_priors.instance_formation.model import InstanceFormationModel
from category_priors.instance_formation.rendering import GaussianRenderer
from category_priors.instance_formation.training import FormationTrainer, native_geometry_losses
from category_priors.joint_instance.types import RayBundle


UPSTREAM = Path(__file__).resolve().parents[3] / ".agents/reference-code/20261027"


@pytest.fixture(autouse=True)
def actual_criterion():
    if not (UPSTREAM / "panst3r/src/panst3r/panst3r.py").is_file():
        pytest.skip("Requires the patched real PanSt3R criterion")
    from category_priors.instance_formation.panst3r_adapter import add_upstream_paths
    add_upstream_paths(UPSTREAM / "panst3r", UPSTREAM / "must3r")


class SmallPerception(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Module()
        decoder = nn.Module()
        decoder.label_mode = "sigmoid"
        decoder.features = nn.Parameter(torch.tensor([
            [[1.2, -.5, .1], [1., -.7, -.2]],
            [[-.3, 1.1, -.2], [-.2, .9, .4]],
        ]))
        decoder.embeddings = nn.Parameter(torch.tensor([[1.1, -.2], [-.3, 1.2], [.1, .3]]))
        decoder.logits = nn.Parameter(torch.tensor([[[6., -6.], [-6., 6.], [-6., -6.]]]))
        self.backbone.panoptic_decoder = decoder

    def forward_scene(self, views, classes, query_conditioner=None):
        decoder = self.backbone.panoptic_decoder
        maps = [decoder.features + .05 * view["camera_id"] for view in views]
        return dict(mask_features=maps, mask_embeddings=decoder.embeddings,
                    pred_masks=[torch.einsum("qd,dhw->qhw", decoder.embeddings, f) for f in maps],
                    pred_logits=decoder.logits, queries=decoder.embeddings[None])


class ObservationRenderer(GaussianRenderer):
    def contributions(self, state, camera, pixels_xy, **kwargs):
        # Gaussian 1 is absent from this feature observation, but remains in
        # the differentiable full-scene rendering and receives gradients.
        count = len(pixels_xy)
        return RayBundle(torch.arange(count).repeat_interleave(2), torch.tensor([0, 2]).repeat(count),
                         torch.tensor([.4, .2]).repeat(count), torch.full((count,), .4),
                         torch.full((count,), camera.view_index, dtype=torch.long))


class AnalyticRaster:
    """Stand-in for CUDA only: exercise the real wrapper and native activations."""
    def __init__(self):
        self.unknown_offset = 0.

    def __call__(self, **kwargs):
        means, scales, quats = (kwargs[key] for key in ("means", "scales", "quats"))
        score = (means * means.new_tensor([.4, .2, .1])).sum(-1)
        score = score + .3 * scales.sum(-1) + .2 * quats[:, 1] + .4 * quats[:, 2]
        weights = score.softmax(0) * kwargs["opacities"]
        colors = kwargs["colors"]
        native = kwargs["sh_degree"] is not None
        colors = colors[:, 0] * .28209479177387814 + .5 if native else colors
        pixel = (weights[:, None] * colors).sum(0)
        if kwargs["render_mode"] == "RGB+ED":
            expected_depth = (weights * means[:, 2]).sum() / weights.sum()
            pixel = torch.cat((pixel, expected_depth[None]))
        rendered = pixel[None, None, None].expand(1, kwargs["height"], kwargs["width"], -1)
        if not native:
            perturbation = torch.zeros_like(rendered)
            perturbation[:, :, -1] = self.unknown_offset
            rendered = rendered + perturbation
        return rendered, weights.sum().expand(1, kwargs["height"], kwargs["width"], 1), {}


def small_state():
    return GaussianState(torch.tensor([[0., 0., 2.], [.2, .1, 2.2], [-.1, .3, 2.4]]),
                         torch.tensor([[-1., -1.2, -.9], [-.8, -.9, -1.1], [-1.2, -.7, -.8]]),
                         torch.tensor([[1., .1, .2, .3], [1., -.2, .1, .3], [1., .3, -.1, .2]]),
                         torch.logit(torch.tensor([.6, .4, .7])),
                         torch.tensor([[[.1, .2, .3]], [[.4, .2, -.1]], [[-.1, .3, .2]]]))


def scene_views():
    return [dict(img=torch.full((3, 2, 3), -.5), depthmap=torch.full((2, 3), 2.8),
                 valid_depth=torch.ones(2, 3, dtype=torch.bool), true_shape=torch.tensor([2, 3]),
                 camera_pose=torch.eye(4), camera_intrinsics=torch.eye(3), camera_id=0,
                 pan_inst_id=torch.tensor([[1, 2, 0], [1, 2, 0]]),
                 pan_cls_id=torch.tensor([[0, 1, -1], [0, 1, -1]]),
                 pan_valid_mask=torch.tensor([[True, True, False], [True, True, False]]))]


def model_and_trainer(monkeypatch, *, geometry_steps=1):
    raster = AnalyticRaster()
    monkeypatch.setitem(sys.modules, "gsplat", SimpleNamespace(rasterization=raster))
    model = InstanceFormationModel(SmallPerception(), mask_dim=2)
    model.renderer = ObservationRenderer()
    trainer = FormationTrainer(model, ["chair", "table"], dict(
        geometry_training=True, geometry_steps_per_scene=geometry_steps, geometry_gaussian_chunk_size=2,
        pixel_stride=1, gradient_accumulation=2, epochs=5, mask_points=16,
        pretrained_lr=.01, new_module_lr=.01), device="cpu")
    return model, trainer, raster


def test_native_membership_render_moves_geometry_and_preserves_unknown_pixels(monkeypatch):
    model, trainer, raster = model_and_trainer(monkeypatch)
    state, views = small_state(), scene_views()
    feedback_bias = torch.tensor([[.2, -.1, .1], [-.2, .2, .1]], requires_grad=True)

    def perceive_with_feedback():
        return model.perceive(views, trainer.classes) | dict(
            feedback_gaussian_ids=torch.tensor([0, 2]), feedback_shape_evidence=feedback_bias)

    torch.manual_seed(7)
    perception = perceive_with_feedback()
    losses = native_geometry_losses(model, perception, views, state, trainer.classes, trainer.criterion,
                                    pixel_stride=1, gaussian_chunk_size=2)
    losses["membership"].backward()
    for name in ("means", "log_scales", "rotations", "opacity_logits"):
        gradient = getattr(state, name).grad
        assert gradient is not None and gradient.abs().sum() > 0, name
        assert gradient[1].abs().sum() > 0, name
    assert state.sh.grad is None
    decoder = model.perception.backbone.panoptic_decoder
    assert decoder.features.grad.abs().sum() > 0
    assert decoder.embeddings.grad.abs().sum() > 0
    assert model.membership.unexplained.weight.grad.abs().sum() > 0
    assert feedback_bias.grad.abs().sum() > 0
    assert model.membership.evidence_scale.grad.abs().sum() > 0
    expected_member = losses["membership"].detach()
    model.zero_grad(set_to_none=True)
    state.zero_grad(set_to_none=True)
    raster.unknown_offset = .13
    torch.manual_seed(7)
    changed = native_geometry_losses(model, perceive_with_feedback(), views, state,
                                    trainer.classes, trainer.criterion, pixel_stride=1, gaussian_chunk_size=2)
    torch.testing.assert_close(changed["membership"], expected_member)
    (changed["membership"] + changed["rgb"] + .1 * changed["depth"]).backward()
    assert state.sh.grad.abs().sum() > 0


def test_scene_geometry_optimizer_is_saved_released_and_resumed(monkeypatch, tmp_path):
    model, trainer, _ = model_and_trainer(monkeypatch, geometry_steps=2)
    initial = small_state()
    ply = tmp_path / "initial.ply"
    initial.save_ply(ply)
    original_model = model.perception.backbone.panoptic_decoder.embeddings.detach().clone()
    refinement_calls = []

    def refine_training(perception, views, state, *, pixel_stride):
        refinement_calls.append(pixel_stride)
        bias = perception["mask_embeddings"].sum(-1)[None].expand(2, -1) * .1
        return dict(perception=perception | dict(feedback_gaussian_ids=torch.tensor([0, 2]),
                                                feedback_shape_evidence=bias))

    model.feedback_refinement = object()
    monkeypatch.setattr(model, "refine_training", refine_training)

    class Scenes:
        def __len__(self):
            return 2

        def set_epoch(self, epoch):
            self.epoch = epoch

        def __getitem__(self, index):
            return scene_views(), dict(scene_id=f"scene{index:04d}_00", gaussian_ply=str(ply))

    loaded = []
    original_load = trainer._load_geometry

    def observe_load(meta, directory):
        assert all(reference() is None for reference in loaded)
        values = original_load(meta, directory)
        loaded.append(weakref.ref(values[0]))
        return values

    monkeypatch.setattr(trainer, "_load_geometry", observe_load)
    output = tmp_path / "first_run"
    records = trainer.train_epoch(Scenes(), 0, output_dir=output)
    assert len(records) == 2 and all(row["geometry_training"] for row in records)
    assert all(reference() is None for reference in loaded)
    assert trainer.steps == 1
    assert refinement_calls == [1, 1, 1, 1]
    assert not torch.equal(model.perception.backbone.panoptic_decoder.embeddings, original_model)
    first = {}
    for scene_id in ("scene0000_00", "scene0001_00"):
        saved = torch.load(output / "geometry" / scene_id / "checkpoint.pt", weights_only=False)
        first[scene_id] = saved
        assert saved["steps"] == 2
        for name, parameter in initial.named_parameters():
            assert not torch.equal(saved["gaussians"][name], parameter), name
        assert all(value["step"] == 2 for value in saved["optimizer"]["state"].values())
        assert not (output / "geometry" / scene_id / "checkpoint.tmp").exists()
    _, resumed, _ = model_and_trainer(monkeypatch, geometry_steps=2)
    assert resumed.resume(output / "latest.pt") == 1
    next_output = tmp_path / "continued_run"
    resumed.train_epoch(Scenes(), 1, output_dir=next_output)
    assert resumed.steps == 2
    for scene_id, old in first.items():
        saved = torch.load(next_output / "geometry" / scene_id / "checkpoint.pt", weights_only=False)
        assert saved["steps"] == 4
        assert all(value["step"] == 4 for value in saved["optimizer"]["state"].values())
        assert not torch.equal(saved["gaussians"]["means"], old["gaussians"]["means"])
