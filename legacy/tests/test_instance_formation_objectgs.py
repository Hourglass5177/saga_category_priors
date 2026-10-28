from pathlib import Path
from types import SimpleNamespace
import logging

import numpy as np
import pytest
import torch
from torch import nn

from category_priors.instance_formation.objectgs_adapter import (
    ObjectGSAdapter, ObjectGSSoftMembership, load_objectgs_modules,
    objectgs_camera, valid_probability_loss,
)
from category_priors.instance_formation.geometry_training import (
    ObjectGSTrainer, joint_geometry_step, make_joint_optimizer,
)


REPOSITORY = Path(__file__).resolve().parents[3] / ".agents/reference-code/20261027/ObjectGS"


@pytest.fixture
def upstream():
    if not (REPOSITORY / "scene/base_model.py").exists():
        pytest.skip("Requires the pinned ObjectGS checkout with experiments/instance_formation/patches/objectgs.patch")
    import yaml
    config = yaml.safe_load((REPOSITORY / "config/objectgs/3d/scannetpp_ovs/config.yaml").read_text())
    kwargs = dict(config["model_params"]["model_config"]["kwargs"])
    kwargs.update(device="cpu", soft_membership=True, feat_dim=4, n_offsets=2,
                  voxel_size=.1, update_depth=1, update_init_factor=1, render_mode="RGB")
    Model, losses = load_objectgs_modules(REPOSITORY)
    model = Model(**kwargs)
    model.explicit_gs = False
    model.set_appearance(1)
    # Conflicting input labels share a voxel: labels cannot become permanent boundaries.
    points = np.array([[0, 0, 2], [.01, 0, 2], [.3, 0, 2], [0, .3, 2], [.3, .3, 2]], np.float32)
    model.create_from_pcd(SimpleNamespace(points=points, label_ids=np.array([1, 2, 1, 2, 3])),
                          1., "", logging.getLogger("objectgs-test"))
    queries = nn.Parameter(torch.tensor([[1., .2], [-.3, 1.]]))
    adapter = ObjectGSAdapter(model, queries, feature_dim=2)
    adapter.membership.initialize_probabilities(torch.tensor([
        [.1, .8, .1], [.2, .1, .7], [.2, .6, .2], [.6, .2, .2],
    ]), queries)
    opt = SimpleNamespace(**config["optim_params"])
    opt.member_lr = .01
    opt.overlap = True
    opt.update_interval = 1
    opt.update_from = 0
    opt.start_stat = 0
    opt.update_until = 10
    opt.lambda_dssim = 0
    opt.densify_grad_threshold = 1e-9
    with torch.no_grad():
        model._offset[:, :, 0] = 2
        model.mlp_opacity[-2].weight.zero_()
        model.mlp_opacity[-2].bias.fill_(.5)
        model.mlp_cov[-1].weight.zero_()
        model.mlp_cov[-1].bias.copy_(torch.tensor([0, 0, 0, 1, 0, 0, 0.] * 2))
    return model, adapter, queries, opt, losses


def test_unknown_pixels_have_no_loss_and_queries_receive_gradients():
    head = ObjectGSSoftMembership(3, 2, 2, feature_dim=2)
    queries = nn.Parameter(torch.tensor([[1., .1], [-.2, 1.]]))
    with torch.no_grad():
        head.features.copy_(torch.tensor([[2., -1.], [-1., 2.], [.4, .2]]))
    probability = head(queries)
    target = torch.tensor([[0., 1., 0.], [0., 0., 1.], [-999., -999., -999.]])
    loss = valid_probability_loss(probability, target, torch.tensor([True, True, False]))
    loss["total"].backward()
    assert queries.grad.abs().sum() > 0
    assert head.features.grad[:2].abs().sum() > 0
    assert torch.equal(head.features.grad[2], torch.zeros(2))
    empty = valid_probability_loss(head(queries), target, torch.zeros(3, dtype=torch.bool))
    assert empty["total"].item() == 0


def test_actual_upstream_growth_and_prune_inherit_soft_members_and_adam(upstream):
    model, adapter, queries, opt, _ = upstream
    assert len(model.get_anchor) == 4  # five seeds, including conflicting labels in one voxel
    model.training_setup(opt)
    (-(adapter.membership(queries)[:, 1].log()).mean()).backward()
    model.optimizer.step()
    model.optimizer.zero_grad(set_to_none=True)
    previous = adapter.membership(queries).detach()
    previous_mean = model.optimizer.state[adapter.membership.features]["exp_avg"].clone()
    inherited = []
    original_growth = adapter.membership.growth_values

    def observe_growth(parent_ids, inverse, keep, shared_queries):
        source = adapter.membership(shared_queries).detach()
        expected = torch.stack([source[parent_ids[inverse == group]].mean(0)
                                for group in torch.where(keep)[0]])
        inherited.append(expected)
        return original_growth(parent_ids, inverse, keep, shared_queries)

    adapter.membership.growth_values = observe_growth
    torch.manual_seed(9)
    with torch.no_grad():
        model.anchor_growing(torch.ones(8), opt, torch.ones(8, dtype=torch.bool), 1)
    grown = adapter.membership(queries).detach()
    assert len(grown) > 4
    torch.testing.assert_close(grown[:4], previous)
    torch.testing.assert_close(grown[4:], torch.cat(inherited))
    state = model.optimizer.state[adapter.membership.features]
    torch.testing.assert_close(state["exp_avg"][:4], previous_mean)
    assert torch.count_nonzero(state["exp_avg"][4:]) == 0
    mask = torch.arange(len(grown)) % 3 == 0
    with torch.no_grad():
        returned = model.prune_anchor(mask)
    assert torch.equal(returned, mask)
    torch.testing.assert_close(adapter.membership(queries), grown[~mask])
    assert len(model.label_ids) == len(model.get_anchor) == len(model._anchor_mask)
    member_group = next(group for group in model.optimizer.param_groups if group["name"] == "member_features")
    assert member_group["params"][0] is adapter.membership.features
    adapter.membership(queries)[:, 1].sum().backward()
    assert adapter.membership.features.grad.abs().sum() > 0


def test_actual_upstream_run_densify_keeps_all_statistics_in_same_domain(upstream):
    model, adapter, queries, opt, _ = upstream
    model.training_setup(opt)
    with torch.no_grad():
        model.offset_denom.fill_(10)
        model.offset_gradient_accum.fill_(1)
        model.anchor_demon.fill_(10)
        model.anchor_opacity_accum.fill_(10)
        model.anchor_opacity_accum[0] = 0
        torch.manual_seed(9)
        model.run_densify(opt, 2)
    count = len(model.get_anchor)
    assert adapter.membership(queries).shape == (count, 3)
    assert len(adapter.membership.log_prior) == count
    assert len(model.anchor_opacity_accum) == len(model.anchor_demon) == count
    for name in ("offset_gradient_accum", "offset_denom", "offset_opacity_accum", "max_radii2D"):
        assert len(getattr(model, name)) == count * model.n_offsets


def differentiable_raster_stub(**kwargs):
    """Analytic unit-test kernel; this deliberately does not claim CUDA coverage."""
    assert "features" not in kwargs
    assert kwargs["sh_degree"] is None
    assert kwargs["channel_chunk"] == 32
    means2d = kwargs["means"][:, :2][None] * 2
    weights = means2d[0, :, 0].softmax(0)
    alpha = kwargs["opacities"].mean()
    pixel = (weights[:, None] * kwargs["colors"]).sum(0) * alpha
    pixel = pixel + kwargs["backgrounds"][0] * (1 - alpha)
    rendered = pixel[None, None, None].expand(1, kwargs["height"], kwargs["width"], -1)
    alphas = alpha.expand(1, kwargs["height"], kwargs["width"], 1)
    radii = torch.ones(1, len(weights), 2, dtype=torch.int32)
    return rendered, alphas, {"means2d": means2d, "radii": radii}


def test_joint_render_retains_query_and_geometry_gradients(upstream):
    model, adapter, queries, _, _ = upstream
    camera = objectgs_camera(torch.eye(3), torch.eye(4), 2, 2)
    package = adapter.render(camera, rasterization_fn=differentiable_raster_stub)
    probability = package["render_semantics"][0]
    torch.testing.assert_close(probability.sum(-1), torch.ones(2, 2))
    target = torch.zeros_like(probability)
    target[..., 1] = 1
    valid_probability_loss(probability, target, torch.ones(2, 2, dtype=torch.bool))["total"].backward()
    assert queries.grad.abs().sum() > 0
    assert model._offset.grad.abs().sum() > 0
    assert package["viewspace_points"].grad.abs().sum() > 0


def test_real_training_step_grows_and_checkpoint_resumes(upstream, tmp_path):
    model, adapter, queries, opt, losses = upstream
    trainer = ObjectGSTrainer(adapter, opt, ssim=losses.ssim)
    camera = objectgs_camera(torch.eye(3), torch.eye(4), 2, 2)
    target = torch.zeros(2, 2, 3)
    target[..., 1] = 1
    torch.manual_seed(9)
    metrics = trainer.step(camera, queries, target, torch.ones(2, 2, dtype=torch.bool),
                           torch.zeros(3, 2, 2), rasterization_fn=differentiable_raster_stub)
    assert metrics["iteration"] == 1
    assert metrics["anchors"] > 4
    saved = adapter.checkpoint()
    expected = adapter.membership(queries).detach().clone()
    adapter.restore(saved, opt)
    torch.testing.assert_close(adapter.membership(queries), expected)
    model.optimizer.zero_grad(set_to_none=True)
    adapter.membership(queries)[:, 1].sum().backward()
    model.optimizer.step()


def test_native_geometry_step_uses_both_parameter_groups():
    geometry, members = nn.Linear(1, 1, bias=False), nn.Linear(1, 2, bias=False)
    optimizer = make_joint_optimizer(geometry, members, geometry_lr=.1, member_lr=.1)
    before_geometry, before_members = geometry.weight.detach().clone(), members.weight.detach().clone()

    def render():
        feature = geometry(torch.ones(3, 1))
        return {"memberships": members(feature).softmax(-1)}

    joint_geometry_step(render, optimizer, torch.tensor([[1., 0.]] * 3), torch.ones(3, dtype=torch.bool))
    assert not torch.equal(geometry.weight, before_geometry)
    assert not torch.equal(members.weight, before_members)
