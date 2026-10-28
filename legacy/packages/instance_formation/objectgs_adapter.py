"""Soft shared-query membership for the pinned ObjectGS anchor representation.

The ObjectGS checkout supplies neural Gaussians, Adam resizing and densification.
This module supplies the membership head and the standard gsplat render call;
neither geometry nor object identities are detached from the training loss.
"""
from __future__ import annotations

import importlib
import math
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Callable

import torch
from torch import Tensor, nn
from torch.nn import functional as F


OBJECTGS_REVISION = "0f6842b0fa80b9bfe151c31b70c306cbc5eab788"
GSPLAT_REVISION = "512d366b67073d77ca099ede742683c165dfc23b"


def group_mean(values: Tensor, inverse: Tensor, groups: int) -> Tensor:
    """Average all contributing parents, without choosing a numeric object ID."""
    result = values.new_zeros((groups, *values.shape[1:]))
    result.index_add_(0, inverse, values)
    count = torch.bincount(inverse, minlength=groups).to(values)
    return result / count.clamp_min(1).reshape((-1,) + (1,) * (values.ndim - 1))


def group_max(values: Tensor, inverse: Tensor, groups: int) -> Tensor:
    """ObjectGS's original feature pooling using native PyTorch scatter-reduce."""
    result = values.new_full((groups, values.shape[1]), -torch.inf)
    return result.scatter_reduce_(0, inverse[:, None].expand_as(values), values,
                                  reduce="amax", include_self=False)


def spatial_voxels(points: Tensor, voxel_size: float) -> tuple[Tensor, Tensor]:
    """Build anchors from the full scene, independently of initial object IDs."""
    grid, inverse = torch.unique(torch.round(points / voxel_size).to(torch.int64),
                                 dim=0, return_inverse=True)
    return grid.to(points) * voxel_size, inverse


class ObjectGSSoftMembership(nn.Module):
    """Per-anchor features compete for shared queries and a background channel.

    ``queries`` stays an external tensor, so gradients reach the shared query
    decoder that produced it. The log-prior only initializes a grown anchor to
    its parents' mean probability; subsequent features and queries remain free
    to change that assignment. Channel zero denotes background.
    """

    def __init__(self, anchors: int, query_dim: int, num_queries: int, *,
                 feature_dim: int = 32, device=None, dtype=torch.float32):
        super().__init__()
        self.features = nn.Parameter(torch.empty(anchors, feature_dim, device=device, dtype=dtype))
        nn.init.normal_(self.features, std=0.01)
        self.query_projection = nn.Linear(query_dim, feature_dim, bias=False,
                                          device=device, dtype=dtype)
        if query_dim == feature_dim:
            with torch.no_grad():
                self.query_projection.weight.copy_(torch.eye(feature_dim, device=device, dtype=dtype))
        self.background_query = nn.Parameter(torch.zeros(feature_dim, device=device, dtype=dtype))
        self.background_bias = nn.Parameter(torch.zeros((), device=device, dtype=dtype))
        self.register_buffer("log_prior", torch.zeros(anchors, num_queries + 1, device=device, dtype=dtype))

    def raw_logits(self, features: Tensor, queries: Tensor) -> Tensor:
        keys = self.query_projection(queries)
        scale = math.sqrt(features.shape[-1])
        objects = features @ keys.T / scale
        background = features @ self.background_query[:, None] / scale + self.background_bias
        return torch.cat((background, objects), dim=-1)

    def forward(self, queries: Tensor, indices=None) -> Tensor:
        features = self.features if indices is None else self.features[indices]
        prior = self.log_prior if indices is None else self.log_prior[indices]
        return (self.raw_logits(features, queries) + prior).softmax(dim=-1)

    @torch.no_grad()
    def initialize_probabilities(self, probabilities: Tensor, queries: Tensor) -> None:
        probabilities = probabilities.to(self.features)
        probabilities = probabilities / probabilities.sum(-1, keepdim=True)
        self.log_prior.copy_(probabilities.clamp_min(1e-8).log()
                             - self.raw_logits(self.features, queries))

    @torch.no_grad()
    def growth_values(self, parent_ids: Tensor, inverse: Tensor, keep: Tensor,
                      queries: Tensor) -> tuple[Tensor, Tensor]:
        """Initialize a voxel from the exact mean of its parents' soft members."""
        groups = len(keep)
        features = group_mean(self.features[parent_ids], inverse, groups)[keep]
        probabilities = group_mean(self(queries, parent_ids), inverse, groups)[keep]
        prior = probabilities.clamp_min(1e-8).log() - self.raw_logits(features, queries)
        return features, prior

    def optimizer_groups(self, lr: float) -> list[dict]:
        # The upstream grow/prune code skips global groups containing "mlp".
        return [
            {"params": [self.features], "lr": lr, "name": "member_features"},
            {"params": [*self.query_projection.parameters(), self.background_query,
                        self.background_bias], "lr": lr, "name": "member_mlp"},
        ]


def valid_probability_loss(probability: Tensor, target: Tensor, valid: Tensor, *,
                           dice_weight: float = 1.0) -> dict[str, Tensor]:
    """BCE and Dice on rendered probabilities, excluding unknown pixels first.

    Inputs have channels last, including background. Targets use the same
    shared-query order. ``valid`` denotes known annotation, not depth validity.
    """
    valid = valid.to(device=probability.device, dtype=torch.bool)
    p, t = probability[valid], target.to(probability)[valid]
    if p.numel() == 0:
        zero = probability.sum() * 0
        return {"total": zero, "bce": zero, "dice": zero}
    p = p.clamp(1e-6, 1 - 1e-6)
    bce = F.binary_cross_entropy(p, t)
    intersection = (p * t).sum(0)
    dice = (1 - (2 * intersection + 1e-6) / (p.sum(0) + t.sum(0) + 1e-6)).mean()
    return {"total": bce + dice_weight * dice, "bce": bce, "dice": dice}


def load_objectgs_modules(repository: str | Path):
    """Load the patched model without importing SAGA's identically named scene."""
    repository = Path(repository).resolve()
    package = "_instance_formation_objectgs"
    for name, directory in ((package, repository), (package + ".scene", repository / "scene"),
                            (package + ".gaussian_renderer", repository / "gaussian_renderer")):
        module = ModuleType(name)
        module.__path__ = [str(directory)]
        sys.modules[name] = module
    model = importlib.import_module(package + ".scene.base_model")
    losses = importlib.import_module(package + ".utils.loss_utils")
    return model.GaussianModel, losses


def objectgs_camera(intrinsics: Tensor, world_to_camera: Tensor, width: int,
                    height: int, *, uid: int = 0) -> SimpleNamespace:
    """The camera fields consumed by upstream neural Gaussian generation."""
    center = torch.linalg.inv(world_to_camera)[:3, 3]
    return SimpleNamespace(fx=intrinsics[0, 0], fy=intrinsics[1, 1],
                           cx=intrinsics[0, 2], cy=intrinsics[1, 2],
                           image_width=int(width), image_height=int(height),
                           camera_center=center, world_view_transform=world_to_camera.T,
                           uid=uid, resolution_scale=1.0)


def render_objectgs(viewpoint_camera, pc, pipe, bg_color: Tensor, visible_mask=None,
                    training: bool = True, object_mask=None, *,
                    rasterization_fn: Callable | None = None) -> dict:
    """Joint RGB/member rasterization through the official arbitrary-D gsplat.

    A single projection supplies RGB and membership gradients to the upstream
    densification statistics. Residual transmittance belongs to background;
    the resulting member channels are probabilities summing to one.
    """
    if pc.gs_attr != "3D":
        raise ValueError("The ObjectGS joint branch uses the 3D Gaussian configuration")
    if visible_mask is None:
        visible_mask = torch.ones(len(pc.get_anchor), device=pc.get_anchor.device, dtype=torch.bool)
    if object_mask is not None:
        visible_mask = visible_mask & object_mask
    xyz, _, color, opacity, scales, quats, sh_degree, selection, members = \
        pc.generate_neural_gaussians(viewpoint_camera, visible_mask, training)
    if sh_degree is not None:
        from gsplat.cuda._wrapper import spherical_harmonics
        directions = xyz - viewpoint_camera.camera_center
        color = (spherical_harmonics(sh_degree, directions, color) + 0.5).clamp_min(0)
    if rasterization_fn is None:
        from gsplat import rasterization as rasterization_fn
    intrinsic = xyz.new_tensor([[viewpoint_camera.fx, 0, viewpoint_camera.cx],
                                [0, viewpoint_camera.fy, viewpoint_camera.cy], [0, 0, 1]])
    # Teacher RGB-D cameras use integer centers; gsplat samples x/y + .5.
    intrinsic[:2, 2] += .5
    background_members = members.new_zeros(members.shape[-1])
    background_members[0] = 1
    rendered, alpha, info = rasterization_fn(
        means=xyz, quats=quats, scales=scales, opacities=opacity.flatten(),
        colors=torch.cat((color, members), dim=-1),
        backgrounds=torch.cat((bg_color.to(xyz), background_members))[None],
        viewmats=viewpoint_camera.world_view_transform.T[None], Ks=intrinsic[None],
        width=viewpoint_camera.image_width, height=viewpoint_camera.image_height,
        sh_degree=None, render_mode=pc.render_mode, packed=False,
        channel_chunk=getattr(pipe, "channel_chunk", 32), absgrad=False,
    )
    member_end = 3 + members.shape[-1]
    radii = info["radii"].squeeze(0)
    if radii.ndim == 2:
        radii = radii.amax(-1)
    if info["means2d"].requires_grad:
        info["means2d"].retain_grad()
    return {
        "render": rendered[0, ..., :3].permute(2, 0, 1),
        "render_semantics": rendered[..., 3:member_end],
        "render_alphas": alpha[0].permute(2, 0, 1),
        "render_depth": rendered[0, ..., member_end:].permute(2, 0, 1)
            if rendered.shape[-1] > member_end else None,
        "scaling": scales, "opacity": opacity,
        "viewspace_points": info["means2d"], "radii": radii,
        "visibility_filter": radii > 0, "visible_mask": visible_mask,
        "selection_mask": selection,
    }


class ObjectGSAdapter:
    """Bind shared queries to an actual patched ObjectGS GaussianModel."""

    def __init__(self, gaussians, queries: Tensor, *, feature_dim: int = 32,
                 initial_features: Tensor | None = None,
                 initial_probabilities: Tensor | None = None):
        self.gaussians = gaussians
        self.prefilter = None
        gaussians.enable_soft_membership(queries, feature_dim=feature_dim)
        membership = gaussians.membership
        with torch.no_grad():
            if initial_features is not None:
                membership.features.copy_(initial_features.to(membership.features))
            if initial_probabilities is not None:
                membership.initialize_probabilities(initial_probabilities, queries)

    @property
    def membership(self) -> ObjectGSSoftMembership:
        return self.gaussians.membership

    def set_queries(self, queries: Tensor) -> None:
        self.gaussians.shared_queries = queries

    def render(self, camera, *, queries: Tensor | None = None, background=None,
               pipe=None, rasterization_fn=None) -> dict:
        if queries is not None:
            self.set_queries(queries)
        model = self.gaussians
        if background is None:
            background = model.get_anchor.new_zeros(3)
        if pipe is None:
            pipe = SimpleNamespace(channel_chunk=32)
        model.set_anchor_mask()
        visible = (self.prefilter(camera, model) if getattr(pipe, "add_prefilter", False)
                   and self.prefilter is not None else model._anchor_mask)
        return render_objectgs(camera, model, pipe, background, visible,
                               rasterization_fn=rasterization_fn)

    def checkpoint(self) -> dict:
        model = self.gaussians
        tensors = ("_anchor", "_offset", "_anchor_feat", "_scaling", "_rotation",
                   "anchor_opacity_accum", "anchor_demon", "offset_opacity_accum",
                   "offset_gradient_accum", "offset_denom", "max_radii2D")
        result = {
            "objectgs_revision": OBJECTGS_REVISION,
            "tensors": {name: getattr(model, name).detach().cpu() for name in tensors},
            "membership": {name: value.detach().cpu() for name, value in self.membership.state_dict().items()},
            "mlps": {name: getattr(model, name).state_dict() for name in ("mlp_color", "mlp_cov", "mlp_opacity")},
            "optimizer": model.optimizer.state_dict(),
            "spatial_lr_scale": model.spatial_lr_scale,
            "active_sh_degree": model.active_sh_degree,
        }
        if model.appearance_dim:
            result["appearance"] = model.embedding_appearance.state_dict()
        return result

    def restore(self, saved: dict, optim_config) -> None:
        """Restore variable-size anchor and member parameters before Adam state."""
        model = self.gaussians
        for name, value in saved["tensors"].items():
            value = value.to(model.device)
            if name.startswith("_"):
                value = nn.Parameter(value, requires_grad=name != "_rotation")
            setattr(model, name, value)
        state = saved["membership"]
        self.membership.features = nn.Parameter(state["features"].to(model.device))
        self.membership.log_prior = state["log_prior"].to(model.device)
        self.membership.load_state_dict(state)
        model.spatial_lr_scale = saved["spatial_lr_scale"]
        model.active_sh_degree = saved["active_sh_degree"]
        model.label_ids = torch.zeros((len(model.get_anchor), 1), dtype=torch.long, device=model.device)
        model.set_anchor_mask()
        model.training_setup(optim_config)
        # training_setup initializes statistics; resume their accumulated values.
        for name, value in saved["tensors"].items():
            if not name.startswith("_"):
                setattr(model, name, value.to(model.device))
        for name, state in saved["mlps"].items():
            getattr(model, name).load_state_dict(state)
        if model.appearance_dim:
            model.embedding_appearance.load_state_dict(saved["appearance"])
        model.optimizer.load_state_dict(saved["optimizer"])
