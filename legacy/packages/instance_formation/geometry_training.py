"""Joint geometry/member updates and the ObjectGS shared-query training entry.

Run from saga with ``python -m category_priors.instance_formation.geometry_training
--objectgs-repo REPO --manifest SCENE.json --output RUN``. The pinned upstream
configuration supplies the 30k-step anchor training schedule; manifest overrides
and --iterations change actual optimization settings rather than a mock runner.
"""
from __future__ import annotations

import argparse
import importlib
import json
import logging
import random
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Iterable

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .objectgs_adapter import (
    ObjectGSAdapter, group_mean, load_objectgs_modules, objectgs_camera,
    valid_probability_loss,
)


def make_joint_optimizer(geometry: nn.Module, member_model: nn.Module, *,
                         geometry_lr: float = 1e-4, member_lr: float = 1e-3,
                         **adam_kwargs) -> torch.optim.Adam:
    """Accept ordinary modules, without coupling to one Gaussian state class."""
    geometry_parameters = [p for p in geometry.parameters() if p.requires_grad]
    geometry_ids = {id(p) for p in geometry_parameters}
    member_parameters = [p for p in member_model.parameters()
                         if p.requires_grad and id(p) not in geometry_ids]
    return torch.optim.Adam([
        {"params": geometry_parameters, "lr": geometry_lr, "name": "geometry"},
        {"params": member_parameters, "lr": member_lr, "name": "membership"},
    ], **adam_kwargs)


def joint_geometry_step(render: Callable[[], dict[str, Tensor]],
                        optimizer: torch.optim.Optimizer,
                        target_probabilities: Tensor, valid_mask: Tensor, *,
                        rgb_target: Tensor | None = None, member_weight: float = 1.0,
                        rgb_weight: float = 1.0,
                        extra_loss: Callable[[dict[str, Tensor]], Tensor] | None = None) -> dict[str, Tensor]:
    """Update native Gaussian/module parameters through an actual render graph.

    The closure returns ``memberships[..., K+1]`` and optionally ``rgb``. It can
    call the shared renderer and member model in any order; no cached T-alpha
    edge is used as a substitute for geometry gradients.
    """
    optimizer.zero_grad(set_to_none=True)
    rendered = render()
    losses = valid_probability_loss(rendered["memberships"], target_probabilities, valid_mask)
    total = member_weight * losses["total"]
    if rgb_target is not None:
        losses["rgb"] = F.l1_loss(rendered["rgb"], rgb_target.to(rendered["rgb"]))
        total = total + rgb_weight * losses["rgb"]
    if extra_loss is not None:
        losses["prior"] = extra_loss(rendered)
        total = total + losses["prior"]
    total.backward()
    optimizer.step()
    return {**{key: value.detach() for key, value in losses.items()}, "total": total.detach()}


class ObjectGSTrainer:
    """Reuse upstream RGB/scale losses and its full grow/prune/statistics path."""

    def __init__(self, adapter: ObjectGSAdapter, optim_config, *, pipeline=None,
                 ssim: Callable | None = None, background: Tensor | None = None):
        self.adapter = adapter
        self.model = adapter.gaussians
        self.opt = optim_config
        self.pipeline = pipeline or SimpleNamespace(channel_chunk=32, add_prefilter=False)
        self.ssim = ssim
        self.background = self.model.get_anchor.new_zeros(3) if background is None else background
        self.iteration = 0
        self.stat_steps = 0
        self.model.training_setup(optim_config)

    def step(self, camera, queries: Tensor, target_probabilities: Tensor,
             valid_mask: Tensor, rgb: Tensor, *,
             extra_loss: Callable[[object, dict], Tensor] | None = None,
             query_optimizer: torch.optim.Optimizer | None = None,
             rasterization_fn: Callable | None = None) -> dict[str, float | int]:
        self.iteration += 1
        model, opt = self.model, self.opt
        model.train()
        model.update_learning_rate(self.iteration)
        model.optimizer.zero_grad(set_to_none=True)
        if query_optimizer is not None:
            query_optimizer.zero_grad(set_to_none=True)
        package = self.adapter.render(camera, queries=queries, background=self.background,
                                      pipe=self.pipeline, rasterization_fn=rasterization_fn)
        rgb = rgb.to(package["render"])
        l1 = F.l1_loss(package["render"], rgb)
        ssim_weight = opt.lambda_dssim
        image_loss = (1 - ssim_weight) * l1
        if ssim_weight:
            if self.ssim is None:
                raise ValueError("Pass ObjectGS's SSIM implementation when lambda_dssim is nonzero")
            image_loss = image_loss + ssim_weight * (1 - self.ssim(package["render"], rgb))
        members = valid_probability_loss(package["render_semantics"][0],
                                          target_probabilities, valid_mask)
        scale_loss = (package["scaling"].prod(-1).mean() if package["scaling"].numel()
                      else image_loss * 0)
        total = image_loss + opt.lambda_object_loss * members["total"] + opt.lambda_dreg * scale_loss
        prior = image_loss * 0 if extra_loss is None else extra_loss(model, package)
        total = total + prior
        total.backward()
        collect = opt.start_stat < self.iteration < opt.update_until
        with torch.no_grad():
            if collect:
                model.training_statis(opt, package, camera.image_width, camera.image_height)
                self.stat_steps += 1
        # Use this step's gradient before densification replaces Parameter objects.
        model.optimizer.step()
        if query_optimizer is not None:
            query_optimizer.step()
        with torch.no_grad():
            if (collect and opt.densification and self.iteration > opt.update_from
                    and self.stat_steps % opt.update_interval == 0):
                model.run_densify(opt, self.iteration)
        return {"iteration": self.iteration, "anchors": len(model.get_anchor),
                "loss": float(total.detach()), "rgb": float(image_loss.detach()),
                "member_bce": float(members["bce"].detach()),
                "member_dice": float(members["dice"].detach()),
                "prior": float(prior.detach())}

    def save(self, path: str | Path, queries: Tensor, *, model_config: dict,
             query_optimizer: torch.optim.Optimizer | None = None) -> None:
        saved = self.adapter.checkpoint()
        saved.update(iteration=self.iteration, stat_steps=self.stat_steps,
                     queries=queries.detach().cpu(), model_config=model_config,
                     optim_config=vars(self.opt), pipeline=vars(self.pipeline))
        if query_optimizer is not None:
            saved["query_optimizer"] = query_optimizer.state_dict()
        torch.save(saved, path)

    def restore(self, saved: dict, *, query_optimizer=None) -> None:
        self.adapter.restore(saved, self.opt)
        self.iteration = saved["iteration"]
        self.stat_steps = saved["stat_steps"]
        if query_optimizer is not None:
            query_optimizer.load_state_dict(saved["query_optimizer"])


def _path(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def _array(path: Path) -> Tensor:
    if path.suffix in (".pt", ".pth"):
        value = torch.load(path, map_location="cpu", weights_only=True)
        return value["queries"] if isinstance(value, dict) else value
    return torch.from_numpy(np.load(path, allow_pickle=False).copy())


def load_objectgs_view(path: str | Path, *, device, uid=0) -> tuple:
    """Read an aligned full-image sample prepared by the shared-query pipeline.

    NPZ keys: rgb[H,W,3], intrinsics[3,3], world_to_camera[4,4],
    target_probabilities[H,W,K+1], valid_mask[H,W]. These are real observations
    and query-aligned training targets; instance matching stays in the shared
    pipeline instead of silently assigning a different identity in every view.
    """
    with np.load(path, allow_pickle=False) as saved:
        rgb_array = saved["rgb"]
        rgb = torch.from_numpy(rgb_array.copy()).to(device=device, dtype=torch.float32)
        if rgb_array.dtype == np.uint8:
            rgb = rgb / 255
        intrinsic = torch.from_numpy(saved["intrinsics"].copy()).to(device=device, dtype=torch.float32)
        extrinsic = torch.from_numpy(saved["world_to_camera"].copy()).to(device=device, dtype=torch.float32)
        targets = torch.from_numpy(saved["target_probabilities"].copy()).to(device=device, dtype=torch.float32)
        valid = torch.from_numpy(saved["valid_mask"].copy()).to(device=device, dtype=torch.bool)
    height, width = rgb.shape[:2]
    return (objectgs_camera(intrinsic, extrinsic, width, height, uid=uid),
            rgb.permute(2, 0, 1), targets, valid)


def train_objectgs(manifest_path: str | Path, repository: str | Path,
                   output: str | Path, *, iterations: int | None = None,
                   device: str = "cuda", resume: str | Path | None = None,
                   train_queries: bool = False, seed: int = 0,
                   save_every: int = 1000) -> dict:
    """Fit the independent ObjectGS anchor branch from full-scene Gaussian seeds."""
    import yaml
    from plyfile import PlyData

    manifest_path, repository, output = Path(manifest_path), Path(repository), Path(output)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    root = manifest_path.parent
    config_path = repository / "config/objectgs/3d/scannetpp_ovs/config.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    model_config = dict(config["model_params"]["model_config"]["kwargs"])
    model_config.update(manifest.get("model", {}))
    model_config.update(device=device, soft_membership=True)
    optim = {**config["optim_params"], **manifest.get("optimization", {})}
    if iterations is not None:
        optim["iterations"] = iterations
    pipeline = SimpleNamespace(**{**config["pipeline_params"], **manifest.get("pipeline", {})})
    torch.manual_seed(seed)
    generator = random.Random(seed)
    Model, losses = load_objectgs_modules(repository)
    queries = _array(_path(root, manifest["queries"])).to(device=device, dtype=torch.float32)
    saved = None if resume is None else torch.load(resume, map_location=device, weights_only=False)
    if saved is not None:
        queries = saved["queries"].to(device)
        model_config = {**saved["model_config"], "device": device}
    if train_queries:
        queries = nn.Parameter(queries)
    model = Model(**model_config)
    model.explicit_gs = False
    model.weed_ratio = 0.0
    model.set_appearance(len(manifest["views"]))
    if saved is None:
        vertex = PlyData.read(str(_path(root, manifest["seed_ply"])), mmap="r")["vertex"]
        points = np.column_stack([vertex[key] for key in ("x", "y", "z")]).astype(np.float32)
        # These centres seed anchors; this does not claim to import native SH or covariance.
        model.create_from_pcd(SimpleNamespace(points=points), manifest.get("spatial_lr_scale", 1.0),
                              "", logging.getLogger("objectgs"))
        model_config["voxel_size"] = model.voxel_size
    else:
        model._anchor = nn.Parameter(saved["tensors"]["_anchor"].to(device))
    initial_probability = None
    if saved is None and manifest.get("initial_probabilities"):
        initial_probability = _array(_path(root, manifest["initial_probabilities"])).to(device)
        initial_probability = group_mean(initial_probability, model.seed_voxel_inverse, len(model.get_anchor))
    member_dim = (saved["membership"]["features"].shape[-1] if saved is not None
                  else manifest.get("member_feature_dim", 32))
    adapter = ObjectGSAdapter(model, queries, feature_dim=member_dim,
                              initial_probabilities=initial_probability)
    if pipeline.add_prefilter:
        package = model.__class__.__module__.rsplit(".scene.", 1)[0]
        adapter.prefilter = importlib.import_module(package + ".gaussian_renderer.render").prefilter_voxel
    trainer = ObjectGSTrainer(adapter, SimpleNamespace(**optim), pipeline=pipeline, ssim=losses.ssim)
    query_optimizer = torch.optim.Adam([queries], lr=manifest.get("query_lr", 1e-4)) if train_queries else None
    if saved is not None:
        trainer.restore(saved, query_optimizer=query_optimizer)
    output.mkdir(parents=True, exist_ok=True)
    order: list[int] = []
    metrics = {}
    while trainer.iteration < trainer.opt.iterations:
        if not order:
            order = list(range(len(manifest["views"])))
            generator.shuffle(order)
        index = order.pop()
        row = manifest["views"][index]
        path = row["arrays"] if isinstance(row, dict) else row
        camera, rgb, targets, valid = load_objectgs_view(_path(root, path), device=device, uid=index)
        metrics = trainer.step(camera, queries, targets, valid, rgb, query_optimizer=query_optimizer)
        if trainer.iteration % 10 == 0 or trainer.iteration == 1:
            print(json.dumps(metrics), flush=True)
        if trainer.iteration % save_every == 0 or trainer.iteration == trainer.opt.iterations:
            trainer.save(output / "checkpoint.pt", queries, model_config=model_config,
                         query_optimizer=query_optimizer)
    return metrics


def main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--objectgs-repo", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--iterations", type=int)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--train-queries", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save-every", type=int, default=1000)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    train_objectgs(args.manifest, args.objectgs_repo, args.output, iterations=args.iterations,
                   device=args.device, resume=args.resume, train_queries=args.train_queries,
                   seed=args.seed, save_every=args.save_every)


if __name__ == "__main__":
    main()
