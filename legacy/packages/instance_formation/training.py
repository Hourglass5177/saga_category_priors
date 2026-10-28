"""Shared-query training with optional native Gaussian joint optimization."""
from __future__ import annotations

from contextlib import nullcontext
import math
from pathlib import Path
import random

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .data import camera_from_view, physical_id
from .gaussians import GaussianState
from .model import optimizer_groups
from .panoptic_supervision import PanopticSupervision, pack_panoptic_supervision
from .rendering import concatenate_rays, lift_features, pixel_grid, sample_image_features


def move_views(views, device):
    return [{k: value.to(device) if isinstance(value, torch.Tensor) else value
             for k, value in view.items()} for view in views]


def matched_membership_targets(perception, views, classes, criterion):
    """Reuse upstream matching and its explicit known-pixel domain."""
    packed, gt_views = pack_panoptic_supervision(perception, views, classes)
    device = packed["pred_logits"].device
    targets = criterion.loss._prepare_targets(gt_views, classes, device)
    match = criterion.loss.criterion.matcher(packed, targets)[0]
    query_ids, target_ids = (torch.as_tensor(x, device=device, dtype=torch.long) for x in match)
    return query_ids, targets[0]["masks"][target_ids], targets[0]["valid"]


def masked_membership_loss(probabilities, truth, valid, *, mask_weight=20., dice_weight=1.):
    """Unknown pixels contribute neither positive nor negative mask evidence."""
    if probabilities.shape[-1] == 0:
        return probabilities.sum() * 0
    p, target = probabilities.float(), truth.float()
    w = valid[:, None].to(p)
    with torch.autocast(device_type=p.device.type, enabled=False):
        bce = (F.binary_cross_entropy(p.clamp(1e-6, 1 - 1e-6), target, reduction="none") * w).sum()
    bce = bce / (w.sum().clamp_min(1) * p.shape[-1])
    dice = 1 - (2 * (p * target * w).sum(0) + 1) / ((p * w).sum(0) + (target * w).sum(0) + 1)
    return mask_weight * bce + dice_weight * dice.mean()


def membership_supervision(result, views, classes, criterion):
    """Supervise the fixed-geometry observation path using shared query IDs."""
    query_ids, masks, known = matched_membership_targets(result["perception"], views, classes, criterion)
    probabilities = result["rendered_memberships"][:, query_ids + 1]
    binary, valid = [], []
    for v, pixels in enumerate(result["pixels"]):
        x, y = pixels[:, 0].long(), pixels[:, 1].long()
        binary.append(masks[:, v, y, x].T)
        valid.append(known[v, y, x])
    return masked_membership_loss(probabilities, torch.cat(binary).to(probabilities), torch.cat(valid))


def decode_matched_memberships(model, state, visible_ids, features, support, embeddings,
                              query_ids, *, chunk_size=16384,
                              shape_evidence_ids=None, shape_evidence=None):
    """Decode every Gaussian, retaining only the matched rendering channels.

    Every block normalizes over the complete shared query set and the unknown
    channel. Checkpointing avoids retaining full N-by-Q logits or an additional
    N-by-feature_dim tensor. Unobserved Gaussians retain geometric evidence.
    """
    center = state.means.detach().mean(0)
    extent = (state.means.detach() - center).square().sum(-1).mean().sqrt().clamp_min(1e-4)

    def decode(ids, compact_features, compact_support, mask_embeddings, evidence):
        if len(visible_ids):
            local = torch.searchsorted(visible_ids, ids).clamp_max(len(visible_ids) - 1)
            observed = visible_ids[local] == ids
            block_features = compact_features[local] * observed[:, None].to(compact_features)
            block_support = compact_support[local] * observed.to(compact_support)
        else:
            block_features = compact_features.new_zeros((len(ids), compact_features.shape[-1]))
            block_support = compact_support.new_zeros(len(ids))
        block_evidence = None
        if evidence is not None and len(shape_evidence_ids):
            rows = torch.searchsorted(shape_evidence_ids, ids).clamp_max(len(shape_evidence_ids) - 1)
            observed = shape_evidence_ids[rows] == ids
            block_evidence = evidence[rows] * observed[:, None].to(evidence)
        logits = model.membership(state, ids, block_features, block_support, mask_embeddings,
                                  scene_statistics=(center, extent), chunk_size=chunk_size,
                                  shape_evidence=block_evidence)
        return logits.float().softmax(-1)[:, query_ids + 1]

    blocks = []
    for begin in range(0, len(state.means), chunk_size):
        ids = torch.arange(begin, min(begin + chunk_size, len(state.means)), device=state.means.device)
        blocks.append(checkpoint(decode, ids, features, support, embeddings, shape_evidence,
                                 use_reentrant=False))
    return torch.cat(blocks)


def native_geometry_losses(model, perception, views, state, classes, criterion, *,
                           pixel_stride=4, gaussian_chunk_size=16384,
                           mask_weight=20., dice_weight=1.):
    """Use standard differentiable gsplat renders for geometry and membership.

    Contributor weights are detached observations used only for feature lifting.
    They are never reused as the geometry-training renderer. RGB and registered
    depth use their own validity, independent of missing semantic annotations.
    """
    cameras = [camera_from_view(view) for view in views]
    pixels = [pixel_grid(c, stride=pixel_stride, device=state.means.device) for c in cameras]
    query_ids, masks, known = matched_membership_targets(perception, views, classes, criterion)
    probabilities = None
    if len(query_ids):
        with torch.no_grad():
            bundles = [model.renderer.contributions(state, c, p) for c, p in zip(cameras, pixels)]
        sampled = [sample_image_features(f, p, c.width, c.height)
                   for f, p, c in zip(perception["mask_features"], pixels, cameras)]
        ids, features, support = lift_features(concatenate_rays(bundles), torch.cat(sampled), len(state.means))
        probabilities = decode_matched_memberships(
            model, state, ids, features, support, perception["mask_embeddings"], query_ids,
            chunk_size=gaussian_chunk_size,
            shape_evidence_ids=perception.get("feedback_gaussian_ids"),
            shape_evidence=perception.get("feedback_shape_evidence"))
    rendered_members, truth, valid = [], [], []
    rgb_losses, depth_losses = [], []
    for v, (view, camera, p) in enumerate(zip(views, cameras, pixels)):
        # This path preserves gradients to means/scales/rotations/opacity/SH.
        rendered, _, _ = model.renderer.render(state, camera, depth=True)
        target_rgb = view["img"].permute(1, 2, 0).to(rendered).add(1).mul(.5)
        rgb_losses.append(F.l1_loss(rendered[..., :3], target_rgb))
        target_depth = view["depthmap"].to(rendered)
        depth_valid = view["valid_depth"].bool() & torch.isfinite(target_depth) & (target_depth > 0)
        depth_losses.append((rendered[..., 3][depth_valid] - target_depth[depth_valid]).abs().sum()
                            / depth_valid.sum().clamp_min(1))
        if probabilities is not None:
            member_image, _, _ = model.renderer.render(state, camera, probabilities)
            x, y = p[:, 0].long(), p[:, 1].long()
            rendered_members.append(member_image[y, x])
            truth.append(masks[:, v, y, x].T)
            valid.append(known[v, y, x])
    member = (masked_membership_loss(torch.cat(rendered_members), torch.cat(truth), torch.cat(valid),
                                     mask_weight=mask_weight, dice_weight=dice_weight)
              if rendered_members else perception["pred_logits"].sum() * 0)
    return dict(membership=member, rgb=torch.stack(rgb_losses).mean(), depth=torch.stack(depth_losses).mean())


def _cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: _cpu_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu_tree(item) for item in value)
    return value


class FormationTrainer:
    def __init__(self, model, classes, config, *, device="cuda"):
        self.model, self.classes, self.config = model.to(device), classes, dict(config)
        self.device = torch.device(device)
        self.supervision = self.config.get("supervision", "auto")
        if self.supervision not in {"auto", "perception", "gaussian"}:
            raise ValueError("supervision must be auto, perception or gaussian")
        if self.supervision == "perception" and (
                self.config.get("geometry_training", False) or model.feedback_refinement is not None):
            raise ValueError("Perception supervision excludes geometry optimization and GenIA feedback")
        self.criterion = PanopticSupervision(
            label_mode=model.perception.backbone.panoptic_decoder.label_mode,
            num_points=config.get("mask_points", 12288),
            class_weight=config.get("class_weight", 1), mask_weight=config.get("mask_weight", 20),
            dice_weight=config.get("dice_weight", 1)).to(device)
        groups = optimizer_groups(model, old_lr=config.get("pretrained_lr", 1e-5),
                                   new_lr=config.get("new_module_lr", 1e-4),
                                   weight_decay=config.get("weight_decay", .05))
        self.optimizer = torch.optim.AdamW(groups, betas=tuple(config.get("adam_betas", (.9, .95))))
        self.base_lrs = [g["lr"] for g in groups]
        self.steps = 0
        self.geometry_directory = None
        self.geometry_resume_directory = None
        self.best_validation = None
        self.best_validation_epoch = None

    def _load_geometry(self, meta, directory):
        path = Path(directory) / meta["scene_id"] / "checkpoint.pt"
        source = path
        if not source.is_file() and self.geometry_resume_directory is not None:
            source = self.geometry_resume_directory / meta["scene_id"] / "checkpoint.pt"
        saved = torch.load(source, map_location=self.device, weights_only=False) if source.is_file() else None
        if saved is None:
            state = GaussianState.from_ply(meta["gaussian_ply"], device=self.device, trainable=True)
        else:
            values = saved["gaussians"]
            state = GaussianState(*(values[key] for key in (
                "means", "log_scales", "rotations", "opacity_logits", "sh")), original_ids=values["original_ids"])
        groups = state.optimizer_groups(self.config.get("geometry_spatial_lr_scale", 1.))
        learning_rates = [group["lr"] * self.config.get("geometry_lr_scale", .1) for group in groups]
        optimizer = torch.optim.Adam(groups, eps=1e-15)
        if saved is not None:
            optimizer.load_state_dict(saved["optimizer"])
        for group, lr in zip(optimizer.param_groups, learning_rates):
            group["lr"] = lr
        return state, optimizer, (0 if saved is None else saved["steps"]), path

    @staticmethod
    def _save_geometry(path, state, optimizer, *, scene_id, steps, epoch):
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        torch.save(dict(gaussians=_cpu_tree(state.state_dict()), optimizer=_cpu_tree(optimizer.state_dict()),
                        scene_id=scene_id, steps=steps, epoch=epoch), temporary)
        temporary.replace(path)

    def train_epoch(self, dataset, epoch, *, output_dir=None, save_checkpoint=True):
        # Each resumed epoch uses the same stochastic stream as an uninterrupted
        # run, independent of validation or model construction before it.
        epoch_seed = int(self.config.get("seed", 20261026)) + int(epoch)
        random.seed(epoch_seed)
        np.random.seed(epoch_seed % 2**32)
        torch.manual_seed(epoch_seed)
        geometry_training = self.config.get("geometry_training", False)
        if geometry_training and output_dir is None:
            raise ValueError("geometry_training requires output_dir for per-scene geometry and Adam states")
        if geometry_training:
            self.geometry_directory = Path(output_dir).resolve() / "geometry"
        self.model.train()
        for name, child in self.model.perception.backbone.named_children():
            if name != "panoptic_decoder":
                child.eval()
        dataset.set_epoch(epoch)
        accumulation = int(self.config.get("gradient_accumulation", 4))
        geometry_steps = int(self.config.get("geometry_steps_per_scene", 1)) if geometry_training else 1
        if accumulation < 1 or geometry_steps < 1:
            raise ValueError("gradient_accumulation and geometry_steps_per_scene must be positive")
        self.optimizer.zero_grad(set_to_none=True)
        totals = []
        order = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(self.config.get("seed", 20261026) + epoch))
        for position, scene_index in enumerate(order.tolist()):
            progress = (epoch + position / len(dataset)) / self.config.get("epochs", 200)
            multiplier = .1 + .9 * .5 * (1 + math.cos(math.pi * min(progress, 1.)))
            for group, lr in zip(self.optimizer.param_groups, self.base_lrs):
                group["lr"] = lr * multiplier
            views, meta = dataset[scene_index]
            views = move_views(views, self.device)
            state, geometry_optimizer = None, None
            has_gaussians = bool(meta.get("gaussian_ply") and Path(meta["gaussian_ply"]).is_file())
            if self.supervision == "gaussian" and not has_gaussians:
                raise FileNotFoundError(f"Gaussian supervision requires a PLY for {meta['scene_id']}")
            if geometry_training:
                state, geometry_optimizer, scene_steps, geometry_path = self._load_geometry(meta, self.geometry_directory)
                for geometry_group in geometry_optimizer.param_groups:
                    geometry_group["lr"] *= multiplier
                del geometry_group
            elif self.supervision != "perception" and has_gaussians:
                state = GaussianState.from_ply(meta["gaussian_ply"], device=self.device)
            use_amp = self.device.type == "cuda" and self.config.get("amp") == "bf16"
            group_size = min(accumulation, len(dataset) - (position // accumulation) * accumulation)
            scene_values = []
            for _ in range(geometry_steps):
                if geometry_optimizer is not None:
                    geometry_optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16) if use_amp else nullcontext():
                    if geometry_training:
                        perception = self.model.perceive(views, self.classes)
                        if self.model.feedback_refinement is not None:
                            refined = self.model.refine_training(
                                perception, views, state, pixel_stride=self.config.get("pixel_stride", 4))
                            perception = refined["perception"]
                            del refined
                        components = native_geometry_losses(
                            self.model, perception, views, state, self.classes, self.criterion,
                            pixel_stride=self.config.get("pixel_stride", 4),
                            gaussian_chunk_size=self.config.get("geometry_gaussian_chunk_size", 16384),
                            mask_weight=self.config.get("mask_weight", 20), dice_weight=self.config.get("dice_weight", 1))
                        member, rgb, depth = (components[key] for key in ("membership", "rgb", "depth"))
                    else:
                        result = self.model(views, self.classes, state, pixel_stride=self.config.get("pixel_stride", 4))
                        perception = result["perception"]
                        member = (membership_supervision(result, views, self.classes, self.criterion)
                                  if state is not None else perception["pred_logits"].new_zeros(()))
                        rgb = depth = member.new_zeros(())
                    visual, details = self.criterion(perception, views, self.classes)
                    loss = (visual + self.config.get("membership_weight", 1.) * member
                            + self.config.get("geometry_rgb_weight", 1.) * rgb
                            + self.config.get("geometry_depth_weight", .1) * depth)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite training loss for {meta['scene_id']}")
                if not torch.isfinite(loss.detach()).all():
                    raise FloatingPointError(f"Nonfinite training loss at epoch {epoch}, scene {meta['scene_id']}")
                (loss / (group_size * geometry_steps)).backward()
                if geometry_optimizer is not None:
                    # Network gradients average scenes/inner steps; scene geometry
                    # receives each inner objective at its native optimization scale.
                    for parameter in state.parameters():
                        if parameter.grad is not None:
                            parameter.grad.mul_(group_size * geometry_steps)
                    del parameter
                    geometry_optimizer.step()
                    geometry_optimizer.zero_grad(set_to_none=True)
                    scene_steps += 1
                scene_values.append(dict(loss=float(loss.detach()), visual=float(visual.detach()),
                                         membership=float(member.detach()), rgb=float(rgb.detach()), depth=float(depth.detach())))
                del loss, visual, member, rgb, depth, perception, details
                if geometry_training:
                    del components
                else:
                    del result
            if geometry_optimizer is not None:
                self._save_geometry(geometry_path, state, geometry_optimizer, scene_id=meta["scene_id"],
                                    steps=scene_steps, epoch=epoch)
            if (position + 1) % accumulation == 0 or position + 1 == len(dataset):
                self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)
                self.steps += 1
            value = dict(scene=meta["scene_id"], has_gaussians=state is not None,
                         supervision=self.supervision,
                         geometry_training=geometry_training,
                         **{key: sum(row[key] for row in scene_values) / len(scene_values) for key in scene_values[0]})
            totals.append(value)
            print(value, flush=True)
            del state, geometry_optimizer, views
        if output_dir is not None and save_checkpoint:
            self.save(Path(output_dir) / "latest.pt", epoch)
        return totals

    @torch.no_grad()
    def validate_perception(self, dataset):
        """Fixed-view, fixed-point 2D loss, equally weighted by physical scene.

        This is a development metric for the perception stage, not 3D AP.
        It never invokes Gaussian loading, generation, or an optimizer update.
        """
        if not len(dataset):
            raise ValueError("Development dataset must be nonempty")
        modes = {module: module.training for module in self.model.modules()}
        criterion_modes = {module: module.training for module in self.criterion.modules()}
        old_epoch = getattr(dataset, "epoch", 0)
        rows, grouped = [], {}
        devices = [self.device.index if self.device.index is not None else torch.cuda.current_device()] \
            if self.device.type == "cuda" else []
        try:
            self.model.eval()
            self.criterion.eval()
            dataset.set_epoch(0)
            with torch.random.fork_rng(devices=devices):
                for index in range(len(dataset)):
                    torch.manual_seed(int(self.config.get("validation_seed", self.config.get("seed", 20261026))) + index)
                    views, meta = dataset[index]
                    views = move_views(views, self.device)
                    use_amp = self.device.type == "cuda" and self.config.get("amp") == "bf16"
                    with torch.autocast("cuda", dtype=torch.bfloat16) if use_amp else nullcontext():
                        perception = self.model.perceive(views, self.classes)
                        loss, _ = self.criterion(perception, views, self.classes)
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"Nonfinite development loss for {meta['scene_id']}")
                    value = float(loss)
                    identity = meta.get("physical_scene_id") or physical_id(meta["scene_id"])
                    row = dict(scene=meta["scene_id"], physical_scene=identity, loss=value,
                               frames=[int(view["frame_index"]) for view in views if "frame_index" in view])
                    rows.append(row)
                    grouped.setdefault(identity, []).append(value)
                    print(dict(validation_2d=row), flush=True)
                    del views, perception, loss
        finally:
            dataset.set_epoch(old_epoch)
            for module, training in modes.items():
                module.training = training
            for module, training in criterion_modes.items():
                module.training = training
        physical = {key: sum(values) / len(values) for key, values in grouped.items()}
        return dict(metric="physical_scene_mean_2d_panoptic_loss", three_dimensional_ap=False,
                    fixed_view_epoch=0, point_sampling_seed=int(self.config.get("validation_seed", self.config.get("seed", 20261026))),
                    physical_scene_mean=sum(physical.values()) / len(physical),
                    scan_mean=sum(row["loss"] for row in rows) / len(rows),
                    physical_scene_count=len(physical), scan_count=len(rows),
                    physical_scenes=physical, scenes=rows)

    def save(self, path, epoch):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        trainable = {name for name, parameter in self.model.named_parameters() if parameter.requires_grad}
        changed = {k: v.detach().cpu() for k, v in self.model.state_dict().items()
                   if not k.startswith("perception.backbone.")
                   or k.startswith("perception.backbone.panoptic_decoder.") or k in trainable}
        temporary = path.with_name(path.name + ".tmp")
        torch.save(dict(model=changed, optimizer=self.optimizer.state_dict(),
                        config=self.config, epoch=epoch, steps=self.steps, classes=self.classes,
                        best_validation=self.best_validation, best_validation_epoch=self.best_validation_epoch,
                        knowledge=None if self.model.conditioner is None else self.model.conditioner.knowledge_metadata(),
                        geometry_directory=None if self.geometry_directory is None else str(self.geometry_directory)), temporary)
        temporary.replace(path)

    def resume(self, path):
        saved = torch.load(path, map_location=self.device, weights_only=False)
        previous = saved["config"]
        for key, default in (("supervision", "auto"), ("geometry_training", False), ("feedback_enabled", False)):
            if previous.get(key, default) != self.config.get(key, default):
                raise ValueError(f"Resume cannot change the training stage: {key}")
        if previous.get("epochs", 200) != self.config.get("epochs", 200):
            raise ValueError("Resume must preserve the total cosine schedule; use --end-epoch for a partial run")
        self.model.load_state_dict(saved["model"], strict=False)
        self.optimizer.load_state_dict(saved["optimizer"])
        self.steps = saved["steps"]
        self.best_validation = saved.get("best_validation")
        self.best_validation_epoch = saved.get("best_validation_epoch")
        if saved.get("geometry_directory"):
            # Prefer the sibling folder so a complete run remains relocatable.
            sibling = Path(path).resolve().parent / "geometry"
            self.geometry_resume_directory = sibling if sibling.is_dir() else Path(saved["geometry_directory"])
        return saved["epoch"] + 1

