"""In-memory observations -> actual pinned GenIA shape/pose/SLAT fitting.

CUDA imports and weight loading happen only when ``fit_objects`` is called.
The CPU frame adapter is independently usable. GenIA's real data class is
``FrameData`` (there is no upstream ``SequenceFrameData`` symbol).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import Tensor
import torch.nn.functional as F

from .shape_bank import (GENIA_REVISION, SAM3D_REVISION, TOKEN_SHAPE,
                         register_genia_source, register_sam3d_source)


def _numpy(value, dtype=None):
    value = value.detach().cpu().numpy() if isinstance(value, Tensor) else np.asarray(value)
    return np.asarray(value, dtype=dtype)


def exclusive_member_probabilities(member_logits: Tensor, unknown_logits: Tensor | None = None) -> Tensor:
    """Foreground probabilities for query logits relative to one unknown slot."""
    if member_logits.ndim != 4 or not len(member_logits):
        raise ValueError("Member logits must be nonempty Q x V x H x W")
    unknown = torch.zeros_like(member_logits[:1]) if unknown_logits is None else unknown_logits.to(member_logits)
    if unknown.shape == member_logits.shape[1:]:
        unknown = unknown.unsqueeze(0)
    if unknown.shape != member_logits[:1].shape:
        raise ValueError("Unknown logits must align with V x H x W")
    return torch.cat((unknown, member_logits), 0).softmax(0)[1:]


def _resize_scalar(value: Tensor, size: tuple[int, int]) -> Tensor:
    """Area averages retain the fraction of known pixels in each output cell."""
    if value.shape[-2:] == size:
        return value
    return F.interpolate(value.reshape(-1, 1, *value.shape[-2:]), size=size,
                         mode="area").reshape(*value.shape[:-2], *size)


def downsample_render(rgb: Tensor, alpha: Tensor, depth: Tensor, size: tuple[int, int]):
    """Reduce immediately after rendering; do not retain full-scene RGB tensors."""
    alpha = alpha.reshape(rgb.shape[:2])
    depth = depth.reshape(rgb.shape[:2])
    reduced_alpha = _resize_scalar(alpha, size)
    reduced_rgb = _resize_scalar(rgb.permute(2, 0, 1), size).permute(1, 2, 0)
    reduced_depth = _resize_scalar(depth * alpha, size) / reduced_alpha.clamp_min(1e-8)
    return reduced_rgb, reduced_alpha, reduced_depth


@dataclass
class SequenceFrameData:
    """Explicit caller-side observation; converted to GenIA's actual FrameData.

    ``observation_weight`` is sensing/visibility confidence, never evaluation GT.
    Depth and pointmaps use camera R3: x right, y down, z forward. ``c2w`` maps
    that camera system into one common world; no inferred identity-camera default.
    """

    image: np.ndarray
    K: np.ndarray
    c2w: np.ndarray
    pointmap: np.ndarray
    depth: np.ndarray
    valid_depth: np.ndarray
    observation_weight: np.ndarray
    view_id: int

    @classmethod
    def from_mapping(cls, view: Mapping[str, Any], view_id: int = 0) -> "SequenceFrameData":
        image = _numpy(view.get("image", view.get("rgb")))
        if image.ndim == 3 and image.shape[0] == 3 and image.shape[-1] != 3:
            image = np.moveaxis(image, 0, -1)
        if image.ndim != 3 or image.shape[-1] != 3:
            raise ValueError("GenIA view image must be H x W x 3 RGB")
        if image.dtype != np.uint8:
            if not np.isfinite(image).all() or image.min() < 0 or image.max() > 1:
                raise ValueError("Float RGB must be in [0,1]; pass unnormalized images")
            image = np.rint(image * 255).astype(np.uint8)
        K = _numpy(view.get("K", view.get("intrinsics")), np.float32)
        c2w = _numpy(view.get("c2w"), np.float32)
        if K.shape != (3, 3) or c2w.shape != (4, 4):
            raise ValueError("Each view requires K[3,3] and c2w[4,4]")
        if not np.isfinite(K).all() or not np.isfinite(c2w).all() or K[0, 0] <= 0 or K[1, 1] <= 0:
            raise ValueError("Camera matrices must be finite with positive focal lengths")
        if view.get("pointmap_convention", "r3_camera") != "r3_camera":
            raise ValueError("Convert pointmap to R3 camera coordinates before GenIA adaptation")
        pointmap = view.get("pointmap")
        depth = view.get("depth", view.get("depthmap", view.get("depth_map_z")))
        if pointmap is None and depth is None:
            raise ValueError("Supply measured or reconstructed depth/pointmap; no synthetic depth fallback")
        if pointmap is not None:
            pointmap = _numpy(pointmap, np.float32)
            if pointmap.shape != image.shape:
                raise ValueError("Pointmap must align with the RGB grid")
            depth = pointmap[..., 2].copy() if depth is None else _numpy(depth, np.float32)
        else:
            depth = _numpy(depth, np.float32)
            yy, xx = np.indices(image.shape[:2], dtype=np.float32)
            pointmap = np.stack(((xx - K[0, 2]) * depth / K[0, 0],
                                 (yy - K[1, 2]) * depth / K[1, 1], depth), -1)
        if depth.shape != image.shape[:2]:
            raise ValueError("Depth must align with the RGB grid")
        valid = np.isfinite(depth) & (depth > 0) & np.isfinite(pointmap).all(-1)
        supplied_valid = view.get("valid_depth", view.get("valid_mask"))
        if supplied_valid is not None:
            supplied_valid = _numpy(supplied_valid, bool)
            if supplied_valid.shape != depth.shape:
                raise ValueError("Depth validity must align with depth")
            valid &= supplied_valid
        confidence = view.get("observation_weight")
        confidence = valid.astype(np.float32) if confidence is None else _numpy(confidence, np.float32)
        if confidence.shape[-2:] != depth.shape or confidence.ndim not in (2, 3):
            raise ValueError("Observation weights must be H x W or Q x H x W")
        if not np.isfinite(confidence).all() or (confidence < 0).any() or (confidence > 1).any():
            raise ValueError("Observation weights must be finite in [0,1]")
        pointmap = pointmap.copy()
        pointmap[~valid] = np.nan
        return cls(image.copy(), K.copy(), c2w.copy(), pointmap, np.where(valid, depth, 0),
                   valid, confidence.copy(), int(view.get("view_id", view_id)))


class GenIASequence:
    """A sequence of real upstream FrameData, with GenIA's two-axis FrameKeys."""

    def __init__(self, frames: Mapping[Any, Any]):
        self._frames = dict(frames)
        self._frame_keys = sorted(frames, key=lambda key: (key.view, key.frame))
        self.frame_indices = list(self._frame_keys)
        self.scene_name = "instance_formation"
        self.fps = 1.

    def __getitem__(self, key):
        from genia.core.utils.frame_key import as_frame_key
        return self._frames[as_frame_key(key)]

    def __contains__(self, key):
        from genia.core.utils.frame_key import as_frame_key
        return as_frame_key(key) in self._frames

    def __iter__(self):
        return iter(self._frame_keys)

    def __len__(self):
        return len(self._frames)

    @property
    def frame_keys(self):
        return list(self._frame_keys)

    @property
    def is_mv(self):
        return len({key.view for key in self._frame_keys}) > 1

    @property
    def is_dynamic(self):
        return len({key.frame for key in self._frame_keys}) > 1


def adapt_sequence(views: Sequence[Mapping[str, Any] | SequenceFrameData], member_probabilities: Tensor,
                   genia_source: str | Path, *, object_ids: Sequence[int] | None = None
                   ) -> tuple[GenIASequence, list[SequenceFrameData]]:
    """Q,V,H,W probabilities -> real FrameData with independent unknown weights."""
    register_genia_source(genia_source)
    from genia.core.utils.sequence import FrameData
    from genia.core.utils.frame_key import FrameKey
    from genia.core.utils.io_utils import MaskDict
    class ResizedMaskDict(MaskDict):
        """Keep Q low-resolution masks; materialize only the requested object."""
        def __getitem__(self, key):
            low = super().__getitem__(key)
            if low.shape == self.shape:
                return low
            return F.interpolate(torch.as_tensor(low)[None, None], size=self.shape,
                                 mode="bilinear", align_corners=False)[0, 0].numpy()

        def get(self, key, default=None):
            return self[key] if key in self or default is None else default

        def items(self):
            return ((key, self[key]) for key in self.keys())

        def values(self):
            return (self[key] for key in self.keys())
    probabilities = _numpy(member_probabilities, np.float32)
    if probabilities.ndim != 4 or probabilities.shape[1] != len(views):
        raise ValueError("Member probabilities must be Q x V x H x W")
    if not np.isfinite(probabilities).all() or (probabilities < 0).any() or (probabilities > 1).any():
        raise ValueError("Member probabilities must be finite in [0,1]")
    object_ids = tuple(range(len(probabilities))) if object_ids is None else tuple(object_ids)
    if len(object_ids) != len(probabilities) or len(set(object_ids)) != len(object_ids):
        raise ValueError("Object/query IDs must be unique and preserve the Q axis")
    observations, frames = [], {}
    for index, raw in enumerate(views):
        observation = raw if isinstance(raw, SequenceFrameData) else SequenceFrameData.from_mapping(raw, index)
        if observation.observation_weight.ndim == 3 and observation.observation_weight.shape[0] != len(object_ids):
            raise ValueError("Per-object observation weights must align with the query order")
        key = FrameKey(0, observation.view_id)
        if key in frames:
            raise ValueError("View IDs must be unique for a static scene")
        masks = {obj: probabilities[qi, index].copy() for qi, obj in enumerate(object_ids)}
        frame = FrameData(image=observation.image, masks=ResizedMaskDict(masks, observation.image.shape[:2]),
                          K_matrix=observation.K, pointmap=observation.pointmap,
                          depth_map_z=observation.depth, valid_mask=observation.valid_depth,
                          c2w=observation.c2w)
        frame.observation_weights = {
            obj: (observation.observation_weight if observation.observation_weight.ndim == 2 else
                  observation.observation_weight[qi]) for qi, obj in enumerate(object_ids)
        }
        frames[key] = frame
        observations.append(observation)
    sequence = GenIASequence(frames)
    # Preserve the caller's V axis independently of upstream sorted iteration.
    sequence.input_frame_keys = [FrameKey(0, observation.view_id) for observation in observations]
    return sequence, observations


@dataclass
class GenIAFitConfig:
    source_root: str
    sam3d_source: str
    checkpoint_dir: str
    output_dir: str
    device: str = "cuda"
    stage1_steps: int = 25
    stage2_steps: int = 25
    fit_steps: int = 100
    num_candidates: int = 4
    seed: int = 0
    mask_support_threshold: float = .5
    minimum_observed_pixels: int = 8
    depth_margin: float = .02
    candidate_temperature: float = 1.
    visibility_aware: bool = True
    visibility_attention_alpha: float = 0.
    token_lr: float = 1e-4
    pose_rotation_lr: float = 1e-2
    pose_translation_lr: float = 1e-3
    pose_scale_lr: float = 1e-3
    rgb_weight: float = 1.
    silhouette_weight: float = 1.
    depth_weight: float = 1.
    lora_decoder: bool = False
    lora_rank: int = 2
    microbatch_size: int = 1
    stage2_frame_chunk: int = 4
    exclusive_memberships: bool = True


@dataclass
class RenderEvidence:
    object_ids: tuple[int, ...]
    rgb: Tensor                      # Q,V,H,W,3
    alpha: Tensor                    # Q,V,H,W
    depth: Tensor                    # Q,V,H,W
    observation_weight: Tensor       # Q,V,H,W, already depth-occlusion filtered
    photometric_error: Tensor        # Q,V,H,W
    depth_error: Tensor              # Q,V,H,W (zero at unknown depth)
    candidate_weights: Tensor        # Q,K after observation likelihood
    candidate_losses: Tensor         # Q,K, inf for absent observations
    selected_candidates: Tensor      # Q, -1 when no object could be fit
    fitted_objects: list[Any] = field(default_factory=list)
    provenance: dict[str, Any] = field(default_factory=dict)


class GenIABackend:
    """Real SAM3D Stage 1, GenIA multi-view Stage 2 and joint SLAT/pose fitting."""

    def __init__(self, config: GenIAFitConfig | Mapping[str, Any]):
        self.config = config if isinstance(config, GenIAFitConfig) else GenIAFitConfig(**config)
        if min(self.config.stage1_steps, self.config.stage2_steps, self.config.fit_steps,
               self.config.num_candidates, self.config.minimum_observed_pixels, self.config.stage2_frame_chunk) < 1:
            raise ValueError("Generation/fitting steps and candidate counts must be positive")
        if self.config.candidate_temperature <= 0:
            raise ValueError("Candidate temperature must be positive")
        self.device = torch.device(self.config.device)
        self.inference = None

    def _load(self):
        if self.inference is not None:
            return
        if self.device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("GenIA generation/fitting needs its CUDA environment and actual weights; no CPU surrogate is used")
        if self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        root = register_genia_source(self.config.source_root)
        sam_root = register_sam3d_source(self.config.sam3d_source)
        if not (root / "core/observation_loss.py").is_file():
            raise RuntimeError("Apply instance_formation/patches/genia.patch before fitting soft observations")
        flow_source = (sam_root / "sam3d_objects/model/backbone/generator/flow_matching/model.py").read_text(encoding="utf-8")
        if "noise_init_override" not in flow_source:
            raise RuntimeError("Apply the combined sam3d.patch, which includes GenIA's upstream SAM3D patch")
        checkpoint_dir = Path(self.config.checkpoint_dir).resolve()
        required = ("pipeline.yaml", "ss_generator.ckpt", "slat_generator.ckpt", "ss_decoder.ckpt",
                    "slat_decoder_gs.ckpt", "slat_decoder_gs_4.ckpt", "slat_decoder_mesh.ckpt")
        missing = [name for name in required if not (checkpoint_dir / name).is_file() or
                   (checkpoint_dir / name).stat().st_size == 0]
        if missing:
            raise FileNotFoundError(f"Real SAM3D checkpoints are missing: {missing}")
        torch.cuda.set_device(self.device)
        from genia.core.inference import Inference
        self.inference = Inference(str(checkpoint_dir / "pipeline.yaml"), compile=False,
                                   external_pointmaps=True)
        for collection in (self.inference._pipeline.models, self.inference._pipeline.condition_embedders):
            for model in collection.values():
                if model is not None:
                    model.eval().requires_grad_(False)

    def _shared_poses(self, reference_pose, sequence, reference_key):
        from genia.core.utils.pose_params import (precompute_c2w_rebases,
                                                  derive_perframe_pose_from_shared_decoded)
        from genia.core.utils.quaternion_ops import quaternion_to_matrix, matrix_to_quaternion
        q = reference_pose["rotation"].float().reshape(4)
        q = q / q.norm().clamp_min(1e-8)
        R = quaternion_to_matrix(q[None])[0]
        translation = reference_pose["translation"].float().reshape(3)
        scale = reference_pose["scale"].float().reshape(-1)
        if len(scale) == 1:
            scale = scale.expand(3)
        elif len(scale) != 3:
            raise ValueError("GenIA pose scale must have one or three components")
        rebases = precompute_c2w_rebases(sequence, sequence.input_frame_keys, reference_key, self.device)
        result = {}
        for key in sequence.input_frame_keys:
            rotation, position, sizes = derive_perframe_pose_from_shared_decoded(R, translation, scale, rebases[key])
            result[key] = {"rotation": matrix_to_quaternion(rotation[None]),
                           "translation": position[None], "scale": sizes[None]}
        return result

    def _visibility(self, obj, coords, keys, poses, sequence):
        from genia.core.visibility import compute_visibility_multi_object
        from genia.core.utils.quaternion_ops import quaternion_to_matrix
        arrays = {"voxel_coords": coords[:, 1:].detach().cpu().numpy(),
                  "rotations": [_numpy(poses[key]["rotation"]) for key in keys],
                  "translations": [_numpy(poses[key]["translation"]) for key in keys],
                  "scales": [_numpy(poses[key]["scale"]) for key in keys]}
        weights, pixel_maps = [], []
        for vi, key in enumerate(keys):
            H, W = sequence[key].image.shape[:2]
            per_view = {name: value if name == "voxel_coords" else [value[vi]]
                        for name, value in arrays.items()}
            visibility, pixels = compute_visibility_multi_object(
                {obj: per_view}, [sequence[key].K_matrix], H, W)
            weights.append(visibility[obj][0]); pixel_maps.append(pixels[obj][0])
        weights = np.stack(weights)
        for vi, key in enumerate(keys):
            frame = sequence[key]
            R = _numpy(quaternion_to_matrix(poses[key]["rotation"].reshape(1, 4))[0])
            scale = arrays["scales"][vi].reshape(-1)
            translation = arrays["translations"][vi].reshape(3)
            cam = ((arrays["voxel_coords"] + .5) / 64 - .5) * scale @ R + translation
            for voxel, locations in pixel_maps[vi].items():
                rows, cols = locations[:, 0], locations[:, 1]
                observed_z = frame.depth_map_z[rows, cols]
                known = frame.valid_mask[rows, cols]
                unoccluded = ~known | (cam[voxel, 2] <= observed_z + self.config.depth_margin)
                confidence = frame.observation_weights[obj][rows, cols] * unoccluded
                weights[vi, voxel] *= float(confidence.max(initial=0))
                pixel_maps[vi][voxel] = locations[confidence > 0]
        return torch.as_tensor(weights, device=self.device), pixel_maps

    def _fit_candidate(self, sequence, obj, keys, shape_tokens, seed, output_dir, evidence_size):
        from genia.core.utils.quaternion_ops import r3_to_p3d_positions
        from genia.core.utils.slat_decode import decode_shape_to_coords
        from genia.core.finetuning import finetune_canonical_tokens
        from genia.core.config import FinetuningConfig
        from genia.core.utils.config import LossConfig, PipelineConfig
        from genia.core.utils.refinement import _render_frame_with_pose
        from genia.core.observation_loss import soft_observation_loss
        cfg = self.config
        pipeline = self.inference._pipeline
        frames = []
        for key in keys:
            frame = sequence[key]
            mask = np.where(frame.observation_weights[obj] > 0, frame.masks[obj], 0)
            pm = torch.as_tensor(frame.pointmap, dtype=torch.float32)
            frames.append({"image": frame.image, "mask": mask,
                           "pointmap": r3_to_p3d_positions(pm)})
        ref_index = max(range(len(keys)), key=lambda i: float(
            (sequence[keys[i]].masks[obj] * sequence[keys[i]].observation_weights[obj]).sum()))
        ref_key = keys[ref_index]
        if shape_tokens is None:
            # This is a real pretrained SAM3D generation, not random substitute tokens.
            generated = self.inference(frames[ref_index]["image"], frames[ref_index]["mask"],
                                       seed=seed, pointmap=frames[ref_index]["pointmap"], stage1_only=True,
                                       stage1_inference_steps=cfg.stage1_steps)
            shape_tokens = generated["shape"]
        shape_tokens = shape_tokens.detach().to(self.device, dtype=torch.float32).reshape(1, *TOKEN_SHAPE)
        poses, _, _, _, _ = self.inference.stage1_batched(
            [frames[ref_index]], canonical_shape=shape_tokens, seed=seed,
            stage1_inference_steps=cfg.stage1_steps, frame_indices=[ref_key],
            gt_shape_trajectory=True, shape_velocity_averaging="none")
        # One static object has one world pose; use GenIA's own camera rebasing.
        shared_poses = self._shared_poses(poses[0], sequence, ref_key)
        coords = decode_shape_to_coords(pipeline, shape_tokens)
        if not len(coords):
            raise RuntimeError("SAM3D decoded an empty candidate occupancy")
        stage2_kwargs = {}
        if cfg.visibility_aware:
            visibility, pixels = self._visibility(obj, coords, keys, shared_poses, sequence)
            stage2_kwargs = {"visibility_weights": visibility, "visibility_pixel_coords": pixels,
                             "visibility_attn_bias_alpha": cfg.visibility_attention_alpha}
        slat, _, _ = self.inference.stage2_mv(
            frames, canonical_coords=coords, inference_steps=cfg.stage2_steps, seed=seed,
            frame_chunk=cfg.stage2_frame_chunk,
            **stage2_kwargs)
        losses = LossConfig(num_iterations=cfg.fit_steps, rgb_weight=cfg.rgb_weight,
                            rgb_multiscale=False, rgb_ssim_weight=0., perceptual_weight=0.,
                            silhouette_weight=cfg.silhouette_weight, silhouette_com_weight=0.,
                            silhouette_sdt_weight=0., silhouette_iou_weight=1.,
                            depth_weight=cfg.depth_weight, lr_rotation=cfg.pose_rotation_lr,
                            lr_translation=cfg.pose_translation_lr, lr_scale=cfg.pose_scale_lr)
        ft = FinetuningConfig(enabled=True, num_iterations=cfg.fit_steps, token_lr=cfg.token_lr,
                              optimize_tokens=True, refine_poses=True,
                              lora_decoder=cfg.lora_decoder, optimize_decoder=cfg.lora_decoder,
                              lora_rank=cfg.lora_rank, sh_degree=None, random_background=False,
                              microbatch_size=cfg.microbatch_size, losses=losses)
        pipeline_config = PipelineConfig(mv_shared_world_pose=True, verbose=False, optimize_pose_tokens=False)
        tokens_by_object = {obj: [(key, dict(shared_poses[key])) for key in keys]}
        with torch.enable_grad():
            slats, fitted, gaussians, lora = finetune_canonical_tokens(
                canonical_slats={obj: slat}, tokens_by_object=tokens_by_object,
                decoder=pipeline.models["slat_decoder_gs"], sequence=sequence,
                losses=losses, pipeline=pipeline_config, ft_config=ft, device=self.device,
                output_dir=str(output_dir), scene_name="instance_formation",
                save_renders=False, save_metrics=False, canon_frame_per_object={obj: ref_key})
        ref_pose = dict(fitted[obj])[ref_key]
        final_poses = self._shared_poses(ref_pose, sequence, ref_key)
        rgbs, alphas, depths, scores = [], [], [], []
        with torch.no_grad():
            for key in sequence.input_frame_keys:
                frame, pose = sequence[key], final_poses[key]
                H, W = frame.image.shape[:2]
                rgb, alpha, depth = _render_frame_with_pose(
                    gaussians[obj], pose["rotation"], pose["translation"], pose["scale"],
                    frame.K_matrix, W, H, self.device)
                reduced_rgb, reduced_alpha, reduced_depth = downsample_render(rgb, alpha, depth, evidence_size)
                rgbs.append(reduced_rgb.detach()); alphas.append(reduced_alpha.detach())
                depths.append(reduced_depth.detach())
                if key in keys:
                    terms = soft_observation_loss(
                        rgb, alpha, torch.as_tensor(frame.image, device=self.device).float() / 255,
                        torch.as_tensor(frame.masks[obj], device=self.device),
                        torch.as_tensor(frame.observation_weights[obj], device=self.device),
                        rendered_depth=depth, depth=torch.as_tensor(frame.depth_map_z, device=self.device),
                        depth_valid=torch.as_tensor(frame.valid_mask, device=self.device),
                        depth_margin=cfg.depth_margin)
                    scores.append(cfg.rgb_weight * terms["rgb_loss"] +
                                  cfg.silhouette_weight * terms["silhouette_iou"] +
                                  cfg.depth_weight * terms["depth_loss"])
        # Persist each real fitted hypothesis immediately, retaining small paths
        # instead of K*Q complete Gaussian objects on either GPU or host RAM.
        output_dir.mkdir(parents=True, exist_ok=True)
        gaussian_path = output_dir / "canonical_gaussians.ply"
        gaussians[obj].save_ply(str(gaussian_path))
        def cpu_tree(value):
            if isinstance(value, Tensor):
                return value.detach().cpu()
            if isinstance(value, Mapping):
                return {key: cpu_tree(item) for key, item in value.items()}
            return value
        artifact = {"shape_tokens": shape_tokens.detach().cpu(),
                    "slat_features": slats[obj].feats.detach().cpu(), "slat_coords": slats[obj].coords.detach().cpu(),
                    "poses": cpu_tree(final_poses), "lora": cpu_tree(lora.get(obj))}
        state_path = output_dir / "fitted_state.pt"
        torch.save(artifact, state_path)
        state = {"object_id": obj, "state_path": str(state_path), "gaussian_path": str(gaussian_path),
                 "reference_view": ref_key.view, "seed": seed}
        return torch.stack(rgbs), torch.stack(alphas), torch.stack(depths), torch.stack(scores).mean(), state

    def fit_objects(self, views, member_logits: Tensor, candidates: Mapping[str, Any] | None = None,
                    *, object_ids: Sequence[int] | None = None, iteration: int = 0) -> RenderEvidence:
        """Fit K actual CAD/generated hypotheses per object; preserve the Q order.

        candidates is the unbatched result of ShapePriorConditioner.retrieve_candidates:
        shape_tokens[Q,K,4096,8] (or None), shape_weights[Q,K], candidate_valid[Q,K].
        Invalid/missing bank entries are filled by real SAM3D image-conditioned generation.
        GenIA optimization is intentionally a fitted evidence step, not a claimed
        differentiable unroll through its internal Adam solver. Candidate mixing weights
        retain gradients for the trainable prior and member update.
        """
        if member_logits.ndim != 4:
            raise ValueError("member_logits must be Q x V x H x W")
        object_ids = tuple(range(len(member_logits))) if object_ids is None else tuple(object_ids)
        with torch.inference_mode(False):
            self._load()
            probabilities = (exclusive_member_probabilities(member_logits.detach()) if self.config.exclusive_memberships
                             else member_logits.detach().sigmoid())
            sequence, observations = adapt_sequence(views, probabilities,
                                                     self.config.source_root, object_ids=object_ids)
            Q, V, H, W = member_logits.shape
            candidates = {} if candidates is None else dict(candidates)
            candidate_tokens = candidates.get("shape_tokens")
            prior = candidates.get("shape_weights")
            if prior is None:
                prior = torch.full((Q, self.config.num_candidates), 1 / self.config.num_candidates,
                                   device=self.device)
            if prior.ndim != 2 or prior.shape[0] != Q:
                raise ValueError("Candidate weights must be Q x K")
            K = prior.shape[1]
            if candidate_tokens is not None and candidate_tokens.shape != (Q, K, *TOKEN_SHAPE):
                raise ValueError("Candidate shape tokens must be Q x K x 4096 x 8")
            valid = candidates.get("candidate_valid")
            valid = np.full((Q, K), candidate_tokens is not None) if valid is None else _numpy(valid, bool)
            if valid.shape != (Q, K):
                raise ValueError("Candidate validity must be Q x K")
            prior = prior.to(self.device)
            prior = prior / prior.sum(-1, keepdim=True).clamp_min(1e-8)
            all_rgb, all_alpha, all_depth, posteriors, all_losses, selected, states = [], [], [], [], [], [], []
            for qi, obj in enumerate(object_ids):
                keys = [key for key in sequence.input_frame_keys if np.count_nonzero(
                    (sequence[key].masks[obj] >= self.config.mask_support_threshold) &
                    (sequence[key].observation_weights[obj] > 0) & sequence[key].valid_mask
                ) >= self.config.minimum_observed_pixels]
                if not keys:
                    all_rgb.append(torch.zeros(V, H, W, 3, device=self.device))
                    all_alpha.append(torch.zeros(V, H, W, device=self.device))
                    all_depth.append(torch.zeros(V, H, W, device=self.device))
                    posteriors.append(prior[qi]); all_losses.append(torch.full((K,), float("inf"), device=self.device))
                    selected.append(-1); states.append(None)
                    continue
                fitted = []
                for ki in range(K):
                    shape = candidate_tokens[qi, ki] if valid[qi, ki] and candidate_tokens is not None else None
                    output = Path(self.config.output_dir) / f"round-{iteration:02d}" / f"object-{obj}" / f"candidate-{ki}"
                    fitted.append(self._fit_candidate(sequence, obj, keys, shape,
                                  self.config.seed + qi * K + ki, output, (H, W)))
                losses = torch.stack([item[3] for item in fitted])
                posterior = (prior[qi].clamp_min(1e-8).log() -
                             losses / self.config.candidate_temperature).softmax(0)
                alpha_stack = torch.stack([item[1] for item in fitted])
                alpha = (posterior[:, None, None, None] * alpha_stack).sum(0)
                rgb = (posterior[:, None, None, None, None] * torch.stack([item[0] for item in fitted])).sum(0)
                depth = (posterior[:, None, None, None] * alpha_stack *
                         torch.stack([item[2] for item in fitted])).sum(0) / alpha.clamp_min(1e-8)
                best = int(posterior.detach().argmax())
                all_rgb.append(rgb); all_alpha.append(alpha); all_depth.append(depth)
                posteriors.append(posterior); all_losses.append(losses); selected.append(best)
                states.append(fitted[best][4])
            rgb, alpha, depth = torch.stack(all_rgb), torch.stack(all_alpha), torch.stack(all_depth)
            observation_weights, photo_errors, depth_errors = [], [], []
            images, observed_depth, depth_valid = [], [], []
            for item in observations:
                image = torch.as_tensor(item.image, device=self.device).float() / 255
                images.append(_resize_scalar(image.permute(2, 0, 1), (H, W)).permute(1, 2, 0))
                validity = torch.as_tensor(item.valid_depth, device=self.device).float()
                valid_fraction = _resize_scalar(validity, (H, W))
                observed = torch.as_tensor(item.depth, device=self.device)
                observed_depth.append(_resize_scalar(observed * validity, (H, W)) / valid_fraction.clamp_min(1e-8))
                depth_valid.append(valid_fraction > 0)
            images, observed_depth, depth_valid = torch.stack(images), torch.stack(observed_depth), torch.stack(depth_valid)
            for qi, obj in enumerate(object_ids):
                weight = torch.stack([_resize_scalar(torch.as_tensor(sequence[key].observation_weights[obj],
                                       device=self.device), (H, W)) for key in sequence.input_frame_keys])
                occluded = depth_valid & (depth[qi].detach() > observed_depth + self.config.depth_margin)
                weight = weight * (~occluded)
                if states[qi] is None:
                    weight = weight * 0
                observation_weights.append(weight)
                # Unpremultiply for a color comparison independent of alpha coverage.
                color = rgb[qi] / alpha[qi].clamp_min(.05).unsqueeze(-1)
                photo_errors.append((color.clamp(0, 1) - images).abs().mean(-1))
                depth_errors.append((depth[qi] - observed_depth).abs() * depth_valid)
            return RenderEvidence(object_ids=object_ids, rgb=rgb, alpha=alpha, depth=depth,
                                  observation_weight=torch.stack(observation_weights),
                                  photometric_error=torch.stack(photo_errors), depth_error=torch.stack(depth_errors),
                                  candidate_weights=torch.stack(posteriors), candidate_losses=torch.stack(all_losses),
                                  selected_candidates=torch.tensor(selected, device=self.device), fitted_objects=states,
                                  provenance={"backend": "real_genia", "genia_revision": GENIA_REVISION,
                                              "sam3d_revision": SAM3D_REVISION, "iteration": iteration,
                                              "fit_steps": self.config.fit_steps, "candidate_count": K,
                                              "evidence_resolution": [H, W], "stage2_frame_chunk": self.config.stage2_frame_chunk,
                                              "exclusive_memberships": self.config.exclusive_memberships,
                                              "base_weights_frozen": True, "lora_decoder": self.config.lora_decoder})
