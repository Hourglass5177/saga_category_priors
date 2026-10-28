"""Full-scene streamed perception and alternating generated-shape feedback."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

from .data import camera_from_view, resize_affine
from .streaming import StreamingMembershipAccumulator
from .rendering import pixel_grid
from ..joint_instance.rendering import PinholeCamera


def feedback_camera(view, size):
    camera = camera_from_view(view)
    transform = torch.as_tensor(resize_affine(camera.width, camera.height, size, size),
                                device=camera.intrinsics.device, dtype=camera.intrinsics.dtype)
    K = transform @ camera.intrinsics
    return PinholeCamera(camera.world_to_camera, K, size, size, camera.view_index)


def average_evidence(accumulator, ids, device):
    local = ids.to(accumulator.support.device)
    return (accumulator.feature_sum[local] /
            accumulator.support[local, None].clamp_min(1e-8)).to(device)


class SceneInference:
    """Keep visual features on CPU; all queries compete in each decoded block.

    The cached feature field precedes the instance query head. Updating query
    embeddings therefore reuses the exact frozen visual evidence. Shape feedback
    is lifted with complete visibility weights and accumulates across rounds.
    """
    def __init__(self, model, state, *, pixel_stride=1, pixel_chunk_size=16384,
                 gaussian_chunk_size=16384, storage_device="cpu"):
        self.model, self.state = model, state
        self.pixel_stride, self.pixel_chunk_size = pixel_stride, pixel_chunk_size
        self.gaussian_chunk_size, self.storage_device = gaussian_chunk_size, storage_device
        self.visual = None
        self.shape = None
        self.perception = None
        center = state.means.detach().mean(0)
        extent = (state.means.detach() - center).square().sum(-1).mean().sqrt().clamp_min(1e-4)
        self.scene_statistics = (center, extent)

    @torch.no_grad()
    def perceive(self, views, classes):
        def consume(index, feature, mask, info):
            if self.visual is None:
                self.visual = StreamingMembershipAccumulator(
                    len(self.state.means), feature.shape[0], storage_device=self.storage_device)
            self.visual.add_view(self.state, camera_from_view(views[index]), feature,
                                 renderer=self.model.renderer, pixel_stride=self.pixel_stride,
                                 pixel_chunk_size=self.pixel_chunk_size)
        self.perception = self.model.perception.stream_scene(
            views, classes, query_conditioner=self.model.query_conditioner,
            view_callback=consume)
        self.model.conditioned_mask_embeddings(self.perception)
        return self.perception

    def shape_evidence(self, ids):
        if self.shape is None:
            return None
        return average_evidence(self.shape, ids, self.state.means.device)

    @torch.no_grad()
    def _decode(self, ids):
        features = average_evidence(self.visual, ids, self.state.means.device)
        support = self.visual.support[ids.to(self.visual.support.device)].to(features)
        return self.model.membership(
            self.state, ids, features, support, self.perception["mask_embeddings"],
            shape_evidence=self.shape_evidence(ids), scene_statistics=self.scene_statistics)

    @torch.no_grad()
    def pixel_memberships(self, camera):
        """Render current full competition without allocating N by Q on GPU."""
        pixels = pixel_grid(camera, device=self.state.means.device)
        rays = self.model.renderer.contributions(self.state, camera, pixels)
        ids = torch.unique(rays.gaussian_index, sorted=True)
        channels = self.perception["mask_embeddings"].shape[0] + 1
        output = self.state.means.new_zeros((len(pixels), channels))
        output[:, 0] = rays.residual
        # Sort the sparse edge table once, then each Gaussian block touches only
        # its own edges, rather than scanning every edge for every block.
        order = rays.gaussian_index.argsort()
        edge_ids = rays.gaussian_index[order]
        for begin in range(0, len(ids), self.gaussian_chunk_size):
            block = ids[begin:begin + self.gaussian_chunk_size]
            bounds = torch.searchsorted(edge_ids, torch.stack((block[0], block[-1] + 1)))
            selected = order[int(bounds[0]):int(bounds[1])]
            local = torch.searchsorted(block, rays.gaussian_index[selected])
            probabilities = self._decode(block).softmax(-1)
            output.index_add_(0, rays.ray_index[selected],
                              probabilities[local] * rays.weight[selected, None])
        output = output / output.sum(-1, keepdim=True).clamp_min(1e-8)
        return output.reshape(camera.height, camera.width, channels)

    @torch.no_grad()
    def candidates(self):
        if self.model.conditioner is None:
            return None
        prior = self.perception["prior_evidence"]
        candidates = self.model.conditioner.retrieve_candidates(prior, device="cpu")
        return {key: value[0] if isinstance(value, torch.Tensor) else value
                for key, value in candidates.items()}

    def alternate(self, views, backend, feedback, *, rounds=3, size=64, progress=None):
        if self.perception is None:
            raise RuntimeError("Perceive the scene before fitting generated hypotheses")
        device = self.state.means.device
        # Only the pretrained backbone is offloaded. The original query heads
        # are returned to CUDA for each inexpensive refresh below.
        backbone = self.model.perception.backbone
        backbone.to("cpu")
        if device.type == "cuda":
            torch.cuda.empty_cache()
        cameras = [feedback_camera(view, size) for view in views]
        summaries = []
        for iteration in range(rounds):
            if progress:
                progress(iteration, "render_members")
            with torch.no_grad():
                pixels = torch.stack([self.pixel_memberships(c) for c in cameras], 0)
                logits = (pixels[..., 1:].clamp_min(1e-8).log() -
                          pixels[..., :1].clamp_min(1e-8).log()).permute(3, 0, 1, 2)
                candidates = self.candidates()
            if progress:
                progress(iteration, "fit_shapes")
            # Inner GenIA optimizes actual SLAT and pose parameters; it must not
            # be wrapped in inference_mode or an outer no_grad context.
            evidence = backend.fit_objects(views, logits, candidates, iteration=iteration)
            with torch.no_grad():
                update = feedback(logits, evidence)
                delta = update.member_logits - logits
                increment = StreamingMembershipAccumulator(
                    len(self.state.means), len(logits), storage_device=self.storage_device)
                for index, camera in enumerate(cameras):
                    increment.add_view(self.state, camera, delta[:, index], renderer=self.model.renderer,
                                       pixel_chunk_size=self.pixel_chunk_size)
                if self.shape is None:
                    self.shape = increment
                else:
                    # Both fields have the same visibility support. Add their
                    # mean residuals; do not dilute previous rounds by averaging.
                    self.shape.feature_sum.add_(increment.feature_sum)
                head = backbone.panoptic_decoder.mask_transformer
                head.to(device)
                self.perception = self.model.refresh_queries(
                    self.perception, update.query_feedback.unsqueeze(0))
                head.to("cpu")
                summary = dict(iteration=iteration,
                               fitted_queries=int((evidence.selected_candidates >= 0).sum()),
                               mean_absolute_update=float(delta.abs().mean()),
                               fitted_objects=evidence.fitted_objects)
                summaries.append(summary)
            del evidence, update, pixels, logits, candidates, increment, delta
        return summaries

    @torch.no_grad()
    def decode(self, *, topk=4, unobserved="decode"):
        return self.visual.decode(
            self.state, self.model.membership, self.perception["mask_embeddings"],
            self.perception["pred_logits"], gaussian_chunk_size=self.gaussian_chunk_size,
            topk=topk, shape_evidence=self.shape_evidence if self.shape is not None else None,
            unobserved=unobserved, label_mode=self.perception["label_mode"])

    @torch.no_grad()
    def export_objectgs_teacher(self, views, directory, *, size=128):
        """Export current soft members and RGB-D observations for refitting.

        These are prediction teachers, never labeled as ground truth. The native
        Gaussian PLY supplies geometry seeds; ObjectGS learns its own appearance.
        """
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.state.save_ply(directory / "seed.ply")
        torch.save(self.perception["queries"][0].detach().cpu(), directory / "queries.pt")
        rows = []
        for index, view in enumerate(views):
            camera = feedback_camera(view, size)
            probabilities = self.pixel_memberships(camera).cpu().numpy()
            rgb = F.interpolate(view["img"][None], size=(size, size), mode="bilinear",
                                align_corners=False)[0].permute(1, 2, 0).add(1).mul(.5)
            valid = F.interpolate(view["valid_depth"][None, None].float(), size=(size, size),
                                  mode="area")[0, 0] > 0
            name = f"view-{index:05d}.npz"
            np.savez_compressed(directory / name, rgb=rgb.cpu().numpy(),
                                intrinsics=camera.intrinsics.cpu().numpy(),
                                world_to_camera=camera.world_to_camera.cpu().numpy(),
                                target_probabilities=probabilities, valid_mask=valid.cpu().numpy())
            rows.append(dict(arrays=name, frame_index=int(view["frame_index"])))
        manifest = dict(seed_ply="seed.ply", queries="queries.pt", views=rows,
                        supervision="current_soft_prediction_teacher_with_measured_visibility",
                        query_count=int(self.perception["queries"].shape[1]))
        path = directory / "scene.json"
        path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return path
