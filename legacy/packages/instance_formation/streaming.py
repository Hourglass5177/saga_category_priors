"""Scene-wide inference without retaining all views' rays or dense memberships.

Feature sums and physical T-alpha support have one row per original Gaussian.
Views and pixel blocks are consumed once; decoding materializes only one
Gaussian block by Q+1 channels and retains top-k plus exact argmax statistics.
"""
from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Callable

import torch
from torch import Tensor

from ..joint_instance.types import RayBundle
from .rendering import GaussianRenderer, sample_image_features


@dataclass
class StreamingMembershipResult:
    gaussian_ids: Tensor
    owners: Tensor
    confidence: Tensor
    topk_owners: Tensor
    topk_probabilities: Tensor
    support: Tensor
    class_ids: Tensor
    class_scores: Tensor
    instance_scores: Tensor
    owner_counts: Tensor
    confidence_sums: Tensor
    probability_sums: Tensor

    @property
    def observed_gaussians(self) -> int:
        return int((self.support > 0).sum())

    def sparse_topk(self) -> dict[str, Tensor]:
        """The stored probabilities retain their original Q+1 normalization."""
        return {"gaussian_ids": self.gaussian_ids, "owners": self.topk_owners,
                "probabilities": self.topk_probabilities}


class StreamingMembershipAccumulator:
    """Accumulate every accepted contributor, retaining the complete scene domain.

    ``storage_device='cuda'`` keeps the N-by-D sums on the inference GPU;
    ``'cpu'`` moves only reduced blocks to host memory. Neither mode retains
    cross-view rays, high-resolution feature maps or an N-by-(Q+1) prediction.
    This is an inference accumulator; training uses the differentiable lifting
    path in rendering.py.
    """

    def __init__(self, num_gaussians: int, feature_dim: int = 384, *,
                 storage_device: torch.device | str = "cpu",
                 dtype: torch.dtype = torch.float32, edge_chunk_size: int = 65536):
        self.feature_sum = torch.zeros((num_gaussians, feature_dim), device=storage_device, dtype=dtype)
        self.support = torch.zeros(num_gaussians, device=storage_device, dtype=dtype)
        self.edge_chunk_size = edge_chunk_size
        self.num_views = 0
        self.num_pixels = 0

    @property
    def coverage(self) -> Tensor:
        """Raw accumulated visibility mass, not a thresholded candidate mask."""
        return self.support

    @torch.no_grad()
    def add(self, rays: RayBundle, pixel_features: Tensor) -> None:
        """Add a pixel block using its complete physical contributor edge table."""
        self.num_pixels += rays.num_rays
        work_device = pixel_features.device
        for start in range(0, len(rays.weight), self.edge_chunk_size):
            sl = slice(start, start + self.edge_chunk_size)
            ids = rays.gaussian_index[sl].to(device=work_device, dtype=torch.long)
            ray_ids = rays.ray_index[sl].to(device=work_device, dtype=torch.long)
            weights = rays.weight[sl].to(device=work_device, dtype=self.feature_sum.dtype)
            values = pixel_features[ray_ids].to(dtype=self.feature_sum.dtype) * weights[:, None]
            if work_device == self.feature_sum.device:
                self.feature_sum.index_add_(0, ids, values)
                self.support.index_add_(0, ids, weights)
            else:
                # Reduce duplicated Gaussian rows before crossing the device boundary.
                ids, inverse = torch.unique(ids, sorted=True, return_inverse=True)
                sums = values.new_zeros((len(ids), values.shape[-1])).index_add_(0, inverse, values)
                mass = weights.new_zeros(len(ids)).index_add_(0, inverse, weights)
                destination_ids = ids.to(self.feature_sum.device)
                self.feature_sum.index_add_(0, destination_ids, sums.to(self.feature_sum.device))
                self.support.index_add_(0, destination_ids, mass.to(self.support.device))

    @torch.no_grad()
    def add_view(self, state, camera, feature_map: Tensor | Callable[[], Tensor], *,
                 renderer: GaussianRenderer | None = None, pixel_chunk_size: int = 16384,
                 pixel_stride: int = 1,
                 contribution_fn: Callable[[Tensor], RayBundle] | None = None) -> None:
        """Consume one CHW map (or lazy provider) with one projection per view.

        ``contribution_fn`` can supply an already prepared renderer call. The
        default path uses GaussianRenderer.prepare_contributions and its real
        gsplat all-contributor API, with unique integer (x,y) pixel blocks.
        """
        features = feature_map() if callable(feature_map) else feature_map
        projection = None
        if contribution_fn is None:
            renderer = GaussianRenderer() if renderer is None else renderer
            projection = renderer.prepare_contributions(state, camera)
        columns = (camera.width + pixel_stride - 1) // pixel_stride
        rows = (camera.height + pixel_stride - 1) // pixel_stride
        for first in range(0, rows * columns, pixel_chunk_size):
            flat = torch.arange(first, min(first + pixel_chunk_size, rows * columns),
                                device=state.means.device, dtype=torch.long)
            pixels = torch.stack(((flat % columns) * pixel_stride,
                                  (flat // columns) * pixel_stride), dim=-1)
            rays = (contribution_fn(pixels) if contribution_fn is not None else
                    renderer.contributions(state, camera, pixels, projection=projection))
            sampled = sample_image_features(features, pixels, camera.width, camera.height)
            self.add(rays, sampled)
            del rays, sampled
        self.num_views += 1

    @torch.no_grad()
    def decode(self, state, decoder, mask_embeddings: Tensor, class_logits: Tensor, *,
               gaussian_chunk_size: int = 16384, topk: int = 4,
               shape_evidence: Tensor | Callable[[Tensor], Tensor] | None = None,
               unobserved: str = "decode", label_mode: str = "sigmoid",
               output_device: torch.device | str = "cpu") -> StreamingMembershipResult:
        """Decode all Gaussian IDs, including rows without visual observation.

        ``unobserved='decode'`` permits geometry residuals and optional shape
        evidence to explain those rows. ``'unknown'`` explicitly assigns them
        channel zero for this output, without deleting them from the scene.
        Class scores match the existing export: best class probability times
        the mean winning member probability of Gaussians assigned to that query.
        V1 softmax classification has its final no-object class removed.
        """
        if unobserved not in ("decode", "unknown"):
            raise ValueError("unobserved must be 'decode' or 'unknown'")
        if label_mode not in ("sigmoid", "softmax"):
            raise ValueError("label_mode must be 'sigmoid' or 'softmax'")
        if mask_embeddings.ndim == 3:
            mask_embeddings = mask_embeddings[0]
        if class_logits.ndim == 3:
            class_logits = class_logits[0]
        output_device = torch.device(output_device)
        device = state.means.device
        count, queries = len(self.support), len(mask_embeddings)
        retained = min(topk, queries + 1)
        gaussian_ids = torch.arange(count, dtype=torch.long, device=output_device)
        owners = torch.empty(count, dtype=torch.long, device=output_device)
        confidence = torch.empty(count, dtype=self.feature_sum.dtype, device=output_device)
        topk_owners = torch.empty((count, retained), dtype=torch.long, device=output_device)
        topk_probabilities = torch.empty((count, retained), dtype=self.feature_sum.dtype, device=output_device)
        owner_counts = torch.zeros(queries + 1, dtype=torch.long, device=device)
        confidence_sums = torch.zeros(queries + 1, dtype=self.feature_sum.dtype, device=device)
        probability_sums = torch.zeros_like(confidence_sums)
        center = state.means.detach().mean(0)
        extent = (state.means.detach() - center).square().sum(-1).mean().sqrt().clamp_min(1e-4)
        statistics = (center, extent)
        for first in range(0, count, gaussian_chunk_size):
            last = min(first + gaussian_chunk_size, count)
            ids = torch.arange(first, last, dtype=torch.long, device=device)
            support = self.support[first:last].to(device)
            features = self.feature_sum[first:last].to(device)
            features = features / support.clamp_min(torch.finfo(features.dtype).tiny)[:, None]
            evidence = None
            if shape_evidence is not None:
                evidence = (shape_evidence(ids) if callable(shape_evidence) else
                            shape_evidence[ids.to(shape_evidence.device)])
            logits = decoder(state, ids, features, support, mask_embeddings,
                             shape_evidence=evidence, chunk_size=gaussian_chunk_size,
                             scene_statistics=statistics)
            probabilities = logits.softmax(-1)
            if unobserved == "unknown":
                unseen = support == 0
                probabilities[unseen] = 0
                probabilities[unseen, 0] = 1
            # max retains channel-zero tie behavior; topk alone does not promise it.
            winning_probability, winning_owner = probabilities.max(-1)
            values, indices = probabilities.topk(retained, dim=-1)
            owners[first:last] = winning_owner.to(output_device)
            confidence[first:last] = winning_probability.to(output_device)
            topk_owners[first:last] = indices.to(output_device)
            topk_probabilities[first:last] = values.to(output_device)
            owner_counts.add_(torch.bincount(winning_owner, minlength=queries + 1))
            confidence_sums.index_add_(0, winning_owner, winning_probability.to(confidence_sums))
            probability_sums.add_(probabilities.sum(0).to(probability_sums))
        class_probability = (class_logits.sigmoid() if label_mode == "sigmoid"
                             else class_logits.softmax(-1)[..., :-1])
        class_scores, class_ids = class_probability.max(-1)
        mean_confidence = confidence_sums[1:] / owner_counts[1:].clamp_min(1)
        instance_scores = class_scores.to(mean_confidence) * mean_confidence
        return StreamingMembershipResult(
            gaussian_ids=gaussian_ids, owners=owners, confidence=confidence,
            topk_owners=topk_owners, topk_probabilities=topk_probabilities,
            support=self.support.to(output_device).clone(), class_ids=class_ids.to(output_device),
            class_scores=class_scores.to(output_device), instance_scores=instance_scores.to(output_device),
            owner_counts=owner_counts.to(output_device), confidence_sums=confidence_sums.to(output_device),
            probability_sums=probability_sums.to(output_device),
        )
