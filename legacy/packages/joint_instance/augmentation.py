"""Training-only missing image evidence on one common scene-wide ray domain.

This deletes observations, not geometry or supervised instance membership. An
image rectangle is missing evidence, not a newly rendered physical occluder.
Frozen per-ray semantic features are lifted again from retained evidence. The
common reconstruction and its RGB remain fixed; geometry is not reconstructed
anew after dropping semantic observations.
"""
from __future__ import annotations

from dataclasses import replace
import math

import torch

from .types import RayBundle, SceneInput


def _relift_features(scene: SceneInput, rays: RayBundle, ray_features: torch.Tensor) -> torch.Tensor:
    """Replace only the declared semantic block, without a second N*D buffer."""
    interval = scene.metadata.get("dense_feature_slice")
    if not isinstance(interval, (list, tuple)) or len(interval) != 2:
        raise ValueError("Per-ray semantic features require dense_feature_slice=[start,end]")
    start, stop = interval
    support_index = scene.metadata.get("dense_support_index")
    if (not isinstance(start, int) or not isinstance(stop, int) or
            not 0 <= start < stop <= scene.features.shape[1] or
            not isinstance(support_index, int) or not 0 <= support_index < scene.features.shape[1] or
            start <= support_index < stop or ray_features.shape != (rays.num_rays, stop-start)):
        raise ValueError("Semantic feature slice/support column disagree with per-ray features")
    features = scene.features.clone()
    lifted = features[:, start:stop]
    lifted.zero_()
    mass = features.new_zeros(len(scene.xyz))
    for offset in range(0, len(rays.weight), 65536):
        block = slice(offset, offset + 65536)
        weights = rays.weight[block].to(features)
        lifted.index_add_(0, rays.gaussian_index[block],
                          ray_features[rays.ray_index[block]].to(features) * weights[:, None])
        mass.index_add_(0, rays.gaussian_index[block], weights)
    lifted.div_(mass.clamp_min(1e-8)[:, None])
    features[:, support_index] = (mass > 0).to(features)
    return features


def augment_evidence(scene: SceneInput, view_dropout: float = .2,
                     ray_dropout: float = .1) -> SceneInput:
    """Drop common views/pixels while preserving every Gaussian and GT index.

    With ``metadata['ray_pixels']`` shaped [P,2], ray_dropout is the approximate
    image-area fraction of one random rectangle per retained view. Otherwise it
    is an independent per-ray dropout probability. At least one view and one
    ray in each retained view survive. Sampling uses the global torch RNG on the
    ray device, so the training checkpoint's RNG state determines augmentation.
    Optional frozen ray_features are gathered and lifted again on precisely the
    retained rays; their declared point-feature block cannot retain dropped-view
    evidence. An unrepresented Gaussian gets zero semantic features/support.

    A prompt is omitted if an originally positive alternative loses all its
    foreground. Keeping its now-zero mask would turn missing evidence into a
    negative observation. Omitting the entire prompt preserves alternative-row
    indices for independently stored training role labels.
    """
    if not all(math.isfinite(value) and 0 <= value <= 1
               for value in (view_dropout, ray_dropout)):
        raise ValueError("Evidence dropout probabilities must lie in [0,1]")
    if scene.ray_features is None:
        if view_dropout > 0 and scene.metadata.get("feature_source") == "frozen_saga_features":
            raise ValueError("Cannot remove views from scene-trained SAGA point features without per-ray features")
        if (view_dropout > 0 or ray_dropout > 0) and (
                scene.metadata.get("dense_feature_slice") is not None or
                scene.metadata.get("feature_source") == "dense_frozen_images"):
            raise ValueError("Semantic evidence dropout requires cached per-ray features")
    elif scene.ray_features.ndim != 2 or scene.ray_features.shape[0] != scene.rays.num_rays:
        raise ValueError("ray_features must contain one frozen feature row per ray")
    rays = scene.rays
    full_cache = scene.metadata.get("full_image_cache")
    if full_cache and ray_dropout:
        raise ValueError("Full-image sufficient statistics require rectangle/ray dropout disabled")
    if rays.num_rays == 0 or (view_dropout == 0 and ray_dropout == 0):
        if full_cache:
            from .full_image import FullImageCache
            return FullImageCache(full_cache).aggregate(scene, list(range(len(scene.metadata["views"]))))
        return scene
    device = rays.view_index.device
    views = torch.unique(rays.view_index, sorted=True)
    kept_views = torch.rand(len(views), device=device) >= view_dropout
    if not kept_views.any():
        kept_views[torch.randint(len(views), (), device=device)] = True
    keep = torch.zeros(rays.num_rays, dtype=torch.bool, device=device)
    pixels = scene.metadata.get("ray_pixels")
    if pixels is not None:
        pixels = torch.as_tensor(pixels, dtype=torch.float32, device=device)
        if pixels.shape != (rays.num_rays, 2) or not torch.isfinite(pixels).all():
            raise ValueError("ray_pixels must contain one finite [x,y] pair per ray")
    image_sizes = scene.metadata.get("view_image_sizes")
    for view in views[kept_views]:
        indices = torch.where(rays.view_index == view)[0]
        retained = torch.ones(len(indices), dtype=torch.bool, device=device)
        if ray_dropout > 0:
            if pixels is None:
                retained = torch.rand(len(indices), device=device) >= ray_dropout
            else:
                coordinates = pixels[indices]
                lower = coordinates.amin(0)
                extent = coordinates.amax(0) - lower + 1
                if image_sizes is not None and 0 <= int(view) < len(image_sizes):
                    extent = torch.as_tensor(image_sizes[int(view)], dtype=pixels.dtype, device=device)
                    if extent.shape != (2,) or not torch.isfinite(extent).all() or (extent <= 0).any():
                        raise ValueError("view_image_sizes must contain positive [width,height] pairs")
                    lower = torch.zeros_like(lower)
                # Random aspect ratio; clipping keeps the rectangle in-frame.
                aspect = torch.exp((torch.rand((), device=device) * 2 - 1) * math.log(2.))
                fraction = torch.stack((torch.sqrt(ray_dropout * aspect),
                                        torch.sqrt(ray_dropout / aspect))).clamp_max(1.)
                if ray_dropout == 1:
                    fraction = torch.ones_like(fraction)
                size = extent * fraction
                corner = lower + torch.rand(2, device=device) * (extent - size)
                inside = ((coordinates >= corner) & (coordinates < corner + size)).all(-1)
                retained = ~inside
            if not retained.any():
                retained[torch.randint(len(indices), (), device=device)] = True
        keep[indices[retained]] = True
    selected = torch.where(keep)[0]
    remap = torch.full((rays.num_rays,), -1, dtype=torch.long, device=device)
    remap[selected] = torch.arange(len(selected), device=device)
    edge_keep = keep[rays.ray_index]
    augmented_rays = RayBundle(remap[rays.ray_index[edge_keep]],
        rays.gaussian_index[edge_keep], rays.weight[edge_keep], rays.residual[selected],
        rays.view_index[selected])
    ray_features = None if scene.ray_features is None else scene.ray_features[selected]
    features = scene.features if ray_features is None or full_cache else _relift_features(scene, augmented_rays, ray_features)
    observations = []
    for group in scene.observations:
        columns = keep[group.ray_indices]
        if not columns.any():
            continue
        masks = group.masks[:, columns]
        disappeared = (group.masks > 0).any(-1) & ~(masks > 0).any(-1)
        if disappeared.any() and not full_cache:
            continue
        observations.append(replace(group, ray_indices=remap[group.ray_indices[columns]], masks=masks))
    metadata = dict(scene.metadata)
    if pixels is not None:
        metadata["ray_pixels"] = pixels[selected].detach().cpu().tolist()
    metadata["evidence_augmentation"] = {
        "kind": "missing_image_rectangle" if pixels is not None else "missing_uniform_rays",
        "input_views": len(views), "retained_views": int(kept_views.sum()),
        "input_rays": rays.num_rays, "retained_rays": len(selected),
        "input_groups": len(scene.observations), "retained_groups": len(observations),
        "feature_policy": "fixed_point_features" if ray_features is None else "relift_retained_semantic_rays",
    }
    result = replace(scene, features=features, rays=augmented_rays, observations=observations,
                     metadata=metadata, ray_features=ray_features)
    if full_cache:
        from .full_image import FullImageCache
        result = FullImageCache(full_cache).aggregate(result, views[kept_views].cpu().tolist())
        result.metadata["evidence_augmentation"]["feature_policy"] = "full_image_retained_views_only"
    result.metadata["retained_view_indices"] = views[kept_views].cpu().tolist()
    return result
