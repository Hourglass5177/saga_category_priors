"""Densify the 3DGS reconstruction where 2D detection says a small object is (plan v5).

ScanNet++ small objects end up with a few dozen Gaussians and are often never the
strongest Gaussian of any pixel (ledger 1.4/1.5): the reconstruction, not the
segmentation, is the bottleneck. Standard 3DGS densifies a Gaussian when its mean
view-space positional gradient reaches ``densify_grad_threshold``; small objects give small
gradients and lose. Here the threshold is lowered (x ``scale``) for "focus" Gaussians:

* ``mask`` mode: Gaussians whose projected centre fell inside a focus mask (union of the
  small-class GroundingDINO+SAM masks of that view, optionally size-checked against the
  class prior; ``tools/make_focus_masks.py``) in at least one view since the previous
  densification step;
* ``random`` mode (budget control): the same number of Gaussians, drawn uniformly among
  those observed since the previous densification step.

``focus_hits`` is book-kept exactly like ``denom`` (zeroed when Gaussians are added, indexed
when pruned), so focus is a per-interval property, not inherited forever.

With mode ``off`` (or no focus tensor) ``per_gaussian_threshold`` returns the scalar
threshold unchanged, so the densification code path is the original one.
"""
from __future__ import annotations

import torch

MODES = ("off", "mask", "random")


def per_gaussian_threshold(base: float, focus_hits, denom, mode: str, scale: float,
                           generator: torch.Generator | None = None):
    """Scalar ``base`` when off; otherwise a (N,) tensor, ``base * scale`` on focus Gaussians."""
    if mode == "off" or focus_hits is None:
        return base
    if mode not in MODES:
        raise ValueError(f"unknown focus mode {mode!r}")
    focus = focus_hits.reshape(-1) > 0
    if mode == "random":
        observed = torch.nonzero(denom.reshape(-1) > 0).flatten()
        count = min(int(focus.sum()), len(observed))
        focus = torch.zeros_like(focus)
        if count:
            order = torch.randperm(len(observed), generator=generator,
                                   device="cpu").to(observed.device)
            focus[observed[order[:count]]] = True
    threshold = torch.full(focus.shape, float(base), device=focus.device)
    threshold[focus] = float(base) * float(scale)
    return threshold


def pad_threshold(threshold, count: int, base: float):
    """Extend a per-Gaussian threshold to ``count`` Gaussians (new clones get ``base``)."""
    if not torch.is_tensor(threshold) or len(threshold) >= count:
        return threshold
    pad = torch.full((count - len(threshold),), float(base), device=threshold.device)
    return torch.cat([threshold, pad])


def focus_summary(threshold, base: float) -> int:
    """Number of focus Gaussians in a threshold returned by ``per_gaussian_threshold``."""
    if not torch.is_tensor(threshold):
        return 0
    return int((threshold < float(base)).sum())


def project_in_mask(xyz: torch.Tensor, full_proj_transform: torch.Tensor, image_width: int,
                    image_height: int, mask: torch.Tensor) -> torch.Tensor:
    """Which Gaussian centres project (in front of the camera) into ``mask``.

    ``full_proj_transform`` is the 3DGS row-vector convention (``[x, 1] @ M``); pixel
    coordinates of the image (``image_width`` x ``image_height``) are rescaled to the mask
    resolution, so masks from the half-resolution pipeline work for any training size.
    """
    ones = torch.ones((len(xyz), 1), device=xyz.device, dtype=xyz.dtype)
    clip = torch.cat([xyz, ones], dim=1) @ full_proj_transform.to(xyz.dtype)
    w = clip[:, 3]
    front = w > 1e-6
    safe_w = torch.where(front, w, torch.ones_like(w))
    px = ((clip[:, 0] / safe_w + 1.0) * image_width - 1.0) * 0.5
    py = ((clip[:, 1] / safe_w + 1.0) * image_height - 1.0) * 0.5
    mask_h, mask_w = mask.shape[-2:]
    col = torch.floor((px + 0.5) * mask_w / image_width).long()
    row = torch.floor((py + 0.5) * mask_h / image_height).long()
    inside = front & (col >= 0) & (col < mask_w) & (row >= 0) & (row < mask_h)
    result = torch.zeros(len(xyz), dtype=torch.bool, device=xyz.device)
    idx = torch.nonzero(inside).flatten()
    if len(idx):
        result[idx] = mask.to(xyz.device)[row[idx], col[idx]]
    return result


def load_focus_masks(path) -> dict[str, torch.Tensor]:
    """``tools/make_focus_masks.py`` output: one npz per scene, key = image name."""
    import numpy as np

    data = np.load(path)
    masks = {}
    for key in data.files:
        if key.startswith("shape__"):
            continue
        shape = tuple(int(v) for v in data[f"shape__{key}"])
        bits = np.unpackbits(data[key])[: shape[0] * shape[1]]
        masks[key] = torch.from_numpy(bits.reshape(shape).astype(bool))
    return masks


def save_focus_masks(path, masks: dict) -> None:
    import numpy as np

    arrays = {}
    for key, mask in masks.items():
        mask = np.asarray(mask, dtype=bool)
        arrays[key] = np.packbits(mask.reshape(-1))
        arrays[f"shape__{key}"] = np.asarray(mask.shape, dtype=np.int64)
    np.savez_compressed(path, **arrays)
