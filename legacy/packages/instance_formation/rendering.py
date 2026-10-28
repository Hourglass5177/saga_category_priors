"""Official gsplat rendering and all-contributor lifting for shared queries."""
from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import Tensor
from torch.nn import functional as F

from ..joint_instance.rendering import PinholeCamera, project_memberships
from ..joint_instance.types import RayBundle
from .gaussians import GaussianState


class GaussianRenderer:
    """CUDA backend. Importing the research package itself does not load CUDA."""

    def __init__(self, *, channel_chunk=32, tile_size=16):
        self.channel_chunk = channel_chunk
        self.tile_size = tile_size

    @staticmethod
    def _intrinsics(state: GaussianState, camera: PinholeCamera):
        # RGB-D calibration uses integer pixel centers. gsplat evaluates each
        # pixel at (x + .5, y + .5), so convert only at the rasterizer boundary.
        intrinsic = camera.intrinsics.to(state.means).clone()
        intrinsic[:2, 2] += .5
        return intrinsic[None]

    def render(self, state: GaussianState, camera: PinholeCamera,
               features: Tensor | None = None, *, depth=False):
        from gsplat import rasterization

        native_color = features is None
        colors = state.sh if native_color else features.to(state.means)
        viewmat = camera.world_to_camera.to(state.means)[None]
        intrinsic = self._intrinsics(state, camera)
        rendered, alpha, meta = rasterization(
            **state.render_parameters(), colors=colors, viewmats=viewmat, Ks=intrinsic,
            width=camera.width, height=camera.height, packed=True,
            sh_degree=state.sh_degree if native_color else None,
            render_mode="RGB+ED" if depth else "RGB", tile_size=self.tile_size,
            channel_chunk=self.channel_chunk, rasterize_mode="classic")
        return rendered[0], alpha[0, ..., 0], meta

    @torch.no_grad()
    def prepare_contributions(self, state: GaussianState, camera: PinholeCamera):
        from gsplat import fully_fused_projection
        radii, means2d, depths, conics, _ = fully_fused_projection(
            state.means, None, state.quats, state.scales,
            camera.world_to_camera.to(state.means)[None],
            self._intrinsics(state, camera), camera.width, camera.height,
            packed=False, opacities=state.opacities)
        return radii, means2d, depths, conics, state.opacities[None]

    @torch.no_grad()
    def contributions(self, state: GaussianState, camera: PinholeCamera,
                      pixels_xy: Tensor, *, projection=None) -> RayBundle:
        """All physical contributors for unique integer pixels, never top-k IDs.

        The upstream sparse layout accepts (row,col), unlike camera (x,y).
        Projection is dense for one camera, preserving original Gaussian IDs.
        """
        from gsplat import (build_sparse_tile_layout,
                            isect_tiles_sparse,
                            rasterize_num_contributing_gaussians_sparse,
                            rasterize_contributing_gaussian_ids_sparse)

        device = state.means.device
        pixels_xy = pixels_xy.to(device=device, dtype=torch.int32)
        n = len(pixels_xy)
        if n == 0:
            empty = torch.empty(0, device=device, dtype=torch.long)
            return RayBundle(empty, empty, state.means.new_empty(0),
                             state.means.new_empty(0), empty)
        tw, th = math.ceil(camera.width / self.tile_size), math.ceil(camera.height / self.tile_size)
        radii, means2d, depths, conics, opacity = (
            self.prepare_contributions(state, camera) if projection is None else projection)
        camera_ids = torch.zeros(n, device=device, dtype=torch.int32)
        active, tile_mask, pixel_mask, pixel_cumsum, pixel_map = build_sparse_tile_layout(
            pixels_xy[:, [1, 0]], camera_ids, 1, self.tile_size, tw, th)
        offsets, flat_ids = isect_tiles_sparse(means2d, radii, depths, tile_mask,
                                              active, 1, self.tile_size, tw, th)
        common = (means2d, conics, opacity, active, offsets, flat_ids,
                  pixel_mask, pixel_cumsum, pixel_map)
        counts, alpha = rasterize_num_contributing_gaussians_sparse(
            *common, camera.width, camera.height, self.tile_size, tw, th)
        ids, weights = rasterize_contributing_gaussian_ids_sparse(
            *common, counts, camera.width, camera.height, self.tile_size, tw, th)
        valid = ids >= 0
        ray_ids = torch.arange(n, device=device)[:, None].expand_as(ids)[valid]
        return RayBundle(ray_ids, ids[valid].long(), weights[valid], 1 - alpha,
                         torch.full((n,), camera.view_index, device=device, dtype=torch.long))


def concatenate_rays(bundles: Sequence[RayBundle]) -> RayBundle:
    offset, indices = 0, []
    for rays in bundles:
        indices.append(rays.ray_index + offset)
        offset += rays.num_rays
    return RayBundle(torch.cat(indices), torch.cat([r.gaussian_index for r in bundles]),
                     torch.cat([r.weight for r in bundles]),
                     torch.cat([r.residual for r in bundles]),
                     torch.cat([r.view_index for r in bundles]))


def sample_image_features(features: Tensor, pixels_xy: Tensor, width: int, height: int):
    """CHW feature maps sampled in the corresponding camera's pixel frame."""
    xy = pixels_xy.to(features)
    grid = torch.stack((2 * (xy[:, 0] + .5) / width - 1,
                        2 * (xy[:, 1] + .5) / height - 1), -1)
    return F.grid_sample(features[None], grid[None, None], align_corners=False,
                         mode="bilinear")[0, :, 0].T


def lift_features(rays: RayBundle, pixel_features: Tensor, num_gaussians: int,
                  *, edge_chunk_size=65536):
    """Weighted backprojection retaining gradients to the pixel backbone.

    Only visible Gaussian rows are materialized. Their IDs remain global and
    never become a permanent candidate restriction for later views/iterations.
    """
    ids, inverse = torch.unique(rays.gaussian_index, sorted=True, return_inverse=True)
    support = pixel_features.new_zeros(len(ids))
    sums = pixel_features.new_zeros((len(ids), pixel_features.shape[-1]))
    for start in range(0, len(inverse), edge_chunk_size):
        sl = slice(start, start + edge_chunk_size)
        weight = rays.weight[sl].to(pixel_features)
        support = support.index_add(0, inverse[sl], weight)
        sums = sums.index_add(0, inverse[sl], pixel_features[rays.ray_index[sl]] * weight[:, None])
    return ids, sums / support.clamp_min(torch.finfo(sums.dtype).tiny)[:, None], support


def render_sparse_memberships(rays: RayBundle, gaussian_ids: Tensor, probabilities: Tensor):
    """Project only the active rows; ids must cover every Gaussian in rays."""
    local = torch.searchsorted(gaussian_ids, rays.gaussian_index)
    compact = RayBundle(rays.ray_index, local, rays.weight, rays.residual, rays.view_index)
    return project_memberships(compact, probabilities)


def pixel_grid(camera: PinholeCamera, *, stride=1, device="cpu"):
    y, x = torch.meshgrid(torch.arange(0, camera.height, stride, device=device),
                          torch.arange(0, camera.width, stride, device=device), indexing="ij")
    return torch.stack((x.reshape(-1), y.reshape(-1)), -1)
