"""Physical, non-dominant projection for the shared instance explanation.

The reference rasterizer is deliberately a CPU implementation for sampled rays.
It projects 3D covariance to a 2D EWA footprint and composites *every* Gaussian
front to back. It is not a reconstruction of contributions from a max-ID image,
nor an exact volumetric ray integral. Geometry and opacity normally stay frozen.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from torch import Tensor

from .types import RayBundle


@dataclass
class PinholeCamera:
    world_to_camera: Tensor
    intrinsics: Tensor
    width: int
    height: int
    view_index: int = 0


@dataclass
class RenderedAssignments:
    """Unnormalised physical mass: background, objects, then residual.

    ``mass`` contains the learned background in column zero. Residual is the
    remaining ray transmittance, not an additional learned background object.
    In particular, objects are never renormalised to sum to one on their own.
    """

    mass: Tensor
    residual: Tensor

    @property
    def background(self) -> Tensor:
        return self.mass[:, 0]

    @property
    def objects(self) -> Tensor:
        return self.mass[:, 1:]

    @property
    def visible_mass(self) -> Tensor:
        return self.mass.sum(dim=-1)

    @property
    def all_channels(self) -> Tensor:
        return torch.cat((self.mass, self.residual[:, None]), dim=-1)

    @property
    def conservation_mass(self) -> Tensor:
        return self.visible_mass + self.residual


def validate_ray_bundle(rays: RayBundle, num_gaussians: int | None = None,
                        *, atol: float = 2e-5) -> None:
    """Reject missing physical mass instead of silently renormalising it."""
    edge_count = rays.weight.numel()
    if any(t.ndim != 1 for t in (rays.ray_index, rays.gaussian_index, rays.weight,
                                 rays.residual, rays.view_index)):
        raise ValueError("RayBundle fields must be one dimensional")
    if rays.ray_index.numel() != edge_count or rays.gaussian_index.numel() != edge_count:
        raise ValueError("ray, Gaussian and weight edges must have equal length")
    if rays.view_index.numel() != rays.num_rays:
        raise ValueError("one view index is required per ray")
    if rays.ray_index.dtype != torch.long or rays.gaussian_index.dtype != torch.long:
        raise ValueError("ray and Gaussian indices must be torch.long")
    if not torch.isfinite(rays.weight).all() or not torch.isfinite(rays.residual).all():
        raise ValueError("non-finite physical ray mass")
    if (rays.weight < 0).any() or (rays.residual < 0).any():
        raise ValueError("physical ray mass cannot be negative")
    if edge_count:
        if rays.ray_index.min() < 0 or rays.ray_index.max() >= rays.num_rays:
            raise ValueError("ray edge index out of range")
        if rays.gaussian_index.min() < 0:
            raise ValueError("negative Gaussian edge index")
        if num_gaussians is not None and rays.gaussian_index.max() >= num_gaussians:
            raise ValueError("Gaussian edge index out of range")
    total = rays.residual.clone().index_add(0, rays.ray_index, rays.weight)
    if not torch.allclose(total, torch.ones_like(total), rtol=atol, atol=atol):
        raise ValueError("T*alpha contributions plus residual must conserve ray mass")


def project_memberships(rays: RayBundle, memberships: Tensor, *,
                        edge_chunk_size: int = 262144) -> Tensor:
    """Render arbitrary membership channels using all stored T*alpha edges.

    This operation also renders joint parent/region probabilities after their
    last axes have been flattened. It preserves gradients to memberships and
    weights; there is no reliability or maximum-contributor threshold.
    """
    if memberships.ndim != 2 or edge_chunk_size <= 0:
        raise ValueError("memberships must be [Gaussian, channel]; chunk size must be positive")
    if memberships.device != rays.weight.device:
        raise ValueError("memberships and ray contributions must be on the same device")
    result = memberships.new_zeros((rays.num_rays, memberships.shape[1])) + memberships.sum() * 0.
    for start in range(0, rays.weight.numel(), edge_chunk_size):
        stop = start + edge_chunk_size
        weighted = memberships[rays.gaussian_index[start:stop]] * rays.weight[start:stop, None].to(memberships)
        result = result.index_add(0, rays.ray_index[start:stop], weighted)
    return result


def project_assignments(rays: RayBundle, assignment: Tensor, *,
                        validate: bool = True, edge_chunk_size: int = 262144) -> RenderedAssignments:
    if assignment.ndim != 2 or assignment.shape[1] < 1:
        raise ValueError("assignment must include a background column")
    if validate:
        validate_ray_bundle(rays, assignment.shape[0])
        if not torch.isfinite(assignment).all() or (assignment < 0).any():
            raise ValueError("assignment probabilities must be finite and nonnegative")
        if not torch.allclose(assignment.sum(-1), torch.ones_like(assignment[:, 0]), atol=2e-5):
            raise ValueError("background and instance probabilities must sum to one")
    return RenderedAssignments(project_memberships(rays, assignment,
                                edge_chunk_size=edge_chunk_size), rays.residual)


def rasterize_gaussians(xyz: Tensor, covariance: Tensor, opacity: Tensor,
                        cameras: Sequence[PinholeCamera],
                        pixel_coordinates: Sequence[Tensor] | None = None, *,
                        ray_chunk_size: int = 128, gaussian_chunk_size: int = 4096,
                        min_variance: float = 0.3, near: float = 1e-4) -> RayBundle:
    """Differentiable CPU EWA reference, returning all nonzero T*alpha edges.

    Pixel coordinates are [x,y] camera pixel centres (the same convention as K).
    Rays are concatenated in camera order, retaining each supplied pixel order.
    ``min_variance`` is an image-plane covariance regulariser in pixel squared.
    Computational intermediates are bounded by both chunk sizes. The returned
    edge list itself scales with the number of nonzero contributors, so large
    scenes should pass sampled pixels rather than request all image pixels.

    Center depth orders splats, as in ordinary Gaussian splatting. Centers behind
    the near plane are not rendered. No opacity cutoff, dominant-ID map, or hard
    visible-pixel mask is used. Exactly zero/underflowed contributions alone may
    be omitted from the sparse edge list.
    """
    if xyz.device.type != "cpu":
        raise ValueError("the dense reference rasterizer is CPU-only")
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not xyz.is_floating_point():
        raise ValueError("xyz must be a floating [N,3] tensor")
    count = xyz.shape[0]
    if covariance.shape != (count, 3, 3):
        raise ValueError("covariance must be [N,3,3]")
    opacity = opacity.reshape(-1)
    if opacity.shape != (count,) or (opacity < 0).any() or (opacity > 1).any():
        raise ValueError("opacity must contain one probability per Gaussian")
    if any(t.device != xyz.device or t.dtype != xyz.dtype for t in (covariance, opacity)):
        raise ValueError("geometry and opacity must share device and dtype")
    if not all(torch.isfinite(t).all() for t in (xyz, covariance, opacity)):
        raise ValueError("non-finite Gaussian inputs")
    if ray_chunk_size <= 0 or gaussian_chunk_size <= 0 or min_variance <= 0 or near <= 0:
        raise ValueError("chunk sizes, min_variance and near must be positive")
    if pixel_coordinates is not None and len(pixel_coordinates) != len(cameras):
        raise ValueError("supply one pixel-coordinate tensor per camera")
    # Real trained splats can be extremely anisotropic or very near a camera.
    # Float32 perspective covariance can lose its small positive eigenvalue even
    # when the input covariance is valid. Work in float64 without culling splats
    # or changing their alpha support; preserve the public input/output dtype.
    output_dtype = xyz.dtype
    source_epsilon = torch.finfo(output_dtype).eps
    xyz, covariance, opacity = (tensor.to(torch.float64) for tensor in (xyz, covariance, opacity))
    ray_edges: list[Tensor] = []
    gaussian_edges: list[Tensor] = []
    weights: list[Tensor] = []
    residuals: list[Tensor] = []
    view_indices: list[Tensor] = []
    ray_offset = 0
    for view_number, camera in enumerate(cameras):
        transform = torch.as_tensor(camera.world_to_camera, device=xyz.device, dtype=xyz.dtype)
        intrinsic = torch.as_tensor(camera.intrinsics, device=xyz.device, dtype=xyz.dtype)
        if transform.shape != (4, 4) or intrinsic.shape != (3, 3):
            raise ValueError("camera transform/K must be 4x4/3x3")
        if camera.width <= 0 or camera.height <= 0:
            raise ValueError("camera dimensions must be positive")
        if not torch.allclose(intrinsic[2], intrinsic.new_tensor([0., 0., 1.])):
            raise ValueError("pinhole K must have final row [0,0,1]")
        if pixel_coordinates is None:
            yy, xx = torch.meshgrid(torch.arange(camera.height, dtype=xyz.dtype),
                                    torch.arange(camera.width, dtype=xyz.dtype), indexing="ij")
            pixels = torch.stack((xx.reshape(-1), yy.reshape(-1)), dim=-1)
        else:
            pixels = torch.as_tensor(pixel_coordinates[view_number], device=xyz.device, dtype=xyz.dtype)
        if pixels.ndim != 2 or pixels.shape[1] != 2 or not torch.isfinite(pixels).all():
            raise ValueError("sampled pixels must be finite [P,2] tensors")
        if ((pixels[:, 0] < 0) | (pixels[:, 0] >= camera.width) |
            (pixels[:, 1] < 0) | (pixels[:, 1] >= camera.height)).any():
            raise ValueError("sampled pixels must lie within the camera image")
        rotation = transform[:3, :3]
        camera_xyz = xyz @ rotation.T + transform[:3, 3]
        valid = torch.nonzero(camera_xyz[:, 2] > near, as_tuple=False).flatten()
        if valid.numel():
            order = torch.argsort(camera_xyz[valid, 2], stable=True)
            indices = valid[order]
            points = camera_xyz[indices]
            z = points[:, 2]
            homogeneous = points @ intrinsic.T
            centers = homogeneous[:, :2] / z[:, None]
            # Perspective projection Jacobian for a general pinhole first two rows.
            jacobian = (intrinsic[:2][None] - centers[:, :, None] * intrinsic[2][None, None]) / z[:, None, None]
            rotated_covariance = rotation[None] @ covariance[indices] @ rotation.T[None]
            image_covariance = jacobian @ rotated_covariance @ jacobian.transpose(-1, -2)
            image_covariance = (image_covariance + image_covariance.transpose(-1, -2)) * 0.5
            image_covariance = image_covariance + min_variance * torch.eye(2, dtype=xyz.dtype)[None]
            # Do not backpropagate through a failed Cholesky factorisation.
            # Its undefined backward can contaminate otherwise unused rows.
            with torch.no_grad():
                _, info = torch.linalg.cholesky_ex(image_covariance)
            good = torch.nonzero(info == 0, as_tuple=False).flatten()
            bad = torch.nonzero(info != 0, as_tuple=False).flatten()
            inverse = torch.zeros_like(image_covariance)
            fallback_axes = xyz.new_empty((0, 2, 2))
            fallback_precision = xyz.new_empty((0, 2))
            if good.numel():
                factor = torch.linalg.cholesky(image_covariance[good])
                inverse = inverse.index_copy(0, good, torch.cholesky_inverse(factor))
            if bad.numel():
                eigenvalues, eigenvectors = torch.linalg.eigh(image_covariance[bad])
                # Only repair rounding-sized PSD errors inherited from the
                # source dtype. A genuinely indefinite covariance remains invalid.
                tolerance = 64 * source_epsilon * eigenvalues.abs().amax(-1).clamp_min(min_variance)
                if (eigenvalues[:, 0] < -tolerance).any():
                    raise ValueError("projected Gaussian covariance is indefinite beyond input precision")
                fallback_precision = eigenvalues.clamp_min(min_variance).reciprocal()
                fallback_axes = eigenvectors
        else:
            indices = valid
            centers = xyz.new_empty((0, 2))
            inverse = xyz.new_empty((0, 2, 2))
            bad = torch.empty(0, dtype=torch.long)
            fallback_axes = xyz.new_empty((0, 2, 2))
            fallback_precision = xyz.new_empty((0, 2))
        for pixel_start in range(0, pixels.shape[0], ray_chunk_size):
            selected_pixels = pixels[pixel_start:pixel_start + ray_chunk_size]
            length = selected_pixels.shape[0]
            transmittance = xyz.new_ones(length)
            for gaussian_start in range(0, indices.numel(), gaussian_chunk_size):
                gaussian_stop = gaussian_start + gaussian_chunk_size
                ids = indices[gaussian_start:gaussian_stop]
                delta = selected_pixels[:, None] - centers[None, gaussian_start:gaussian_stop]
                quadratic = torch.einsum("pni,nij,pnj->pn", delta,
                                         inverse[gaussian_start:gaussian_stop], delta)
                fallback = torch.nonzero((bad >= gaussian_start) & (bad < gaussian_stop), as_tuple=False).flatten()
                if fallback.numel():
                    local = bad[fallback] - gaussian_start
                    rotated = torch.einsum("pni,nij->pnj", delta[:, local], fallback_axes[fallback])
                    stable_quadratic = (rotated.square() * fallback_precision[fallback][None]).sum(-1)
                    quadratic = quadratic.index_copy(1, local, stable_quadratic)
                alpha = opacity[ids][None] * torch.exp(-0.5 * quadratic.clamp_min(0.))
                # Exact opacity one is allowed. Prefix products remain well defined.
                survival = 1. - alpha.clamp(0., 1.)
                prefix = torch.cat((survival.new_ones((length, 1)),
                                    torch.cumprod(survival, dim=1)[:, :-1]), dim=1)
                contribution = transmittance[:, None] * prefix * alpha
                retained = torch.nonzero(contribution > 0, as_tuple=False)
                if retained.numel():
                    ray_edges.append(retained[:, 0] + ray_offset + pixel_start)
                    gaussian_edges.append(ids[retained[:, 1]])
                    weights.append(contribution[retained[:, 0], retained[:, 1]])
                transmittance = transmittance * survival.prod(dim=1)
            residuals.append(transmittance)
        view_indices.append(torch.full((pixels.shape[0],), int(camera.view_index), dtype=torch.long))
        ray_offset += pixels.shape[0]
    empty_index = torch.empty(0, dtype=torch.long)
    result = RayBundle(
        torch.cat(ray_edges) if ray_edges else empty_index,
        torch.cat(gaussian_edges) if gaussian_edges else empty_index.clone(),
        (torch.cat(weights) if weights else xyz.new_empty(0)).to(output_dtype),
        (torch.cat(residuals) if residuals else xyz.new_empty(0)).to(output_dtype),
        torch.cat(view_indices) if view_indices else empty_index.clone(),
    )
    validate_ray_bundle(result, count)
    return result
