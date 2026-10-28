"""CPU emulation of the frozen teacher's sampled-pixel rasterization rules.

The source is submodules/diff-gaussian-rasterization/cuda_rasterizer in the
unchanged teacher checkout. This is numerical emulation, not a claim of bitwise
CUDA equivalence. Validate a scene with experiments/joint_instance/check_native_rendering.py.
The original idealised EWA reference remains in rendering.py.
"""
from __future__ import annotations

import ast
from dataclasses import replace
import math
from pathlib import Path
from typing import Sequence

import torch
from torch import Tensor

from .rendering import PinholeCamera, validate_ray_bundle
from .types import RayBundle


def read_reconstruction_camera_settings(model_root: str | Path) -> dict:
    """Read the recorded Namespace without executing its contents."""
    path = Path(model_root) / "cfg_args"
    expression = ast.parse(path.read_text(encoding="utf-8"), mode="eval").body
    if (not isinstance(expression, ast.Call) or not isinstance(expression.func, ast.Name)
            or expression.func.id != "Namespace" or expression.args
            or any(item.arg is None for item in expression.keywords)):
        raise ValueError(f"Expected a literal Namespace in {path}")
    values = {item.arg: ast.literal_eval(item.value) for item in expression.keywords}
    if type(values.get("allow_principle_point_shift")) is not bool:
        raise ValueError(f"Missing recorded allow_principle_point_shift in {path}")
    return values


def camera_at_reconstruction_resolution(camera: PinholeCamera, settings: dict) -> PinholeCamera:
    """Match teacher loadCam at resolution_scale=1, retaining its FoV policy."""
    resolution = settings.get("resolution")
    if not isinstance(resolution, (int, float)):
        raise ValueError("Missing recorded camera resolution")
    width, height = camera.width, camera.height
    if resolution in (1, 2, 4, 8):
        output_width, output_height = round(width/resolution), round(height/resolution)
    else:
        scale = (width/1600 if width > 1600 else 1.) if resolution == -1 else width/resolution
        output_width, output_height = int(width/scale), int(height/scale)
    if min(output_width, output_height) <= 0:
        raise ValueError("Invalid reconstruction image size")
    intrinsic = camera.intrinsics.clone()
    intrinsic[0, 0] *= output_width/width
    intrinsic[1, 1] *= output_height/height
    # The frozen teacher forwards original cx/cy into Camera even after resize.
    # Preserve that implementation here; do not silently repair its projection.
    return replace(camera, intrinsics=intrinsic, width=output_width, height=output_height)


def native_camera_matrices(camera: PinholeCamera, *, principal_point_shift: bool) -> tuple[Tensor, Tensor, float, float]:
    """Return row-major world-to-camera/clip and native tan(FoV/2).

    The teacher builds its projection with znear=.01/zfar=100, but preprocess
    separately culls centre depth <= .2. ndc2Pix subsequently applies the native
    half-pixel convention. Off-centre intrinsics are used only when training's
    recorded allow_principle_point_shift is true.
    """
    intrinsic = torch.as_tensor(camera.intrinsics, dtype=torch.float32, device="cpu")
    view = torch.as_tensor(camera.world_to_camera, dtype=torch.float32, device="cpu")
    if intrinsic.shape != (3, 3) or view.shape != (4, 4):
        raise ValueError("Expected 3x3 K and 4x4 world-to-camera")
    if not torch.isfinite(intrinsic).all() or not torch.isfinite(view).all():
        raise ValueError("Non-finite camera")
    if intrinsic[0, 1] != 0 or intrinsic[1, 0] != 0 or not torch.equal(intrinsic[2], torch.tensor([0., 0., 1.])):
        raise ValueError("Native teacher supports an unskewed PINHOLE camera")
    fx, fy = float(intrinsic[0, 0]), float(intrinsic[1, 1])
    if fx <= 0 or fy <= 0 or min(camera.width, camera.height) <= 0:
        raise ValueError("Positive focal lengths and image dimensions are required")
    # Match focal2fov then getProjectionMatrix/tan in the teacher Python path.
    tanx = math.tan(math.atan(camera.width / (2*fx)))
    tany = math.tan(math.atan(camera.height / (2*fy)))
    near, far = .01, 100.
    top, bottom = tany*near, -tany*near
    right, left = tanx*near, -tanx*near
    if principal_point_shift:
        offset_x = (float(intrinsic[0, 2])-camera.width/2)/(camera.width/(2*tanx))*near
        offset_y = (float(intrinsic[1, 2])-camera.height/2)/(camera.height/(2*tany))*near
        top, bottom, right, left = top+offset_y, bottom+offset_y, right+offset_x, left+offset_x
    projection = torch.zeros((4, 4), dtype=torch.float32)
    projection[0, 0], projection[1, 1] = 2*near/(right-left), 2*near/(top-bottom)
    projection[0, 2], projection[1, 2] = (right+left)/(right-left), (top+bottom)/(top-bottom)
    projection[3, 2], projection[2, 2] = 1., far/(far-near)
    projection[2, 3] = -(far*near)/(far-near)
    return view, projection @ view, tanx, tany


def _transform_points(points: Tensor, matrix: Tensor) -> Tensor:
    # The frozen teacher's sm89 binary contracts transformPoint4x{3,4} into:
    # mul(y,m1), fma(x,m0,previous), fma(z,m2,previous), add(translation).
    # Each fma rounds once to float32. Separate float32 multiply/add can swap
    # neighbouring depth keys even when total opacity still agrees, changing
    # the distribution of T*alpha across Gaussian identities. Double arithmetic
    # preserves each float32 product before the single float32 rounding here.
    result = points[:, 1:2]*matrix[:, 1][None]
    result = (points[:, 0:1].double()*matrix[:, 0][None].double()+result.double()).float()
    result = (points[:, 2:3].double()*matrix[:, 2][None].double()+result.double()).float()
    return result + matrix[:, 3][None]


def _native_ndc_to_pixel(projected: Tensor, size: Tensor) -> Tensor:
    # auxiliary.h uses unsuffixed 1.0/0.5 literals: the expression evaluates in
    # double before the float return value is stored in points_xy_image.
    return (((projected.double()+1.)*size.double()-1.)*.5).float()


def _native_tile_rectangle(centers: Tensor, radius: Tensor, grid: Tensor) -> tuple[Tensor, Tensor]:
    # getRect takes an integer radius and performs truncation toward zero, not
    # floor/ceil. Preserve the source's +BLOCK_X then -1 rounding order.
    rect_min = torch.trunc((centers-radius[:, None])/16).long().clamp_min(0)
    rect_max = torch.trunc(((centers+radius[:, None])+16.-1.)/16).long().clamp_min(0)
    return torch.minimum(rect_min, grid[None]), torch.minimum(rect_max, grid[None])


@torch.no_grad()
def rasterize_native_gaussians(xyz: Tensor, covariance: Tensor, opacity: Tensor,
                              cameras: Sequence[PinholeCamera],
                              pixel_coordinates: Sequence[Tensor] | None = None, *,
                              principal_point_shift: bool,
                              ray_chunk_size: int = 128, gaussian_chunk_size: int = 4096,
                              world_to_clip: Sequence[Tensor] | None = None,
                              contribution_sink=None) -> RayBundle:
    """Keep every contributor actually accepted by the native rasterizer.

    All thresholds here are the frozen renderer's forward rules, not confidence
    thresholds for selecting dominant Gaussians: z>.2, FoV Jacobian clamp 1.3,
    covariance diagonal +.3, native 16x16 tile rectangle, alpha<=.99,
    alpha>=1/255, and termination *before* a splat would lower T below .0001.
    The returned residual is exactly the emulated renderer's final T.

    Inputs are frozen CPU float32 geometry. Coordinates must be native integer
    pixels. Optional world_to_clip supplies the teacher's already-built matrix
    for numerical validation; normal preparation uses native_camera_matrices.
    """
    if any(t.device.type != "cpu" or t.dtype != torch.float32 for t in (xyz, covariance, opacity)):
        raise ValueError("Native CPU emulation requires float32 CPU geometry")
    if xyz.ndim != 2 or xyz.shape[1] != 3 or covariance.shape != (len(xyz), 3, 3):
        raise ValueError("Expected XYZ [N,3] and covariance [N,3,3]")
    opacity = opacity.reshape(-1)
    if opacity.shape != (len(xyz),) or (opacity < 0).any() or (opacity > 1).any():
        raise ValueError("Expected opacity probabilities [N]")
    if not all(torch.isfinite(t).all() for t in (xyz, covariance, opacity)):
        raise ValueError("Non-finite Gaussian input")
    if type(principal_point_shift) is not bool:
        raise ValueError("Pass the reconstruction's recorded principal-point setting")
    if min(ray_chunk_size, gaussian_chunk_size) <= 0:
        raise ValueError("Chunk sizes must be positive")
    if pixel_coordinates is not None and len(pixel_coordinates) != len(cameras):
        raise ValueError("Need sampled pixels for every camera")
    if world_to_clip is not None and len(world_to_clip) != len(cameras):
        raise ValueError("Need native projection for every camera")
    edge_rays, edge_gaussians, weights, residuals, views = [], [], [], [], []
    ray_offset = 0
    for v, camera in enumerate(cameras):
        view, projection, tanx, tany = native_camera_matrices(camera, principal_point_shift=principal_point_shift)
        if world_to_clip is not None:
            projection = torch.as_tensor(world_to_clip[v], dtype=torch.float32, device="cpu")
            if projection.shape != (4, 4) or not torch.isfinite(projection).all():
                raise ValueError("Invalid native world-to-clip matrix")
        if pixel_coordinates is None:
            yy, xx = torch.meshgrid(torch.arange(camera.height), torch.arange(camera.width), indexing="ij")
            pixels = torch.stack((xx.flatten(), yy.flatten()), -1)
        else:
            pixels = torch.as_tensor(pixel_coordinates[v], device="cpu")
        if pixels.ndim != 2 or pixels.shape[1] != 2 or not torch.isfinite(pixels).all() or not torch.equal(pixels, pixels.round()):
            raise ValueError("Native sampled coordinates must be integer [x,y] pixels")
        pixels = pixels.long()
        if ((pixels[:, 0] < 0) | (pixels[:, 0] >= camera.width) |
                (pixels[:, 1] < 0) | (pixels[:, 1] >= camera.height)).any():
            raise ValueError("Sampled pixel outside image")
        positions = _transform_points(xyz, view[:3])
        ids = torch.nonzero(positions[:, 2] > .2, as_tuple=False).flatten()
        positions = positions[ids]
        homogeneous = _transform_points(xyz[ids], projection)
        projected = homogeneous[:, :2] * (1./(homogeneous[:, 3:4]+1e-7))
        size = xyz.new_tensor([camera.width, camera.height])
        centers = _native_ndc_to_pixel(projected, size[None])
        z = positions[:, 2]
        limit_x, limit_y = 1.3*xyz.new_tensor(tanx), 1.3*xyz.new_tensor(tany)
        x = positions[:, 0].div(z).clamp(-limit_x, limit_x)*z
        y = positions[:, 1].div(z).clamp(-limit_y, limit_y)*z
        # rasterizer_impl computes focal from the float32 FoV arguments.
        focal_x = xyz.new_tensor(camera.width)/(2*xyz.new_tensor(tanx))
        focal_y = xyz.new_tensor(camera.height)/(2*xyz.new_tensor(tany))
        jacobian = xyz.new_zeros((len(ids), 2, 3))
        jacobian[:, 0, 0], jacobian[:, 1, 1] = focal_x/z, focal_y/z
        jacobian[:, 0, 2] = -(focal_x*x)/(z*z)
        jacobian[:, 1, 2] = -(focal_y*y)/(z*z)
        transformed = jacobian @ view[:3, :3]
        # Native consumes packed upper-triangle covariance, not a symmetrising
        # repair; read_gaussians supplies the matching symmetric covariance.
        cov = covariance[ids]
        cov = torch.stack((cov[:, 0, 0], cov[:, 0, 1], cov[:, 0, 2],
                           cov[:, 0, 1], cov[:, 1, 1], cov[:, 1, 2],
                           cov[:, 0, 2], cov[:, 1, 2], cov[:, 2, 2]), -1).reshape(-1, 3, 3)
        screen = transformed @ cov @ transformed.transpose(-1, -2)
        # GLM indexes [column][row], so cov[0][1] is row 1, column 0.
        a, b, c = screen[:, 0, 0]+.3, screen[:, 1, 0], screen[:, 1, 1]+.3
        determinant = a*c-b*b
        inverse_det = 1./determinant
        conic = torch.stack((c*inverse_det, -b*inverse_det, a*inverse_det), -1)
        middle = .5*(a+c)
        root = torch.sqrt(torch.fmax(xyz.new_tensor(.1), middle*middle-determinant))
        radius = torch.ceil(3*torch.sqrt(torch.fmax(middle+root, middle-root)))
        # Overflowed float-to-int radius is nonpositive in CUDA, and its entry
        # is not emitted by duplicateWithKeys (which requires radii>0).
        valid = (determinant != 0) & torch.isfinite(radius) & (radius > 0) & (radius < 2147483648.)
        grid = torch.tensor([(camera.width+15)//16, (camera.height+15)//16])
        rect_min, rect_max = _native_tile_rectangle(centers, radius, grid)
        valid &= (rect_max > rect_min).all(-1)
        keep = torch.nonzero(valid, as_tuple=False).flatten()
        keep = keep[torch.argsort(positions[keep, 2], stable=True)]
        ids, centers, conic = ids[keep], centers[keep], conic[keep]
        rect_min, rect_max = rect_min[keep], rect_max[keep]
        tiles = pixels // 16
        tile_keys = tiles[:, 1]*grid[0]+tiles[:, 0]
        residual = xyz.new_ones(len(pixels))
        for tile in torch.unique(tile_keys).tolist():
            tx, ty = tile % int(grid[0]), tile // int(grid[0])
            hit = ((rect_min[:, 0] <= tx) & (rect_max[:, 0] > tx) &
                   (rect_min[:, 1] <= ty) & (rect_max[:, 1] > ty))
            splats = torch.nonzero(hit, as_tuple=False).flatten()
            pixel_ids = torch.nonzero(tile_keys == tile, as_tuple=False).flatten()
            for pixel_start in range(0, len(pixel_ids), ray_chunk_size):
                local_rays = pixel_ids[pixel_start:pixel_start+ray_chunk_size]
                sample = pixels[local_rays].float()
                transmittance = xyz.new_ones(len(local_rays))
                alive = torch.ones(len(local_rays), dtype=torch.bool)
                for start in range(0, len(splats), gaussian_chunk_size):
                    chunk = splats[start:start+gaussian_chunk_size]
                    delta = centers[chunk][None]-sample[:, None]
                    cx, cy, cz = conic[chunk].unbind(-1)
                    dx, dy = delta.unbind(-1)
                    power = -.5*(cx[None]*dx*dx+cz[None]*dy*dy)-cy[None]*dx*dy
                    alpha = torch.fmin(xyz.new_tensor(.99), opacity[ids[chunk]][None]*torch.exp(power))
                    active = ~(power > 0) & (alpha >= 1./255.) & alive[:, None]
                    alpha = torch.where(active, alpha, torch.zeros_like(alpha))
                    cumulative = torch.cumprod(torch.cat((transmittance[:, None], 1.-alpha), -1), -1)
                    before, after = cumulative[:, :-1], cumulative[:, 1:]
                    failed = after < .0001
                    accepted = active & ~failed
                    contribution = before*alpha
                    retained = torch.nonzero(accepted, as_tuple=False)
                    if len(retained):
                        ri = local_rays[retained[:, 0]]+ray_offset
                        gi = ids[chunk[retained[:, 1]]]
                        wt = contribution[retained[:, 0], retained[:, 1]]
                        if contribution_sink is None:
                            edge_rays.append(ri)
                            edge_gaussians.append(gi)
                            weights.append(wt)
                        else:
                            contribution_sink(ri, gi, wt)
                    stopped = failed.any(-1)
                    first_stop = failed.int().argmax(-1)
                    transmittance = torch.where(stopped, before.gather(1, first_stop[:, None])[:, 0], after[:, -1])
                    alive &= ~stopped
                    if not alive.any():
                        break
                residual[local_rays] = transmittance
        residuals.append(residual)
        views.append(torch.full((len(pixels),), int(camera.view_index), dtype=torch.long))
        ray_offset += len(pixels)
    empty = torch.empty(0, dtype=torch.long)
    result = RayBundle(torch.cat(edge_rays) if edge_rays else empty,
        torch.cat(edge_gaussians) if edge_gaussians else empty.clone(),
        torch.cat(weights) if weights else xyz.new_empty(0),
        torch.cat(residuals) if residuals else xyz.new_empty(0),
        torch.cat(views) if views else empty.clone())
    # A streaming result has residuals but deliberately no persisted edges.
    if contribution_sink is None:
        validate_ray_bundle(result, len(xyz))
    return result
