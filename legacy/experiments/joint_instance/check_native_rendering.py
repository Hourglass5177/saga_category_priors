"""GPU numerical comparison against the unchanged teacher rasterizer.

Run only through the existing supervised GPU entry. This checks all-one colors
(visible mass), zero colors on white background (residual), and independent
random RGB colors (distribution of contributions), at sampled native pixels.
It reports numerical agreement, not bitwise equivalence or task accuracy.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from category_priors.joint_instance.data import read_cameras, read_gaussians
from category_priors.joint_instance.native_rendering import (
    camera_at_reconstruction_resolution, native_camera_matrices,
    rasterize_native_gaussians, read_reconstruction_camera_settings,
)
from category_priors.joint_instance.rendering import project_memberships


def _errors(actual, expected, tolerance, coordinates=None):
    difference = (actual-expected).abs().flatten()
    result = {"max_abs": float(difference.max()), "mean_abs": float(difference.mean()),
            "p99_abs": float(torch.quantile(difference, .99)),
            "above_tolerance": int((difference > tolerance).sum()),
            "values": int(difference.numel())}
    if coordinates is not None:
        per_pixel = (actual-expected).abs().amax(-1)
        worst = torch.topk(per_pixel, min(3, len(per_pixel))).indices.tolist()
        result["worst_pixels"] = [{"sample_index": i, "xy": coordinates[i].tolist(),
            "max_abs": float(per_pixel[i]), "actual_rgb": actual[i].tolist(),
            "expected_rgb": expected[i].tolist()} for i in worst]
    return result


def _load_teacher_module(name, path):
    specification = importlib.util.spec_from_file_location(name, path)
    if specification is None or specification.loader is None:
        raise ImportError(f"Cannot load teacher source: {path}")
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def _cpu_transform_diagnostics(args, xyz, covariance, opacity, cameras, pixels, original, generator, shifted):
    """Predict the effect of the transform fix without a CUDA call."""
    from category_priors.joint_instance import native_rendering as adapter
    current_transform = adapter._transform_points

    def unfused_transform(points, matrix):
        return (points[:, 0:1]*matrix[:, 0][None] + points[:, 1:2]*matrix[:, 1][None] +
                points[:, 2:3]*matrix[:, 2][None] + matrix[:, 3][None])

    current = adapter.rasterize_native_gaussians(xyz, covariance, opacity, cameras, pixels,
                                               principal_point_shift=shifted)
    try:
        adapter._transform_points = unfused_transform
        previous = adapter.rasterize_native_gaussians(xyz, covariance, opacity, cameras, pixels,
                                                    principal_point_shift=shifted)
    finally:
        adapter._transform_points = current_transform
    colors = torch.rand((len(xyz), 3), generator=generator)
    current_rgb = project_memberships(current, colors)
    previous_rgb = project_memberships(previous, colors)
    rows, offset = [], 0
    for camera, coordinates, (name, _) in zip(cameras, pixels, original):
        stop = offset+len(coordinates)
        comparison = _errors(current_rgb[offset:stop], previous_rgb[offset:stop],
                             args.absolute_tolerance, coordinates)
        for item in comparison["worst_pixels"]:
            ray = offset+item["sample_index"]
            old_edges = torch.nonzero(previous.ray_index == ray).flatten()
            new_edges = torch.nonzero(current.ray_index == ray).flatten()
            old_ids, new_ids = previous.gaussian_index[old_edges], current.gaussian_index[new_edges]
            common_ids = set(old_ids.tolist()) & set(new_ids.tolist())
            old_common = [j for j in old_ids.tolist() if j in common_ids]
            new_common = [j for j in new_ids.tolist() if j in common_ids]
            changed_ids = sorted({a for a, b in zip(old_common, new_common) if a != b} |
                                 {b for a, b in zip(old_common, new_common) if a != b})
            item["old_contributors"], item["new_contributors"] = len(old_ids), len(new_ids)
            item["common_order_changed"] = old_common != new_common
            item["changed_order_gaussians"] = changed_ids
            item["current_minus_previous_rgb"] = (current_rgb[ray]-previous_rgb[ray]).tolist()
            if changed_ids:
                selected = torch.tensor(changed_ids, dtype=torch.long)
                view = camera.world_to_camera[:3].float()
                old_depth = unfused_transform(xyz[selected], view)[:, 2]
                new_depth = current_transform(xyz[selected], view)[:, 2]
                old_lookup = dict(zip(old_ids.tolist(), previous.weight[old_edges].tolist()))
                new_lookup = dict(zip(new_ids.tolist(), current.weight[new_edges].tolist()))
                item["order_details"] = [{"id": j, "old_depth": float(d0), "new_depth": float(d1),
                    "old_weight": old_lookup[j], "new_weight": new_lookup[j], "color": colors[j].tolist()}
                    for j, d0, d1 in zip(changed_ids, old_depth, new_depth)]
        rows.append({"view": name, "comparison": comparison})
        offset = stop
    report = {"status": "cpu_transform_diagnostic", "scene": args.scene_root.name,
              "claim": "Predicted change from unfused float32 to the observed native FMA transform; no CUDA validation",
              "views": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-root", type=Path, required=True)
    parser.add_argument("--geometry", type=Path)
    parser.add_argument("--source-root", type=Path, default=Path("/root/autodl-tmp/saga/workspace/saga"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--views", type=int, default=2)
    parser.add_argument("--rays-per-view", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--absolute-tolerance", type=float, default=2e-4)
    parser.add_argument("--use-native-projection-matrix", action="store_true",
                        help="Diagnostic only: isolate kernel rules from CPU/GPU camera-matrix rounding")
    parser.add_argument("--cpu-transform-diagnostics", action="store_true",
                        help="CPU only: compare old unfused and current native FMA transform contributions")
    args = parser.parse_args()
    if min(args.views, args.rays_per_view, args.absolute_tolerance) <= 0:
        parser.error("Positive view count, ray count and tolerance are required")
    if not args.cpu_transform_diagnostics and not torch.cuda.is_available():
        raise RuntimeError("This validation requires the supervised baseline CUDA environment")
    torch.set_num_threads(4)
    settings = read_reconstruction_camera_settings(args.scene_root / "output_models")
    shifted = settings["allow_principle_point_shift"]
    geometry = args.geometry or args.scene_root / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply"
    xyz, covariance, opacity, _ = read_gaussians(geometry)
    all_cameras = read_cameras(args.scene_root / "fastRecon/dense/sparse/0")
    indices = torch.linspace(0, len(all_cameras)-1, min(args.views, len(all_cameras))).round().long().tolist()
    generator = torch.Generator().manual_seed(args.seed)
    original, cameras, pixels = [], [], []
    for i, index in enumerate(indices):
        name, raw = all_cameras[index]
        raw.view_index = i
        camera = camera_at_reconstruction_resolution(raw, settings)
        count = min(args.rays_per_view, camera.width*camera.height)
        linear = torch.randperm(camera.width*camera.height, generator=generator)[:count]
        coordinates = torch.stack((linear % camera.width, linear // camera.width), -1)
        original.append((name, raw))
        cameras.append(camera)
        pixels.append(coordinates)
    if args.cpu_transform_diagnostics:
        return _cpu_transform_diagnostics(args, xyz, covariance, opacity, cameras, pixels, original, generator, shifted)
    # Load this exact teacher helper independently of the emulation helper.
    teacher = _load_teacher_module("teacher_projection", args.source_root / "utils/graphics_utils.py")
    colmap = _load_teacher_module("teacher_colmap", args.source_root / "scene/colmap_loader.py")
    sparse = args.scene_root / "fastRecon/dense/sparse/0"
    extrinsics = {item.name: item for item in colmap.read_extrinsics_text(sparse / "images.txt").values()}
    intrinsics = colmap.read_intrinsics_text(sparse / "cameras.txt")
    import diff_gaussian_rasterization as baseline
    view_matrices, full_matrices, fovs, camera_errors = [], [], [], []
    for (name, raw), camera in zip(original, cameras):
        extrinsic = extrinsics[name]
        intrinsic = intrinsics[extrinsic.camera_id]
        fx = intrinsic.params[0]
        fy = intrinsic.params[1] if intrinsic.model == "PINHOLE" else fx
        fovx = teacher.focal2fov(fx, intrinsic.width)
        fovy = teacher.focal2fov(fy, intrinsic.height)
        # Match readColmapCameras: only PINHOLE forwards a principal point.
        cx = float(intrinsic.params[2]) if shifted and len(intrinsic.params) > 3 else None
        cy = float(intrinsic.params[3]) if shifted and len(intrinsic.params) > 3 else None
        projection = teacher.getProjectionMatrix(.01, 100., fovx, fovy,
            w=camera.width, h=camera.height, cx=cx, cy=cy).T.contiguous().cuda()
        native_view = teacher.getWorld2View2(colmap.qvec2rotmat(extrinsic.qvec).T, extrinsic.tvec)
        view = torch.from_numpy(native_view).T.contiguous().cuda()
        full = view.unsqueeze(0).bmm(projection.unsqueeze(0)).squeeze(0)
        local_view, local_full, _, _ = native_camera_matrices(camera, principal_point_shift=shifted)
        camera_errors.append({"view_max_abs": float((view.cpu().T-local_view).abs().max()),
                              "full_projection_max_abs": float((full.cpu().T-local_full).abs().max())})
        view_matrices.append(view)
        full_matrices.append(full)
        fovs.append((math.tan(fovx*.5), math.tan(fovy*.5)))
    started = time.monotonic()
    rays = rasterize_native_gaussians(xyz, covariance, opacity, cameras, pixels,
        principal_point_shift=shifted,
        world_to_clip=([matrix.cpu().T.contiguous() for matrix in full_matrices]
                       if args.use_native_projection_matrix else None))
    cpu_seconds = time.monotonic()-started
    xyz_cuda, opacity_cuda = xyz.cuda(), opacity[:, None].cuda()
    packed = torch.stack((covariance[:, 0, 0], covariance[:, 0, 1], covariance[:, 0, 2],
                          covariance[:, 1, 1], covariance[:, 1, 2], covariance[:, 2, 2]), -1).cuda()
    # GaussianModel's default renderer activates saved scale/rotation/opacity
    # tensors on CUDA, then computeCov3D runs inside the rasterizer. Test that
    # real path as well as identical packed input to isolate any disagreement.
    from plyfile import PlyData
    vertex = PlyData.read(str(geometry))["vertex"]
    raw_scales = torch.from_numpy(np.column_stack([vertex[f"scale_{i}"] for i in range(3)]).astype(np.float32)).cuda()
    raw_rotations = torch.from_numpy(np.column_stack([vertex[f"rot_{i}"] for i in range(4)]).astype(np.float32)).cuda()
    native_opacity = torch.from_numpy(np.asarray(vertex["opacity"], dtype=np.float32).copy()).cuda().sigmoid()[:, None]
    branches = {"packed_covariance": {"cov3D_precomp": packed, "opacities": opacity_cuda},
                "native_scale_rotation": {"scales": raw_scales.exp(),
                    "rotations": torch.nn.functional.normalize(raw_rotations, dim=1),
                    "opacities": native_opacity}}
    colors = {"ones": torch.ones(len(xyz), 3), "zeros": torch.zeros(len(xyz), 3),
              "random_rgb": torch.rand((len(xyz), 3), generator=generator)}
    expected = {key: project_memberships(rays, value) for key, value in colors.items()}
    expected["zeros"] += rays.residual[:, None]
    results, offset = [], 0
    with torch.no_grad():
        for i, (camera, coordinates, (name, _)) in enumerate(zip(cameras, pixels, original)):
            row = {"view": name, "pixels": len(coordinates), "width": camera.width, "height": camera.height,
                   "camera": camera_errors[i], "checks": {}}
            for key, value in colors.items():
                background = torch.ones(3, device="cuda") if key == "zeros" else torch.zeros(3, device="cuda")
                raster_settings = baseline.GaussianRasterizationSettings(
                    image_height=camera.height, image_width=camera.width,
                    tanfovx=fovs[i][0], tanfovy=fovs[i][1], bg=background,
                    scale_modifier=1., viewmatrix=view_matrices[i], projmatrix=full_matrices[i],
                    sh_degree=0, campos=view_matrices[i].inverse()[3, :3], prefiltered=False, debug=False)
                for branch, parameters in branches.items():
                    output, radii = baseline.GaussianRasterizer(raster_settings=raster_settings)(
                        means3D=xyz_cuda, means2D=torch.zeros_like(xyz_cuda),
                        colors_precomp=value.cuda(), **parameters)
                    rendered = output[:, coordinates[:, 1].cuda(), coordinates[:, 0].cuda()].T.cpu()
                    row["checks"][branch+"/"+key] = _errors(rendered, expected[key][offset:offset+len(coordinates)],
                                                         args.absolute_tolerance, coordinates)
            results.append(row)
            offset += len(coordinates)
    camera_ok = all(item["full_projection_max_abs"] <= 2e-6 and item["view_max_abs"] <= 2e-6 for item in camera_errors)
    passed = camera_ok and all(check["above_tolerance"] == 0 for row in results for check in row["checks"].values())
    report = {"status": "numerical_agreement" if passed else "numerical_mismatch",
        "claim": "CPU emulation compared with the unchanged native renderer; not bitwise equivalence",
        "scene": args.scene_root.name, "geometry": str(geometry), "gaussians": len(xyz),
        "native_module": str(baseline.__file__), "torch": torch.__version__,
        "principal_point_shift": shifted, "resolution": settings["resolution"],
        "projection_matrix_source": "native_gpu_diagnostic" if args.use_native_projection_matrix else "cpu_adapter",
        "opacity_activation_max_abs": float((native_opacity-opacity_cuda).abs().max()),
        "absolute_tolerance": args.absolute_tolerance, "contributors": len(rays.weight),
        "cpu_seconds": cpu_seconds, "views": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
