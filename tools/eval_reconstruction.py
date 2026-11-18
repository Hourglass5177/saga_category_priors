#!/usr/bin/env python3
"""Render held-out views and measure standard reconstruction quality.

Reports PSNR/SSIM/LPIPS on the scene's test cameras plus Chamfer/F-score against
a GT mesh.  A Gaussian-to-mesh ``mapping_fraction``/support number is deliberately
not used as a quality score; it is not comparable to radiance/geometry metrics.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from arguments import ModelParams, PipelineParams  # noqa: E402
from gaussian_renderer import render  # noqa: E402
from scene import GaussianModel, Scene  # noqa: E402
from utils.image_utils import psnr  # noqa: E402
from utils.loss_utils import ssim  # noqa: E402


def _lpips_model(device: str):
    try:
        import lpips  # type: ignore
    except Exception:
        return None
    model = lpips.LPIPS(net="alex").to(device).eval()
    return model


def _chamfer(pred_xyz: np.ndarray, mesh_path: Path, threshold: float = 0.05) -> dict:
    import trimesh
    from scipy.spatial import cKDTree

    mesh = trimesh.load(str(mesh_path), force="mesh", process=False)
    if mesh.is_empty:
        raise ValueError(f"empty GT mesh: {mesh_path}")
    points, _ = trimesh.sample.sample_surface(mesh, 200_000, seed=0)
    points = np.asarray(points, dtype=np.float64)
    if len(points) == 0 or len(pred_xyz) == 0:
        return {"status": "empty"}
    pred_tree = cKDTree(pred_xyz)
    gt_tree = cKDTree(points)
    pred_to_gt, _ = gt_tree.query(pred_xyz, k=1, workers=-1)
    gt_to_pred, _ = pred_tree.query(points, k=1, workers=-1)
    precision = float(np.mean(pred_to_gt <= threshold))
    recall = float(np.mean(gt_to_pred <= threshold))
    fscore = 2 * precision * recall / max(precision + recall, 1e-12)
    return {
        "status": "ok",
        "gt_mesh": str(mesh_path),
        "gt_samples": int(len(points)),
        "threshold_m": threshold,
        "accuracy_m": float(pred_to_gt.mean()),
        "completeness_m": float(gt_to_pred.mean()),
        "chamfer_m": float(pred_to_gt.mean() + gt_to_pred.mean()),
        "precision_5cm": precision,
        "recall_5cm": recall,
        "fscore_5cm": fscore,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source-path", type=Path, required=True)
    parser.add_argument("--sparse-path", type=Path, required=True)
    parser.add_argument("--images", default="images")
    parser.add_argument("--point-cloud", type=Path, required=True)
    parser.add_argument("--gt-mesh", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-views", type=int, default=8)
    parser.add_argument("--split", choices=("test", "train"), default="test")
    parser.add_argument("--lpips", action="store_true", help="also compute LPIPS if installed")
    parser.add_argument("--chamfer-threshold", type=float, default=0.05)
    # ModelParams adds the remaining SAGA options; keep the parser path identical
    # to train_scene.py so Scene/source loading stays in one code path.
    model_parser = argparse.ArgumentParser(add_help=False)
    lp = ModelParams(model_parser)
    pp = PipelineParams(model_parser)
    args, _ = parser.parse_known_args()
    # Build a namespace with the fields ModelParams/Scene expect.
    from argparse import Namespace
    namespace = Namespace(
        sh_degree=3, feature_dim=32, semantic_feature_dim=32, init_from_3dgs_pcd=False,
        source_path=str(args.source_path.resolve()), model_path=str(args.source_path.resolve()),
        feature_model_path="", images=args.images, resolution=2, white_background=False,
        data_device="cuda", eval=True, need_features=False, need_masks=False,
        allow_principle_point_shift=False,
        images_path=str((args.source_path / args.images).resolve())
        if not Path(args.images).is_absolute() else str(Path(args.images).resolve()),
        masks_path="", labels_path="",
        semantic_masks_path="", label_features_path="", mask_scales_path="",
        point_cloud_path=str(args.point_cloud.resolve()),
        contrastive_feature_point_cloud_path="", scale_gate_path="",
        sparse_path=str(args.sparse_path.resolve()), json_path="", features_path="",
        convert_SHs_python=False, compute_cov3D_python=False, debug=False,
    )
    dataset = lp.extract(namespace)
    pipe = pp.extract(namespace)
    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians)
    cameras = scene.getTestCameras() if args.split == "test" else scene.getTrainCameras()
    if not cameras:
        raise SystemExit(f"no {args.split} cameras; cannot compute PSNR/SSIM/LPIPS")
    cameras = cameras[: args.max_views]
    background = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32, device="cuda")
    lpips_model = _lpips_model("cuda") if args.lpips else None
    rows = []
    with torch.no_grad():
        for camera in cameras:
            rendered = render(camera, gaussians, pipe, background)["render"].clamp(0, 1)
            target = camera.original_image[:3].clamp(0, 1)
            if rendered.shape != target.shape:
                raise ValueError(f"{camera.image_name}: render {rendered.shape} vs image {target.shape}")
            psnr_value = float(psnr(rendered, target).mean().item())
            ssim_value = float(ssim(rendered[None], target[None]).item())
            lpips_value = None
            if lpips_model is not None:
                lpips_value = float(lpips_model(rendered[None] * 2 - 1,
                                                target[None] * 2 - 1).item())
            rows.append({"view": camera.image_name, "psnr": psnr_value,
                         "ssim": ssim_value, "lpips": lpips_value})
            print(json.dumps(rows[-1]), flush=True)
    payload = {
        "source_path": str(args.source_path),
        "point_cloud": str(args.point_cloud),
        "split": args.split,
        "test_views": len(rows),
        "psnr_mean": float(np.mean([row["psnr"] for row in rows])),
        "ssim_mean": float(np.mean([row["ssim"] for row in rows])),
        "lpips_mean": (float(np.mean([row["lpips"] for row in rows]))
                       if lpips_model is not None else None),
        "lpips_available": lpips_model is not None,
        "per_view": rows,
        "geometry": (_chamfer(
            __import__("category_priors.evaluator", fromlist=["load_ply_xyz"]).load_ply_xyz(args.point_cloud),
            args.gt_mesh, args.chamfer_threshold,
        ) if args.gt_mesh is not None else {"status": "not_requested"}),
        "notes": ["mapping_fraction/support are not reconstruction quality metrics"],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({key: payload[key] for key in
                      ("test_views", "psnr_mean", "ssim_mean", "lpips_mean", "geometry")},
                     ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
