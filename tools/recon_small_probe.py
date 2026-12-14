"""Do the small objects exist in the 3DGS reconstruction?  Reconstruction-level probe (GPU).

For every small GT object (SAGA20 class, >= ``--min-vertices`` vertices, PCA-OBB diagonal
<= 0.886 m; same definition as ``tools/small_object_funnel.py`` / ``mask_lift_probe.py``)
of a 3DGS model, without any segmentation:

    mapped_gaussians   distinct nearest Gaussians (within ``--radius``) of its GT vertices
                       (the "Gaussian count" of the funnel, so R0 reproduces 12-08 numbers)
    support_2cm        Gaussians with opacity > ``--min-opacity`` whose centre lies within
                       ``--support-radius`` of one of its GT vertices
    max_visible_px     most pixels in one view whose strongest Gaussian is one of its
                       support_2cm Gaussians (``render_with_max_contributor``)
    views_visible      views with >= ``--min-visible`` such pixels
    never_visible      max_visible_px < ``--min-visible`` (the 12-08 "42 of 123")

and per scene the Gaussian count and the mean training-view PSNR.  Cameras and images come
from ``--saga-root`` (the half-resolution scene roots), the model from ``--models`` if given
(``<models>/<scene>/point_cloud/iteration_<max>/scene_point_cloud.ply``) so that different
reconstructions are rendered at the same resolution.

    python tools/recon_small_probe.py --gt <gt> --saga-root <root> --scenes dev.json \
        --sh-degree 3 --models <v5>/recon/r1a --label r1a --output probe-r1a.json
"""
from __future__ import annotations

import json
import re
import sys
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PLY = "output_models/point_cloud/iteration_30000/scene_point_cloud.ply"


def model_ply(models: Path | None, saga_root: Path, scene: str) -> Path:
    if models is None:
        return saga_root / scene / PLY
    best, best_iter = None, -1
    for path in (models / scene / "point_cloud").glob("iteration_*/*point_cloud.ply"):
        match = re.fullmatch(r"iteration_(\d+)", path.parent.name)
        if match and int(match.group(1)) > best_iter:
            best, best_iter = path, int(match.group(1))
    if best is None:
        raise FileNotFoundError(f"no point cloud under {models / scene}")
    return best


def small_objects(coords, gt, saga20, min_vertices, small_diag, include_large=False):
    """SAGA20 GT objects with >= ``min_vertices`` vertices and PCA-OBB diagonal <= ``small_diag``
    (with ``include_large`` also the larger ones, flagged ``small: False``; small ones keep their
    order first so indices of the small-only list are unchanged)."""
    from category_priors.evaluator import obb_diagonal

    small, large = [], []
    for class_id, name in enumerate(saga20):
        class_mask = gt.semantic == class_id
        for instance in np.unique(gt.instance[class_mask]):
            if instance < 0:
                continue
            mask = class_mask & (gt.instance == instance)
            if int(mask.sum()) < min_vertices:
                continue
            is_small = obb_diagonal(coords[mask]) <= small_diag
            if not is_small and not include_large:
                continue
            (small if is_small else large).append(
                {"class": name, "gt_instance": int(instance), "vertices": mask, "small": is_small})
    return small + large


def probe_scene(scene: str, args, saga20: list[str], small_diag: float) -> dict:
    import torch
    from scipy.spatial import cKDTree

    from arguments import ModelParams, PipelineParams
    from category_priors.evaluator import load_ground_truth_npz
    from gaussian_renderer import render_with_max_contributor
    from postprocess import _load_cameras
    from scene.gaussian_model import GaussianModel

    base = args.saga_root / scene
    ply = model_ply(args.models, args.saga_root, scene)
    parser = ArgumentParser()
    model, pipe = ModelParams(parser), PipelineParams(parser)
    run_args = parser.parse_args([
        "--sh_degree", str(args.sh_degree),
        "--images_path", str(base / "fastRecon/dense/sparse/0/images"),
        "--sparse_path", str(base / "fastRecon/dense/sparse/0"),
        "--point_cloud_path", str(ply),
    ])
    gs_model = GaussianModel(args.sh_degree)
    gs_model.load_ply(str(ply))
    xyz = gs_model.get_xyz.detach().cpu().numpy()
    opacity = gs_model.get_opacity.detach().cpu().numpy().reshape(-1)
    count = len(xyz)

    coords, gt = load_ground_truth_npz(args.gt / f"{scene}.npz", scene)
    tree = cKDTree(xyz)
    distance, nearest = tree.query(coords, k=1, distance_upper_bound=args.radius, workers=-1)
    mapped = np.isfinite(distance) & (nearest < count)
    objects = small_objects(coords, gt, saga20, args.min_vertices, small_diag)
    owner = np.full(count, -1, dtype=np.int64)
    records = []
    for index, obj in enumerate(objects):
        vertices = obj["vertices"]
        gaussians = np.unique(nearest[vertices & mapped])
        near = tree.query_ball_point(coords[vertices], r=args.support_radius, workers=-1)
        support = np.unique(np.concatenate([np.asarray(n, dtype=np.int64) for n in near])) \
            if len(near) else np.zeros(0, np.int64)
        support = support[opacity[support] > args.min_opacity]
        # visibility counts the object's opaque Gaussians, not only the vertex-nearest ones:
        # in a denser model most of an object's Gaussians are nobody's nearest Gaussian
        owner[support] = index
        records.append({"scene": scene, "class": obj["class"], "gt_instance": obj["gt_instance"],
                        "vertices": int(vertices.sum()),
                        "mapped_vertex_frac": round(float(mapped[vertices].mean()), 4),
                        "mapped_gaussians": int(len(gaussians)),
                        "support_2cm": int(len(support))})

    n = len(objects)
    owner_t = torch.from_numpy(owner)
    max_visible = np.zeros(n, dtype=np.int64)
    views_visible = np.zeros(n, dtype=np.int64)
    psnr = []
    ious: list[list[float]] = [[] for _ in range(n)]
    gt_maps = None
    if args.object_masks is not None:
        data = np.load(args.object_masks / f"{scene}.npz")
        gt_maps = {name: data[name] for name in data.files
                   if name not in ("seed_xyz", "seed_id", "objects")}
    bg = torch.tensor([0, 0, 0], dtype=torch.float32, device="cuda")
    for camera in _load_cameras(run_args):
        with torch.no_grad():
            render = render_with_max_contributor(camera, gs_model, run_args, bg)
            image = render["render"].clamp(0, 1)
            mse = torch.mean((image - camera.original_image.to(image.device)) ** 2)
            psnr.append(float(-10 * torch.log10(mse.clamp_min(1e-10))))
        if n:
            contributor = render["max_contributor"].detach().cpu().long()
            valid = (contributor >= 0) & (contributor < count) & \
                (render["max_contribute"].detach().cpu() > 0)
            pixel_owner = owner_t[contributor.clamp(0, count - 1)][valid]
            visible = torch.bincount(pixel_owner[pixel_owner >= 0], minlength=n).numpy()
            max_visible = np.maximum(max_visible, visible)
            views_visible += visible >= args.min_visible
            if gt_maps is not None and camera.image_name in gt_maps:
                # render ownership: pixels whose strongest Gaussian is one of the object's
                # Gaussians, against the object's visible GT mask
                gt_map = gt_maps[camera.image_name]
                owner_map = np.full(contributor.shape, -1, dtype=np.int64)
                owner_map[valid.numpy()] = pixel_owner.numpy()
                for k in np.unique(gt_map[gt_map >= 0]):
                    target = gt_map == k
                    if int(target.sum()) < args.min_visible:
                        continue
                    pred = owner_map == k
                    union = int((pred | target).sum())
                    ious[k].append(float((pred & target).sum()) / union if union else 0.0)
        del render
    for k, record in enumerate(records):
        record["max_visible_px"] = int(max_visible[k])
        record["views_visible"] = int(views_visible[k])
        record["never_visible"] = bool(max_visible[k] < args.min_visible)
        if gt_maps is not None:
            record["own_iou_median"] = round(float(np.median(ious[k])), 4) if ious[k] else 0.0
            record["own_iou_best"] = round(float(max(ious[k])), 4) if ious[k] else 0.0
            record["gt_mask_views"] = len(ious[k])
    del gs_model
    torch.cuda.empty_cache()
    return {"records": records, "gaussians": int(count), "ply": str(ply),
            "views": len(psnr), "psnr_mean": round(float(np.mean(psnr)), 3) if psnr else None,
            "gt_vertex_mapped_frac": round(float(mapped.mean()), 4)}


def summarise(records: list[dict], per_scene: dict) -> dict:
    def stats(rows):
        if not rows:
            return {"n": 0}
        return {"n": len(rows),
                "mapped_gaussians_median": float(np.median([r["mapped_gaussians"] for r in rows])),
                "support_2cm_median": float(np.median([r["support_2cm"] for r in rows])),
                "max_visible_px_median": float(np.median([r["max_visible_px"] for r in rows])),
                "never_visible": int(sum(r["never_visible"] for r in rows)),
                **({"own_iou_median": float(np.median([r["own_iou_median"] for r in rows])),
                    "own_iou_best_median": float(np.median([r["own_iou_best"] for r in rows]))}
                   if "own_iou_median" in rows[0] else {})}

    summary = stats(records)
    summary["by_class"] = {name: stats([r for r in records if r["class"] == name])
                           for name in sorted({r["class"] for r in records})}
    summary["gaussians_total"] = int(sum(s["gaussians"] for s in per_scene.values()))
    summary["gaussians_max_scene"] = int(max((s["gaussians"] for s in per_scene.values()),
                                             default=0))
    psnrs = [s["psnr_mean"] for s in per_scene.values() if s["psnr_mean"] is not None]
    summary["psnr_mean"] = round(float(np.mean(psnrs)), 3) if psnrs else None
    return summary


def main() -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--saga-root", type=Path, required=True)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--sh-degree", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--models", type=Path, default=None,
                        help="root of 3DGS model dirs (<models>/<scene>/point_cloud/...)")
    parser.add_argument("--label", default="")
    parser.add_argument("--object-masks", type=Path, default=None,
                        help="tools/make_gt_object_masks.py output dir: add render-ownership IoU")
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--radius", type=float, default=0.05)
    parser.add_argument("--support-radius", type=float, default=0.02)
    parser.add_argument("--min-opacity", type=float, default=0.1)
    parser.add_argument("--min-vertices", type=int, default=100)
    parser.add_argument("--min-visible", type=int, default=20)
    args = parser.parse_args()

    from category_priors.evaluation_strata import load_evaluation_strata
    from category_priors.taxonomy import load_taxonomy

    saga20 = [name.lower() for name in load_taxonomy().canonical_classes]
    small_diag = load_evaluation_strata().small_diagonal_threshold_m
    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
    if args.only:
        scenes = [s for s in scenes if s in set(args.only)]
    records, per_scene = [], {}
    for scene in scenes:
        result = probe_scene(scene, args, saga20, small_diag)
        records.extend(result.pop("records"))
        per_scene[scene] = result
        print(f"{scene}: {result}", flush=True)
    payload = {"label": args.label, "summary": summarise(records, per_scene),
               "per_scene": per_scene, "records": records,
               "options": {k: str(v) for k, v in vars(args).items()}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(json.dumps(payload["summary"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
