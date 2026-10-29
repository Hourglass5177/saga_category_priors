"""Ask SAM-V to segment the long-tail objects and score it against visible GT.

SAM-V (Gong et al., 2026) is the strongest published answer to "one instance,
consistent masks across views". The teacher's question is whether it actually
helps the small objects this project cares about, so this probe feeds it the same
scenarios the rest of the pipeline uses: a point prompt taken from the object's
most-contributed pixel in one frame, then per-frame masks compared with the
camera-visible ground truth (pixels whose max contributor belongs to the GT
instance).

Run it with the SAM-V virtualenv, which shares this environment's site-packages::

    PYTHONPATH=<saga>/<samv>/submodules/sam-hq:<samv>/submodules/vggt \
    <samv>/venv/bin/python tools/run_samv_probe.py --coverage mask-coverage.json \
        --saga-root ... --gt ... --samv-root /root/autodl-tmp/samv/SAM-V \
        --sam-v-ckpt /root/autodl-tmp/samv/ckpt/sam_v_stage2.pth \
        --output samv-probe.json --frames 8
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from category_priors.evaluator import load_ground_truth_npz  # noqa: E402
from postprocess import _load_cameras  # noqa: E402
from scene.gaussian_model import GaussianModel  # noqa: E402
from category_priors.crop_geometry import prior_side, square_crop  # noqa: E402
from tail_recovery import build_args, load_priors, project, render_map  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--coverage", type=Path, required=True)
    parser.add_argument("--saga-root", type=Path, required=True)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--samv-root", type=Path, required=True)
    parser.add_argument("--sam-v-ckpt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--amp", default="fp16")
    parser.add_argument("--prompts", type=int, default=1, help="number of point prompts in the first frame")
    parser.add_argument("--crop-mode", choices=("none", "prior"), default="none", help="feed class-scale crops instead of full frames")
    parser.add_argument("--crop-scale", type=float, default=2.0)
    parser.add_argument("--priors", type=Path, default=None)
    parser.add_argument("--lift", action="store_true", help="also lift masks to 3D and score against the GT Gaussians")
    parser.add_argument("--dump-masks", type=Path, default=None, help="write per-instance masks for offline membership experiments")
    args = parser.parse_args()

    from scipy.spatial import cKDTree

    sys.path.insert(0, str(args.samv_root))
    sys.path.insert(0, str(args.samv_root / "submodules/sam-hq"))
    sys.path.insert(0, str(args.samv_root / "submodules/vggt"))
    from benchmarks.compare_baseline_sam2 import (  # noqa: E402
        TARGET_SIZE, infer_samvggt, load_samvggt_checkpoint)
    from demos.web.inference import build_sample_from_image_arrays  # noqa: E402
    from model.sam_vggt_model import build_sam_vggt  # noqa: E402

    device = torch.device("cuda")
    model = build_sam_vggt(
        device=str(device), sam_model_type="vit_h",
        sam_checkpoint=str(args.samv_root / "submodules/sam-hq/checkpoints/sam_vit_h_4b8939.pth"),
        vggt_checkpoint=str(args.samv_root / "submodules/vggt/checkpoints/model.pt"))
    load_samvggt_checkpoint(model, str(args.sam_v_ckpt), device)
    model.eval()

    priors = load_priors(args.priors) if args.priors else {}
    coverage = json.loads(args.coverage.read_text(encoding="utf-8"))
    rows = coverage["rows"]
    if args.limit:
        rows = rows[: args.limit]
    by_scene = {}
    for row in rows:
        by_scene.setdefault(row["scene"], []).append(row)

    results = []
    for scene, items in by_scene.items():
        scene_root = args.saga_root / scene
        argv = build_args(scene_root)
        cameras = _load_cameras(argv)
        gs_model = GaussianModel(0)
        gs_model.load_ply(str(scene_root / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply"))
        for value in vars(gs_model).values():
            if isinstance(value, torch.Tensor) and value.is_leaf:
                value.requires_grad_(False)
        background = torch.zeros(3, dtype=torch.float32, device="cuda")
        xyz = gs_model.get_xyz.detach().cpu().numpy()
        coords, ground = load_ground_truth_npz(args.gt / f"{scene}.npz", scene)
        distance, nearest = cKDTree(coords).query(xyz, k=1, distance_upper_bound=0.05, workers=-1)
        mapped = np.isfinite(distance)
        gaussian_gt = np.zeros(len(xyz), dtype=np.int64)
        gaussian_gt[mapped] = ground.instance[nearest[mapped]]

        for item in items:
            mine = np.flatnonzero(gaussian_gt == item["instance"])
            if len(mine) < 5:
                results.append({**item, "status": "no_gaussians"})
                continue
            scored = []
            for camera in cameras:
                x, y, front = project(camera, xyz[mine])
                ok = front & (x >= 0) & (x < camera.image_width) & (y >= 0) & (y < camera.image_height)
                if ok.mean() < 0.6 or ok.sum() < 10:
                    continue
                scored.append((-float(ok.sum()), camera.image_name, camera))
            scored.sort()
            chosen, visible_maps = [], []
            for _, _, camera in scored:
                contributor, usable = render_map(camera, gs_model, argv, background)
                visible = usable & np.isin(contributor, mine)
                if int(visible.sum()) < 30:
                    continue
                chosen.append(camera)
                visible_maps.append(visible)
                if len(chosen) >= args.frames:
                    break
            if len(chosen) < 2:
                results.append({**item, "status": "not_visible"})
                continue
            arrays, stems, sizes, transforms = [], [], [], []
            for camera in chosen:
                rgb = np.clip(camera.original_image.detach().permute(1, 2, 0).cpu().numpy() * 255.0,
                              0, 255).round().astype(np.uint8)
                prior = priors.get(item["class_name"], {}) if priors else {}
                if args.crop_mode == "prior" and prior:
                    shot_x, shot_y, shot_front = project(camera, xyz[mine])
                    shot_ok = (shot_front & (shot_x >= 0) & (shot_x < camera.image_width)
                               & (shot_y >= 0) & (shot_y < camera.image_height))
                    if not shot_ok.any():
                        arrays.append(rgb)
                        transforms.append(None)
                        stems.append(camera.image_name)
                        sizes.append((camera.image_height, camera.image_width))
                        continue
                    centre = (float(np.median(shot_x[shot_ok])), float(np.median(shot_y[shot_ok])))
                    matrix = camera.world_view_transform.detach().cpu().numpy()
                    depth = float(np.median(np.abs(
                        (np.concatenate((xyz[mine], np.ones((len(mine), 1))), axis=1) @ matrix)[:, 2])))
                    focal = camera.image_width / (2 * np.tan(camera.FoVx / 2))
                    diagonal = float(np.linalg.norm(np.exp(prior["mean"])))
                    side = prior_side(focal, diagonal, max(depth, 1e-3)) * args.crop_scale
                    crop = square_crop((camera.image_height, camera.image_width), centre, side)
                    crop_rgb, _ = crop.extract(rgb)
                    arrays.append(crop_rgb)
                    transforms.append(crop)
                else:
                    arrays.append(rgb)
                    transforms.append(None)
                stems.append(camera.image_name)
                sizes.append((camera.image_height, camera.image_width))
            contributor, _ = render_map(chosen[0], gs_model, argv, background)
            inside = np.bincount(contributor[visible_maps[0]], minlength=len(xyz))
            if args.prompts > 1:
                # The teacher's correction: one peak-contribution point can land on
                # the child object; spread the prompts over the region instead.
                from fps_prompt import region_prompts
                region = visible_maps[0]
                points = region_prompts(region, contributor, inside,
                                        np.bincount(contributor[contributor >= 0], minlength=len(xyz)),
                                        args.prompts)
                if transforms[0] is not None and len(points):
                    points = transforms[0].image_to_crop_points(points)
                prompts = [{"frame_index": 0, "x": float(px), "y": float(py), "label": 1}
                           for px, py in points]
            else:
                point_index = int(np.argmax(np.where(np.isin(contributor, mine), inside[contributor], 0)))
                ys, xs = np.divmod(point_index, chosen[0].image_width)
                if transforms[0] is not None:
                    prompt_point = transforms[0].image_to_crop_points([[xs, ys]])[0]
                else:
                    prompt_point = (float(xs), float(ys))
                prompts = [{"frame_index": 0, "x": float(prompt_point[0]),
                            "y": float(prompt_point[1]), "label": 1}]
            sample = build_sample_from_image_arrays(stems, arrays, prompts)
            try:
                prediction = infer_samvggt(model, sample, device=device, amp_dtype=args.amp)
            except RuntimeError as error:
                results.append({**item, "status": "inference_error", "error": str(error)[:200]})
                continue
            masks = prediction["pred_binary"]
            resized_masks = []
            per_frame = []
            lifted: set = set()
            for index, visible in enumerate(visible_maps):
                mask = masks[index]
                transform = transforms[index]
                if transform is not None:
                    size = (transform.height, transform.width)
                else:
                    size = visible.shape
                resized = F.interpolate(torch.from_numpy(mask[None, None].astype(np.float32)),
                                        size=size, mode="nearest")[0, 0].numpy() > 0.5
                if transform is not None:
                    resized = transform.mask_to_image(resized)
                intersection = float((resized & visible).sum())
                union = float((resized | visible).sum())
                resized_masks.append(resized)
                per_frame.append({"frame": stems[index],
                                  "iou": round(intersection / max(union, 1.0), 4),
                                  "visible": int(visible.sum()),
                                  "mask": int(resized.sum())})
                if args.lift:
                    contributor, usable = render_map(chosen[index], gs_model, argv, background)
                    inside = np.bincount(contributor[resized & usable], minlength=len(xyz))
                    total = np.bincount(contributor[usable], minlength=len(xyz))
                    ratio = inside / np.maximum(total, 1)
                    members = np.flatnonzero((inside >= 1) & (ratio >= 0.5))
                    lifted.update(int(v) for v in members)
            best = max(frame["iou"] for frame in per_frame)
            lift_iou = None
            if args.lift and lifted:
                union_members = lifted | set(mine.tolist())
                lift_iou = round(len(lifted & set(mine.tolist())) / max(len(union_members), 1), 4)
            if args.dump_masks is not None:
                args.dump_masks.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    args.dump_masks / f"{scene}__{item['instance']}.npz",
                    frames=np.asarray(stems), masks=np.asarray(resized_masks, dtype=bool))
            results.append({**item, "status": "ok", "frames": len(chosen),
                            "best_iou": round(best, 4),
                            "lift_iou": lift_iou,
                            "lift_members": len(lifted),
                            "mean_iou": round(float(np.mean([f["iou"] for f in per_frame])), 4),
                            "per_frame": per_frame})
        print(f"{scene}: {len(items)} instances", flush=True)

    usable = [row for row in results if row.get("status") == "ok"]
    payload = {"targets": len(results), "ok": len(usable),
               "median_best": float(np.median([row["best_iou"] for row in usable])) if usable else 0.0,
               "hit50": sum(1 for row in usable if row["best_iou"] >= 0.5),
               "hit25": sum(1 for row in usable if row["best_iou"] >= 0.25),
               "lift_rows": [row for row in usable if row.get("lift_iou") is not None],
               "rows": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ("targets", "ok", "median_best", "hit25", "hit50")},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
