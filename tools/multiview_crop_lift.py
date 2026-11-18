"""Lift the same object from several cropped views and take the union.

The single-view probe showed the masks do cover the missed objects (69% of them)
but the lift takes only 20-30% of the object's Gaussians, because a Gaussian that
is hidden in the one view owns no pixels there and is dropped. Union over several
views is the direct fix; this tool measures whether it actually reaches the object.

    python tools/multiview_crop_lift.py --coverage mask-coverage.json \
        --saga-root <scannet-saga> --gt <b0>/gt \
        --sam-checkpoint /root/autodl-tmp/models/sam_vit_h_4b8939.pth \
        --output multiview-lift.json --views 3
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from category_priors.crop_geometry import square_crop  # noqa: E402
from category_priors.evaluator import load_ground_truth_npz  # noqa: E402
from postprocess import _load_cameras  # noqa: E402
from scene.gaussian_model import GaussianModel  # noqa: E402
from tail_recovery import build_args, load_priors, project, render_map  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--coverage", type=Path, required=True)
    parser.add_argument("--saga-root", type=Path, required=True)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--sam-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--views", type=int, default=3)
    parser.add_argument("--points-per-side", type=int, default=24)
    parser.add_argument("--prompt-mode", choices=("grid", "fps", "both"), default="grid")
    parser.add_argument("--prompts", type=int, default=8)
    parser.add_argument("--criterion", choices=("union", "intersect"), default="union")
    parser.add_argument("--mask-choice", choices=("maxcov", "tight", "prior"), default="maxcov")
    parser.add_argument("--priors", type=Path, default=None)
    parser.add_argument("--radius-scale", type=float, default=1.0)
    parser.add_argument("--membership", choices=("ownership", "projection"), default="ownership")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--single", type=Path, default=None, help="crop-probe.json for the single-view baseline")
    args = parser.parse_args()

    from scipy.spatial import cKDTree
    from segment_anything import SamAutomaticMaskGenerator, SamPredictor, sam_model_registry

    from fps_prompt import region_prompts

    priors = load_priors(args.priors) if args.priors else {}
    coverage = json.loads(args.coverage.read_text(encoding="utf-8"))
    single = {}
    if args.single and args.single.is_file():
        probe = json.loads(args.single.read_text(encoding="utf-8"))
        single = {(row["scene"], row["instance"]): row.get("lift_iou", 0.0)
                  for row in probe.get("rows", [])}
    rows = coverage["rows"]
    if args.limit:
        rows = rows[: args.limit]
    by_scene = OrderedDict()
    for row in rows:
        by_scene.setdefault(row["scene"], []).append(row)

    sam = sam_model_registry["vit_h"](checkpoint=str(args.sam_checkpoint)).to("cuda")
    generator = SamAutomaticMaskGenerator(
        sam, points_per_side=args.points_per_side, pred_iou_thresh=0.7,
        stability_score_thresh=0.85, min_mask_region_area=16)
    predictor = SamPredictor(sam) if args.prompt_mode in ("fps", "both") else None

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

        cache: OrderedDict = OrderedDict()

        def get_map(camera):
            if camera.image_name in cache:
                cache.move_to_end(camera.image_name)
                return cache[camera.image_name]
            cache[camera.image_name] = render_map(camera, gs_model, argv, background)
            while len(cache) > 3:
                cache.popitem(last=False)
            return cache[camera.image_name]

        for item in items:
            mine = np.flatnonzero(gaussian_gt == item["instance"])
            truth = set(mine.tolist())
            ranked = []
            for camera in cameras:
                x, y, front = project(camera, xyz[mine])
                ok = front & (x >= 0) & (x < camera.image_width) & (y >= 0) & (y < camera.image_height)
                if ok.mean() < 0.6 or ok.sum() < 10:
                    continue
                ranked.append((-float(np.ptp(x[ok]) * np.ptp(y[ok])), camera.image_name, camera))
            ranked.sort()
            union: set = set()
            counts: dict = {}
            seeds: list = []
            per_view = []
            for _, _, camera in ranked[: args.views]:
                contributor, usable = get_map(camera)
                visible = usable & np.isin(contributor, mine)
                if int(visible.sum()) < 20:
                    continue
                rows_ix, cols_ix = np.where(visible)
                center = (float(cols_ix.mean()), float(rows_ix.mean()))
                side = max(64.0, 2.5 * math.sqrt(float(visible.sum())))
                crop = square_crop((camera.image_height, camera.image_width), center, side)
                rgb = np.clip(camera.original_image.detach().permute(1, 2, 0).cpu().numpy() * 255.0,
                              0, 255).round().astype(np.uint8)
                crop_rgb, _ = crop.extract(rgb)
                proposals = []
                if args.prompt_mode in ("grid", "both"):
                    proposals.extend(generator.generate(crop_rgb))
                if predictor is not None:
                    inside_region = np.bincount(contributor[visible & usable], minlength=len(xyz))
                    total_region = np.bincount(contributor[usable], minlength=len(xyz))
                    prompts = region_prompts(visible, contributor, inside_region, total_region,
                                             args.prompts)
                    if len(prompts):
                        predictor.set_image(crop_rgb)
                        for point in crop.image_to_crop_points(prompts):
                            masks, scores, _ = predictor.predict(
                                point_coords=np.asarray([point]), point_labels=np.array([1]),
                                multimask_output=True)
                            for mask, score in zip(masks, scores):
                                proposals.append({"segmentation": mask, "score": float(score)})
                if not proposals:
                    continue
                options = []
                for proposal in proposals:
                    full = crop.mask_to_image(proposal["segmentation"])
                    value = float((full & visible).sum()) / float(visible.sum())
                    if value >= 0.5:
                        options.append((value, int(full.sum()), full))
                if not options:
                    continue
                if args.mask_choice == "prior" and priors and item.get("class_name") in priors:
                    prior = priors[item["class_name"]]
                    total_seed = np.bincount(contributor[usable], minlength=len(xyz))
                    scored = []
                    for value, area, full in options:
                        mask_in = np.bincount(contributor[full & usable], minlength=len(xyz))
                        mask_ratio = mask_in / np.maximum(total_seed, 1)
                        candidate = np.flatnonzero((mask_in >= 1) & (mask_ratio >= 0.5))
                        if len(candidate) < 3:
                            continue
                        spread = candidate if len(candidate) < 4000 else candidate[:: max(len(candidate) // 4000, 1)]
                        extent = xyz[spread].max(0) - xyz[spread].min(0)
                        diagonal = float(np.linalg.norm(extent))
                        if diagonal <= 1e-4:
                            continue
                        expected = float(np.linalg.norm(np.exp(prior["mean"])))
                        z = abs(math.log(diagonal) - math.log(expected)) / max(float(prior["std"].mean()), 1e-3)
                        scored.append((z, value, full))
                    if not scored:
                        continue
                    scored.sort(key=lambda entry: entry[0])
                    best = (scored[0][1], scored[0][2])
                elif args.mask_choice == "tight":
                    options.sort(key=lambda entry: entry[1])
                    best = (options[0][0], options[0][2])
                else:
                    options.sort(key=lambda entry: -entry[0])
                    best = (options[0][0], options[0][2])
                inside_seed = np.bincount(contributor[best[1] & usable], minlength=len(xyz))
                total_seed = np.bincount(contributor[usable], minlength=len(xyz))
                ratio_seed = inside_seed / np.maximum(total_seed, 1)
                seeds.extend(np.flatnonzero((inside_seed >= 1) & (ratio_seed >= 0.5)).tolist())
                if args.membership == "projection":
                    gx, gy, gfront = project(camera, xyz)
                    ok = (gfront & (gx >= 0) & (gx < camera.image_width)
                          & (gy >= 0) & (gy < camera.image_height))
                    members = np.flatnonzero(ok & best[1][np.clip(gy.astype(int), 0, camera.image_height - 1),
                                                          np.clip(gx.astype(int), 0, camera.image_width - 1)])
                else:
                    inside = np.bincount(contributor[best[1] & usable], minlength=len(xyz))
                    total = np.bincount(contributor[usable], minlength=len(xyz))
                    ratio = inside / np.maximum(total, 1)
                    members = np.flatnonzero((inside >= 1) & (ratio >= 0.5))
                for member in members.tolist():
                    counts[member] = counts.get(member, 0) + 1
                per_view.append({"view": camera.image_name, "coverage": round(float(best[0]), 3),
                                 "members": int(len(members))})
            union = set(counts)
            if args.criterion == "intersect":
                union = {key for key, value in counts.items() if value >= 2}
            if not union:
                results.append({**item, "status": "no_members", "views_used": len(per_view),
                                "single_iou": item.get("lift_iou", 0.0), "union_iou": 0.0,
                                "union_members": 0})
                continue
            if priors and item.get("class_name") in priors:
                limit = priors[item["class_name"]]["radius_m"] * args.radius_scale
                if union:
                    index = np.fromiter(sorted(union), dtype=np.int64)
                    if seeds:
                        center = np.median(xyz[np.asarray(sorted(set(seeds)), dtype=np.int64)], axis=0)
                    else:
                        center = np.median(xyz[index], axis=0)
                    keep = np.linalg.norm(xyz[index] - center, axis=1) <= limit
                    union = set(index[keep].tolist())
            inter = len(union & truth)
            union_iou = inter / max(len(union | truth), 1)
            union_members = len(union)
            single_iou = single.get((item["scene"], item["instance"]), 0.0)
            results.append({**item, "status": "lifted", "views_used": len(per_view),
                            "single_iou": round(float(single_iou), 3),
                            "union_iou": round(float(union_iou), 3),
                            "union_members": union_members,
                            "per_view": per_view})
        print(f"{scene}: {len(items)} instances done", flush=True)

    lifted = [row for row in results if row["status"] == "lifted"]
    payload = {"views": args.views, "targets": len(results), "lifted": len(lifted),
               "union_hit25": sum(1 for row in lifted if row["union_iou"] >= 0.25),
               "single_hit25": sum(1 for row in lifted if row["single_iou"] >= 0.25),
               "median_union": float(np.median([row["union_iou"] for row in lifted])) if lifted else 0.0,
               "median_single": float(np.median([row["single_iou"] for row in lifted])) if lifted else 0.0,
               "rows": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ("targets", "lifted", "union_hit25",
                                              "single_hit25", "median_union",
                                              "median_single")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
