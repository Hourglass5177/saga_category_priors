"""Would a crop-scaled SAM segmentation cover the objects the detector missed?

The coverage check showed 20 of 28 low-support SAGA20 instances have no detector
mask over half of their visible pixels. This probe asks the follow-up question:
if the observation is enlarged to the object's own scale and SAM is allowed to
propose masks on its own (automatic mask generator, no detector box), does any
proposal cover the object?

    python tools/crop_mask_probe.py --coverage mask-coverage.json \
        --saga-root <scannet-saga> --gt <b0>/gt \
        --sam-checkpoint /root/autodl-tmp/models/sam_vit_h_4b8939.pth \
        --output crop-probe.json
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
from scene.gaussian_model import GaussianModel  # noqa: E402
from tail_recovery import build_args, project, render_map  # noqa: E402
from postprocess import _load_cameras  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--coverage", type=Path, required=True)
    parser.add_argument("--saga-root", type=Path, required=True)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--sam-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scenes", type=Path, default=None)
    parser.add_argument("--points-per-side", type=int, default=16)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--include-covered", action="store_true")
    args = parser.parse_args()

    from scipy.spatial import cKDTree
    from segment_anything import SamAutomaticMaskGenerator, sam_model_registry

    coverage = json.loads(args.coverage.read_text(encoding="utf-8"))
    rows = coverage["rows"] if args.include_covered else [row for row in coverage["rows"] if not row["covered"]]
    if args.limit:
        rows = rows[: args.limit]
    by_scene = OrderedDict()
    for row in rows:
        by_scene.setdefault(row["scene"], []).append(row)
    print(f"{len(rows)} uncovered instances in {len(by_scene)} scenes")

    sam = sam_model_registry["vit_h"](checkpoint=str(args.sam_checkpoint)).to("cuda")
    generator = SamAutomaticMaskGenerator(
        sam, points_per_side=args.points_per_side, pred_iou_thresh=0.7,
        stability_score_thresh=0.85, min_mask_region_area=16)

    results = []
    for index, (scene, items) in enumerate(by_scene.items(), 1):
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
            if not len(mine):
                results.append({**item, "status": "no_gaussians", "coverage_after": 0.0})
                continue
            best = None
            for camera in cameras:
                x, y, front = project(camera, xyz[mine])
                ok = front & (x >= 0) & (x < camera.image_width) & (y >= 0) & (y < camera.image_height)
                if ok.mean() < 0.6 or ok.sum() < 10:
                    continue
                area = float(np.ptp(x[ok]) * np.ptp(y[ok]))
                if best is None or area > best[0]:
                    best = (area, camera, x[ok], y[ok])
            if best is None:
                results.append({**item, "status": "not_visible", "coverage_after": 0.0})
                continue
            _, camera, px, py = best
            contributor, usable = get_map(camera)
            visible = usable & np.isin(contributor, mine)
            if int(visible.sum()) < 20:
                results.append({**item, "status": "not_visible", "coverage_after": 0.0})
                continue
            rows_ix, cols_ix = np.where(visible)
            center = (float(cols_ix.mean()), float(rows_ix.mean()))
            side = max(64.0, 2.5 * math.sqrt(float(visible.sum())))
            crop = square_crop((camera.image_height, camera.image_width), center, side)
            rgb = np.clip(camera.original_image.detach().permute(1, 2, 0).cpu().numpy() * 255.0,
                          0, 255).round().astype(np.uint8)
            crop_rgb, _ = crop.extract(rgb)
            proposals = generator.generate(crop_rgb)
            best_after, best_lift, best_members = 0.0, 0.0, None
            for proposal in proposals:
                full = crop.mask_to_image(proposal["segmentation"])
                coverage_value = float((full & visible).sum()) / float(visible.sum())
                if coverage_value <= best_after:
                    continue
                inside = np.bincount(contributor[full & usable], minlength=len(xyz))
                total = np.bincount(contributor[usable], minlength=len(xyz))
                ratio = inside / np.maximum(total, 1)
                members = np.flatnonzero((inside >= 1) & (ratio >= 0.5))
                if len(members) < 3:
                    continue
                truth = np.flatnonzero(gaussian_gt == item["instance"])
                iou = np.intersect1d(members, truth).size / max(
                    np.union1d(members, truth).size, 1)
                best_after, best_lift, best_members = coverage_value, iou, int(len(members))
            results.append({**item, "status": "probed", "crop_side": int(crop.width),
                            "proposals": len(proposals),
                            "coverage_before": item["best_coverage"],
                            "coverage_after": round(best_after, 3),
                            "lift_iou": round(float(best_lift), 3),
                            "lift_members": best_members})
        print(f"[{index}/{len(by_scene)}] {scene}: {len(items)}", flush=True)

    probed = [row for row in results if row["status"] == "probed"]
    fixed = [row for row in probed if row["coverage_after"] >= 0.5]
    payload = {"targets": len(results), "probed": len(probed),
               "not_visible": sum(1 for row in results if row["status"] == "not_visible"),
               "covered_after": len(fixed),
               "repair_rate": round(len(fixed) / len(probed), 4) if probed else 0.0,
               "median_before": float(np.median([r["coverage_before"] for r in probed])) if probed else 0.0,
               "median_after": float(np.median([r["coverage_after"] for r in probed])) if probed else 0.0,
               "lift_hit25": sum(1 for r in probed if r.get("lift_iou", 0.0) >= 0.25),
               "median_lift": float(np.median([r.get("lift_iou", 0.0) for r in probed])) if probed else 0.0,
               "rows": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ("targets", "probed", "not_visible",
                                              "covered_after", "repair_rate",
                                              "median_before", "median_after")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
