"""Audit the per-instance ground truth before trusting any long-tail number.

Two visual checks showed the 5 cm "Gaussian -> nearest vertex" mapping can hand a
tiny instance a large piece of wall (scene0648_01 lamp) or almost no pixels at all
(scene0643_00 table: 38 visible pixels in a frame). Any IoU computed against such
a region says more about the mapping than about the segmenter, so this tool scores
each instance on plausibility and reports which ones are safe to use.

Per instance it records: visible pixels per frame, the 3-D extent of the mapped
Gaussians against the class's metric prior, and the best overlap with the dumped
SAM-V masks.

    python tools/audit_instance_gt.py --coverage mask-coverage.json \
        --masks /root/autodl-tmp/outputs/samv/masks --saga-root ... --gt ... \
        --priors configs/baseline/metric-priors-train.json --output gt-audit.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from category_priors.evaluator import load_ground_truth_npz  # noqa: E402
from postprocess import _load_cameras  # noqa: E402
from scene.gaussian_model import GaussianModel  # noqa: E402
from tail_recovery import build_args, load_priors, render_map  # noqa: E402
from category_priors.instance_gt import dilate_like, largest_component  # noqa: E402

MIN_VISIBLE = 200
EXTENT_RATIO_HI = 3.0
EXTENT_RATIO_LO = 0.33


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--coverage", type=Path, required=True)
    parser.add_argument("--masks", type=Path, required=True)
    parser.add_argument("--saga-root", type=Path, required=True)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--priors", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--connectivity", action="store_true", help="keep only the largest 3-D component of each instance")
    parser.add_argument("--tolerance", type=int, default=0, help="dilate the visible ground truth by this many pixels")
    args = parser.parse_args()

    from scipy.spatial import cKDTree

    priors = load_priors(args.priors)
    coverage = json.loads(args.coverage.read_text(encoding="utf-8"))
    by_scene = {}
    for row in coverage["rows"]:
        by_scene.setdefault(row["scene"], []).append(row)

    results = []
    for scene, items in by_scene.items():
        scene_root = args.saga_root / scene
        argv = build_args(scene_root)
        cameras = {camera.image_name: camera for camera in _load_cameras(argv)}
        gs_model = GaussianModel(0)
        gs_model.load_ply(str(scene_root / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply"))
        for value in vars(gs_model).values():
            if isinstance(value, torch.Tensor) and value.is_leaf:
                value.requires_grad_(False)
        background = torch.zeros(3, dtype=torch.float32, device="cuda")
        xyz = gs_model.get_xyz.detach().cpu().numpy()
        coords, ground = load_ground_truth_npz(args.gt / f"{scene}.npz", scene)
        vertex_tree = cKDTree(coords)
        distance, nearest = vertex_tree.query(xyz, k=1, distance_upper_bound=0.05, workers=-1)
        mapped = np.isfinite(distance)
        gaussian_gt = np.zeros(len(xyz), dtype=np.int64)
        gaussian_gt[mapped] = ground.instance[nearest[mapped]]

        for item in items:
            mine = np.flatnonzero(gaussian_gt == item["instance"])
            entry = {"scene": scene, "instance": item["instance"],
                     "class_name": item["class_name"], "support": item["support"],
                     "gaussians": int(len(mine)), "flags": []}
            if len(mine) < 5:
                entry["flags"].append("no_gaussians")
                results.append(entry)
                continue
            if args.connectivity and len(mine) >= 5:
                keep = largest_component(xyz[mine])
                fraction = float(len(keep)) / len(mine)
                entry["component_fraction"] = round(fraction, 3)
                # Only trim when the object is clearly the dominant blob; a small
                # "largest" component usually means the visible part is the smaller
                # one, and trimming then erases the instance entirely.
                if fraction >= 0.5:
                    mine = mine[keep]
                else:
                    entry["flags"].append("component_below_half")
            entry["gaussians_kept"] = int(len(mine))
            span = xyz[mine].max(0) - xyz[mine].min(0)
            extent = float(np.linalg.norm(span))
            entry["extent_m"] = round(extent, 3)
            prior = priors.get(item["class_name"], {})
            if prior:
                expected = float(np.linalg.norm(np.exp(prior["mean"])))
                ratio = extent / max(expected, 1e-4)
                entry["extent_ratio"] = round(ratio, 2)
                if ratio > EXTENT_RATIO_HI:
                    entry["flags"].append("extent_too_large")
                if ratio < EXTENT_RATIO_LO:
                    entry["flags"].append("extent_too_small")

            mask_path = args.masks / f"{scene}__{item['instance']}.npz"
            visible_counts, best_iou, ratios = [], 0.0, []
            if mask_path.is_file():
                payload = np.load(mask_path, allow_pickle=True)
                for name, mask in zip([str(n) for n in payload["frames"]], payload["masks"]):
                    camera = cameras.get(name)
                    if camera is None:
                        continue
                    contributor, usable = render_map(camera, gs_model, argv, background)
                    visible = usable & np.isin(contributor, mine)
                    if args.tolerance:
                        visible = dilate_like(visible, args.tolerance)
                    count = int(visible.sum())
                    visible_counts.append(count)
                    if count:
                        iou = float((mask & visible).sum()) / float((mask | visible).sum())
                        best_iou = max(best_iou, iou)
                        ratios.append(float(mask.sum()) / float(count))
            entry["visible_p10"] = int(np.percentile(visible_counts, 10)) if visible_counts else 0
            entry["visible_median"] = int(np.median(visible_counts)) if visible_counts else 0
            entry["visible_p90"] = int(np.percentile(visible_counts, 90)) if visible_counts else 0
            entry["visible_max"] = int(max(visible_counts)) if visible_counts else 0
            entry["coverage_frames"] = sum(1 for count in visible_counts if count >= MIN_VISIBLE)
            entry["mask_visible_ratio"] = round(float(np.median(ratios)), 2) if ratios else None
            entry["best_mask_iou"] = round(best_iou, 3)
            if entry["visible_median"] < MIN_VISIBLE:
                entry["flags"].append("too_few_visible_pixels")
            if entry["coverage_frames"] < 3:
                entry["flags"].append("too_few_measurable_frames")
            if entry["mask_visible_ratio"] is not None and entry["mask_visible_ratio"] > 5.0:
                entry["flags"].append("mask_far_larger_than_gt")
            entry["trusted"] = not entry["flags"]
            entry["measurable"] = entry["coverage_frames"] >= 3 and entry["visible_median"] >= MIN_VISIBLE
            results.append(entry)
        print(f"{scene}: {len(items)}", flush=True)

    trusted = [row for row in results if row.get("trusted")]
    measurable = [row for row in results if row.get("measurable")]
    payload = {"targets": len(results), "trusted": len(trusted), "measurable": len(measurable),
               "by_flag": {flag: sum(1 for row in results if flag in row.get("flags", []))
                           for flag in ("no_gaussians", "too_few_visible_pixels",
                                        "too_few_measurable_frames",
                                        "mask_far_larger_than_gt",
                                        "extent_too_large", "extent_too_small")},
               "rows": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ("targets", "trusted", "measurable", "by_flag")},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
