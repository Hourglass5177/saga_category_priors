#!/usr/bin/env python3
"""Crop/zoom SAM candidates for absorbed hosts.

For each host, crop around its projected extent, run SAM automatic mask generation
inside the crop, lift each proposal to host Gaussians, then run the existing
per-host classifier + GraphCut.  GT is used only for the fixed target/host list
and final IoU; seeds/cuts never read GT.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from tools.host_candidate_cut import (
    TARGET_CLASSES,
    cut_host,
    fit_direction,
    load_features,
    load_xyz,
    project,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--scene-root", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--sam-checkpoint", type=Path, required=True)
    parser.add_argument("--features", default="saga/contrastive_feature_point_cloud.ply")
    parser.add_argument("--max-frames", type=int, default=24)
    parser.add_argument("--points-per-side", type=int, default=16)
    parser.add_argument("--max-candidates", type=int, default=80)
    parser.add_argument("--members-dir", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from category_priors.crop_geometry import square_crop
    from category_priors.evaluator import load_ground_truth_npz
    from postprocess import _load_cameras
    from scipy.spatial import cKDTree
    from segment_anything import SamAutomaticMaskGenerator, sam_model_registry
    from tools.recovery_core import largest_component
    from tools.tail_recovery import build_args

    root = args.scene_root.resolve()
    xyz = load_xyz(root / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply")
    features = load_features(root / args.features)
    labels = np.asarray(json.loads((args.predictions / "output.json").read_text())["point_labels"], dtype=np.int64)
    coords, ground = load_ground_truth_npz(args.gt / f"{args.scene}.npz", args.scene)
    summary = json.loads((args.gt / f"{args.scene}.json").read_text())
    classes = [str(c).lower() for c in summary.get("instance_classes", [])]
    distance, nearest = cKDTree(coords).query(xyz, k=1, distance_upper_bound=0.05, workers=-1)
    mapped = np.isfinite(distance)
    truth = np.full(len(xyz), -1, dtype=np.int64)
    truth[mapped] = ground.instance[np.where(mapped, nearest, 0)[mapped]]
    cameras = _load_cameras(build_args(root))

    targets = []
    for inst in np.unique(truth):
        if inst <= 0 or inst - 1 >= len(classes) or classes[inst - 1] not in TARGET_CLASSES:
            continue
        own = np.flatnonzero(truth == inst)
        if len(own) < 20:
            continue
        values, counts = np.unique(labels[own], return_counts=True)
        host = int(values[np.argmax(counts)])
        if host < 0:
            continue
        if np.count_nonzero(labels[own] == host) / len(own) < 0.5:
            continue
        targets.append({"instance": int(inst), "class": classes[inst - 1], "host": host})
    by_host = {}
    for target in targets:
        by_host.setdefault(target["host"], []).append(target)

    sam = sam_model_registry["vit_h"](checkpoint=str(args.sam_checkpoint)).to("cuda")
    generator = SamAutomaticMaskGenerator(
        sam, points_per_side=args.points_per_side, pred_iou_thresh=0.7,
        stability_score_thresh=0.85, min_mask_region_area=16,
    )
    if args.members_dir:
        args.members_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for host, host_targets in by_host.items():
        host_points = np.flatnonzero(labels == host)
        candidates = []
        seen = []
        used = 0
        for camera in cameras:
            if used >= args.max_frames:
                break
            x, y, front = project(camera, xyz[host_points])
            ok = front & (x >= 0) & (x < camera.image_width) & (y >= 0) & (y < camera.image_height)
            if ok.sum() < 50:
                continue
            x0, x1 = float(x[ok].min()), float(x[ok].max())
            y0, y1 = float(y[ok].min()), float(y[ok].max())
            side = max(96.0, 1.2 * max(x1 - x0, y1 - y0))
            crop = square_crop((camera.image_height, camera.image_width),
                               ((x0 + x1) / 2, (y0 + y1) / 2), side)
            if crop.width < 32 or crop.height < 32:
                continue
            rgb = np.clip(camera.original_image.detach().permute(1, 2, 0).cpu().numpy() * 255.0,
                          0, 255).round().astype(np.uint8)
            crop_rgb, _ = crop.extract(rgb)
            proposals = generator.generate(crop_rgb)
            used += 1
            for proposal in proposals:
                full = crop.mask_to_image(proposal["segmentation"])
                pixels = full[y[ok].astype(int), x[ok].astype(int)]
                positive = host_points[ok][pixels]
                if len(positive) < 10:
                    continue
                if len(positive) > 0.5 * int(ok.sum()):
                    continue
                negative = host_points[ok][~pixels]
                if len(negative) < 10:
                    continue
                pset = set(int(v) for v in positive)
                duplicate = False
                for other in seen:
                    if len(pset & other) / max(len(pset), 1) >= 0.7:
                        duplicate = True
                        break
                if duplicate:
                    continue
                seen.append(pset)
                candidates.append({"frame": camera.image_name, "positive": positive,
                                   "negative": negative, "support": int(len(positive))})
                if len(candidates) >= args.max_candidates:
                    break
            if len(candidates) >= args.max_candidates:
                break
        print(f"host {host}: {used} frames, {len(candidates)} crop candidates", flush=True)
        for cand in candidates:
            model, scaler, auc = fit_direction(features, cand["positive"], cand["negative"])
            selected_host, _ = cut_host(xyz, features, host_points, cand["positive"], cand["negative"], model, scaler)
            if len(selected_host) < 3:
                continue
            selected_host = selected_host[np.isin(selected_host, host_points)]
            local = largest_component(xyz[selected_host], np.arange(len(selected_host)), voxel=0.02)
            comp = selected_host[local]
            pred = np.zeros(len(xyz), dtype=bool); pred[comp] = True
            best_target, best_iou = None, 0.0
            for target in host_targets:
                own = truth == int(target["instance"])
                inter = np.count_nonzero(pred & own)
                union = np.count_nonzero(pred | own)
                iou = inter / max(union, 1)
                if iou > best_iou:
                    best_iou, best_target = float(iou), target
            matched = truth == int(best_target["instance"]) if best_target else np.zeros(len(xyz), bool)
            host_other = host_points[~matched[host_points]]
            damage = int(np.count_nonzero(pred[host_other])) / max(len(host_other), 1)
            members_file = None
            if args.members_dir:
                members_file = f"row_{len(rows):04d}.npz"
                np.savez_compressed(args.members_dir / members_file, members=comp.astype(np.int64))
            rows.append({
                "host": int(host), "frame": cand["frame"], "support": cand["support"],
                "seed_auc": round(float(auc), 4), "cut_points": int(len(comp)),
                "centroid": [round(float(v), 4) for v in xyz[comp].mean(0)],
                "extent_m": round(float(np.linalg.norm(xyz[comp].max(0) - xyz[comp].min(0))), 4),
                "best_target": best_target["instance"] if best_target else None,
                "best_class": best_target["class"] if best_target else None,
                "iou": round(best_iou, 4), "damage": round(float(damage), 4),
                "members_file": members_file,
            })
    per_target = {}
    for row in rows:
        target = row["best_target"]
        if target is not None and (target not in per_target or row["iou"] > per_target[target]["iou"]):
            per_target[target] = row
    hits = [int(t) for t, row in per_target.items() if row["iou"] >= 0.25 and row["damage"] <= 0.05]
    payload = {"scene": args.scene, "targets": len(targets), "candidates": len(rows),
               "per_target_best": per_target, "hits": sorted(hits), "hits_count": len(hits),
               "rows": rows, "note": "crop SAM; GT only target list/eval; seeds/cuts no GT"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"targets": len(targets), "candidates": len(rows), "hits": sorted(hits)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
