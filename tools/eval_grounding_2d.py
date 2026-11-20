#!/usr/bin/env python3
"""Evaluate category-conditioned 2D detections against projected GT targets.

GT is used only after detection: for each target, project its Gaussians into each
camera and measure the best same-class mask coverage.  This is the Phase A gate.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


TARGET = {"cup", "socket", "phone", "speaker", "switch", "book", "lamp", "trash can"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--scene-root", type=Path, required=True)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--detections", type=Path, required=True)
    parser.add_argument("--masks", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--no-visibility", action="store_true")
    args = parser.parse_args()

    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from category_priors.evaluator import load_ground_truth_npz
    from postprocess import _load_cameras
    from scipy.spatial import cKDTree
    from tools.host_candidate_cut import load_xyz, project
    from tools.tail_recovery import build_args, render_map
    from scene.gaussian_model import GaussianModel

    root = args.scene_root.resolve()
    xyz = load_xyz(root / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply")
    coords, ground = load_ground_truth_npz(args.gt / f"{args.scene}.npz", args.scene)
    summary = json.loads((args.gt / f"{args.scene}.json").read_text())
    classes = [str(c).lower() for c in summary.get("instance_classes", [])]
    distance, nearest = cKDTree(coords).query(xyz, k=1, distance_upper_bound=0.05, workers=-1)
    mapped = np.isfinite(distance)
    truth = np.full(len(xyz), -1, dtype=np.int64)
    truth[mapped] = ground.instance[np.where(mapped, nearest, 0)[mapped]]
    argv = build_args(root)
    cameras = _load_cameras(argv)
    gs_model = GaussianModel(3)
    gs_model.load_ply(str(root / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply"))
    for value in vars(gs_model).values():
        if hasattr(value, "requires_grad_"):
            value.requires_grad_(False)
    background = __import__("torch").zeros(3, dtype=__import__("torch").float32, device="cuda")
    map_cache = {}
    detections = json.loads(args.detections.read_text())["rows"]
    by_frame = {}
    for row in detections:
        by_frame.setdefault(row["frame"], []).append(row)

    targets = []
    for inst in np.unique(truth):
        if inst <= 0 or inst - 1 >= len(classes) or classes[inst - 1] not in TARGET:
            continue
        own = np.flatnonzero(truth == inst)
        if len(own) >= 20:
            targets.append((int(inst), classes[inst - 1], own))
    rows = []
    for inst, cls, own in targets:
        views = 0
        best = 0.0
        examples = []
        for camera in cameras:
            u, v, front = project(camera, xyz[own])
            inside = front & (u >= 0) & (u < camera.image_width) & (v >= 0) & (v < camera.image_height)
            if inside.sum() < 20:
                continue
            if not args.no_visibility:
                if camera.image_name not in map_cache:
                    contributor, usable = render_map(camera, gs_model, argv, background)
                    map_cache[camera.image_name] = (contributor, usable)
                contributor, usable = map_cache[camera.image_name]
                py = v[inside].astype(int); px = u[inside].astype(int)
                visible = usable[py, px] & np.isin(contributor[py, px], own)
                if visible.sum() < 20:
                    continue
                u = u[inside][visible]; v = v[inside][visible]
                inside = np.ones(len(u), dtype=bool)
            frame_rows = by_frame.get(camera.image_name, [])
            for row in frame_rows:
                if row["class"] != cls:
                    continue
                mask_path = args.masks / row["mask_file"]
                if not mask_path.is_file():
                    continue
                mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE) > 0
                if mask.shape != (camera.image_height, camera.image_width):
                    continue
                px = u[inside].astype(int)
                py = v[inside].astype(int)
                coverage = float(mask[py, px].mean())
                best = max(best, coverage)
                if coverage >= 0.3:
                    views += 1
                    examples.append({"frame": camera.image_name, "score": row["score"], "coverage": round(coverage, 3)})
                    break
        rows.append({"instance": inst, "class": cls, "views": views, "best_coverage": round(best, 3), "examples": examples})
    hits = [row for row in rows if row["views"] >= 2]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        "targets": len(rows), "detected_2plus": len(hits),
        "gate": len(hits) >= 8, "rows": rows,
        "note": "GT only for projection/evaluation; detections independent",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"targets": len(rows), "detected_2plus": len(hits), "gate": len(hits) >= 8}, ensure_ascii=False))
    for row in rows:
        print(row["instance"], row["class"], row["views"], row["best_coverage"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
