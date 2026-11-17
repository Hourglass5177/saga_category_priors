#!/usr/bin/env python3
"""Measure target 2D SAM-mask coverage from GT mesh vertices and COLMAP cameras.

This is deliberately independent of the 3DGS prediction: it asks whether the
target's annotated 3D points are covered by *any* SAM object mask in the frame.
It is a visibility/observation diagnostic, not a segmentation score.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

TARGET_CLASSES = ("cup", "socket", "phone", "speaker", "switch", "book", "lamp", "trash can")


def read_cameras(sparse: Path) -> list[dict]:
    cameras = {}
    for line in (sparse / "cameras.txt").read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        camera_id, model, width, height = int(parts[0]), parts[1], int(parts[2]), int(parts[3])
        params = [float(x) for x in parts[4:]]
        if model == "PINHOLE":
            fx, fy, cx, cy = params[:4]
        elif model == "SIMPLE_PINHOLE":
            fx = fy = params[0]
            cx, cy = params[1:3]
        else:
            continue
        cameras[camera_id] = {"width": width, "height": height, "fx": fx, "fy": fy, "cx": cx, "cy": cy}
    rows = []
    lines = [line for line in (sparse / "images.txt").read_text(encoding="utf-8").splitlines() if line and not line.startswith("#")]
    for line in lines:
        parts = line.split()
        if len(parts) < 10:
            continue
        image_id = int(parts[0])
        qvec = np.array([float(x) for x in parts[1:5]])
        tvec = np.array([float(x) for x in parts[5:8]])
        camera_id = int(parts[8])
        name = Path(parts[9]).stem
        if camera_id not in cameras:
            continue
        rot = Rotation.from_quat([qvec[1], qvec[2], qvec[3], qvec[0]]).as_matrix()
        rows.append({"id": image_id, "name": name, "R": rot, "t": tvec, **cameras[camera_id]})
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-root", type=Path, required=True)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-points-per-frame", type=int, default=800)
    parser.add_argument("--min-visible-points", type=int, default=8)
    args = parser.parse_args()
    ground_truth = np.load(args.gt)
    summary = json.loads(args.gt.with_suffix(".json").read_text(encoding="utf-8"))
    names = summary["instance_classes"]
    cameras = read_cameras(args.scene_root / "sparse/0")
    masks_dir = args.scene_root / "sam"
    per_target = {}
    for instance_id in range(1, len(names)):
        if names[instance_id] not in TARGET_CLASSES:
            continue
        points = ground_truth["coords"][ground_truth["instance"] == instance_id]
        rows = []
        for cam in cameras:
            mask_path = masks_dir / f"{cam['name']}.npz"
            if not mask_path.exists() or not len(points):
                continue
            mask = np.load(mask_path)["default"]
            cam_points = (cam["R"] @ points.T).T + cam["t"]
            z = cam_points[:, 2]
            valid = z > 1e-6
            if valid.sum() < args.min_visible_points:
                continue
            cam_points = cam_points[valid]
            u = cam["fx"] * cam_points[:, 0] / cam_points[:, 2] + cam["cx"]
            v = cam["fy"] * cam_points[:, 1] / cam_points[:, 2] + cam["cy"]
            inside = (u >= 0) & (u < cam["width"]) & (v >= 0) & (v < cam["height"])
            if inside.sum() < args.min_visible_points:
                continue
            u, v = u[inside], v[inside]
            if len(u) > args.max_points_per_frame:
                choose = np.linspace(0, len(u) - 1, args.max_points_per_frame).astype(int)
                u, v = u[choose], v[choose]
            labels = mask[np.clip(v.astype(int), 0, cam["height"] - 1),
                          np.clip(u.astype(int), 0, cam["width"] - 1)]
            covered = labels >= 0
            rows.append({"frame": cam["name"], "visible_points": int(len(u)),
                         "covered_points": int(covered.sum()),
                         "coverage": float(covered.mean())})
        visible = [row for row in rows if row["visible_points"] >= args.min_visible_points]
        per_target[str(instance_id)] = {
            "class": names[instance_id],
            "gt_vertices": int(len(points)),
            "visible_frames": len(visible),
            "coverage_median": float(np.median([row["coverage"] for row in visible])) if visible else 0.0,
            "coverage_mean": float(np.mean([row["coverage"] for row in visible])) if visible else 0.0,
            "coverage_weighted": float(np.sum([row["covered_points"] for row in visible]) /
                                       max(1, np.sum([row["visible_points"] for row in visible]))),
            "frames": rows,
        }
    values = [row["coverage_weighted"] for row in per_target.values()]
    payload = {"scene_root": str(args.scene_root), "masks": str(masks_dir),
               "frames": len(cameras), "targets": len(per_target),
               "coverage_weighted_mean": float(np.mean(values)) if values else 0.0,
               "coverage_weighted_median": float(np.median(values)) if values else 0.0,
               "per_target": per_target}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({key: payload[key] for key in ("frames", "targets", "coverage_weighted_mean",
                                                     "coverage_weighted_median")}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
