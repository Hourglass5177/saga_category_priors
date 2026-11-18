#!/usr/bin/env python3
"""Project predicted instances into the lab cameras and measure 2D mask support.

This is a weak audit, not GT/AP: the lab has SAM masks but no 3D instance GT.
For each predicted instance we sample 3D points, project them into visible
cameras, and ask whether the pixel lies in any 2D mask whose class label is the
same class (class coverage), or any object mask (foreground coverage).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

CLASSES = [
    "chair", "table", "plant", "flower", "foliage", "tv", "painting",
    "sofa", "cabinet", "bed", "wall", "floor", "ceiling", "person",
    "socket", "remote", "key", "book", "lighting", "switch", "door",
    "window", "lamp", "speaker", "computer", "fan", "refrigerator",
    "robot", "cup", "vase", "phone", "trash can",
]


def read_xyz(path: Path) -> np.ndarray:
    from plyfile import PlyData

    ply = PlyData.read(str(path))
    vertex = ply["vertex"]
    return np.stack(
        [np.asarray(vertex["x"]), np.asarray(vertex["y"]), np.asarray(vertex["z"])],
        axis=1,
    ).astype(np.float64)


def load_cameras(lab: Path):
    from scene.dataset_readers import (
        readColmapCameras,
        read_extrinsics_binary,
        read_intrinsics_binary,
    )

    sparse = lab / "fastRecon/dense/sparse/0"
    extrinsics = read_extrinsics_binary(str(sparse / "images.bin"))
    intrinsics = read_intrinsics_binary(str(sparse / "cameras.bin"))
    cameras = readColmapCameras(
        cam_extrinsics=extrinsics,
        cam_intrinsics=intrinsics,
        images_folder=str(sparse / "images"),
    )
    return cameras


def project_points(camera, points: np.ndarray):
    R = camera.R.detach().cpu().numpy() if hasattr(camera.R, "detach") else np.asarray(camera.R)
    T = camera.T.detach().cpu().numpy() if hasattr(camera.T, "detach") else np.asarray(camera.T)
    cam = (R @ points.T).T + T.reshape(1, 3)
    z = cam[:, 2]
    valid = z > 1e-6
    if not valid.any():
        return None
    cam = cam[valid]
    width, height = int(camera.width), int(camera.height)
    fx = width / (2.0 * np.tan(float(camera.FovX) / 2.0))
    fy = height / (2.0 * np.tan(float(camera.FovY) / 2.0))
    cx, cy = width / 2.0, height / 2.0
    u = fx * cam[:, 0] / cam[:, 2] + cx
    v = fy * cam[:, 1] / cam[:, 2] + cy
    inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    if not inside.any():
        return None
    return u[inside], v[inside]


def audit_instance(
    lab: Path,
    cameras,
    points: np.ndarray,
    labels: np.ndarray,
    instance_id: int,
    class_name: str,
    max_points: int,
    min_visible: int,
) -> dict:
    point_mask = labels == instance_id
    points_i = points[point_mask]
    if len(points_i) > max_points:
        # deterministic strided sample, no reliance on global RNG
        points_i = points_i[np.linspace(0, len(points_i) - 1, max_points).astype(int)]
    class_index = CLASSES.index(class_name) if class_name in CLASSES else -1
    frames = []
    for cam in cameras:
        mask_path = lab / "saga/masks" / f"{cam.image_name}.pt"
        label_path = lab / "saga/labels" / f"{cam.image_name}.pt"
        if not mask_path.is_file() or not label_path.is_file() or not len(points_i):
            continue
        uv = project_points(cam, points_i)
        if uv is None:
            continue
        u, v = uv
        if len(u) < min_visible:
            continue
        if len(u) > max_points:
            choose = np.linspace(0, len(u) - 1, max_points).astype(int)
            u, v = u[choose], v[choose]
        masks = torch.load(mask_path, map_location="cpu", weights_only=False)
        class_labels = torch.load(label_path, map_location="cpu", weights_only=False)
        masks = np.asarray(masks, dtype=bool)
        class_labels = np.asarray(class_labels).reshape(-1)
        uu = np.clip(u.astype(int), 0, masks.shape[2] - 1)
        vv = np.clip(v.astype(int), 0, masks.shape[1] - 1)
        fg = masks[:, vv, uu]  # [masks, points]
        any_fg = fg.any(axis=0)
        if class_index >= 0:
            class_mask_indices = np.where(class_labels == class_index)[0]
            class_hit = fg[class_mask_indices].any(axis=0) if len(class_mask_indices) else np.zeros(len(u), bool)
        else:
            class_hit = np.zeros(len(u), bool)
        frames.append(
            {
                "frame": cam.image_name,
                "visible_points": int(len(u)),
                "class_points": int(class_hit.sum()),
                "foreground_points": int(any_fg.sum()),
            }
        )
    visible = int(sum(row["visible_points"] for row in frames))
    class_points = int(sum(row["class_points"] for row in frames))
    fg_points = int(sum(row["foreground_points"] for row in frames))
    return {
        "instance_id": int(instance_id),
        "class": class_name,
        "support": int(len(points_i)),
        "visible_points": visible,
        "class_coverage": class_points / visible if visible else 0.0,
        "foreground_coverage": fg_points / visible if visible else 0.0,
        "frames": frames,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lab-root", type=Path, required=True)
    parser.add_argument("--prediction", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-points-per-instance", type=int, default=2000)
    parser.add_argument("--min-visible-points", type=int, default=8)
    args = parser.parse_args()

    lab = args.lab_root.resolve()
    payload = json.loads(args.prediction.read_text(encoding="utf-8"))
    points = read_xyz(lab / "output_models/point_cloud/iteration_30000/point_cloud.ply")
    labels = np.asarray(payload["point_labels"], dtype=np.int64)
    if len(points) != len(labels):
        raise SystemExit(f"PLY/target mismatch: {len(points)} != {len(labels)}")
    cameras = load_cameras(lab)
    rows = []
    for instance_id, meta in sorted(payload.get("instances", {}).items(), key=lambda kv: int(kv[0])):
        rows.append(
            audit_instance(
                lab, cameras, points, labels, int(instance_id), meta.get("class", ""),
                args.max_points_per_instance, args.min_visible_points,
            )
        )
    result = {
        "prediction": str(args.prediction),
        "lab_root": str(lab),
        "instances": len(rows),
        "visible_points": int(sum(row["visible_points"] for row in rows)),
        "class_coverage_median": float(np.median([row["class_coverage"] for row in rows])) if rows else 0.0,
        "foreground_coverage_median": float(np.median([row["foreground_coverage"] for row in rows])) if rows else 0.0,
        "per_instance": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "instances": result["instances"],
        "class_coverage_median": result["class_coverage_median"],
        "foreground_coverage_median": result["foreground_coverage_median"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
