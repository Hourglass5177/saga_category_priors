#!/usr/bin/env python3
"""Save annotated crops for selected candidate instances from the lab ledger."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from plyfile import PlyData
import torch


def read_xyz(path: Path) -> np.ndarray:
    ply = PlyData.read(str(path))
    v = ply["vertex"]
    return np.stack([np.asarray(v["x"]), np.asarray(v["y"]), np.asarray(v["z"])], 1)


def load_cameras(lab: Path):
    from scene.dataset_readers import readColmapCameras, read_extrinsics_binary, read_intrinsics_binary
    sparse = lab / "fastRecon/dense/sparse/0"
    return readColmapCameras(
        cam_extrinsics=read_extrinsics_binary(str(sparse / "images.bin")),
        cam_intrinsics=read_intrinsics_binary(str(sparse / "cameras.bin")),
        images_folder=str(sparse / "images"),
    )


def project(cam, points):
    R = np.asarray(cam.R)
    T = np.asarray(cam.T)
    cam_pts = (R @ points.T).T + T.reshape(1, 3)
    z = cam_pts[:, 2]
    ok = z > 1e-6
    if not ok.any():
        return None
    p = cam_pts[ok]
    w, h = int(cam.width), int(cam.height)
    fx = w / (2 * np.tan(float(cam.FovX) / 2))
    fy = h / (2 * np.tan(float(cam.FovY) / 2))
    u = fx * p[:, 0] / p[:, 2] + w / 2
    v = fy * p[:, 1] / p[:, 2] + h / 2
    inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    return u[inside], v[inside]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lab-root", type=Path, required=True)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--ids", type=int, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    lab = args.lab_root.resolve()
    points = read_xyz(lab / "output_models/point_cloud/iteration_30000/point_cloud.ply")
    ledger = {int(row["candidate_id"]): row for row in json.loads(args.ledger.read_text())["candidates"]}
    cameras = load_cameras(lab)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for cid in args.ids:
        row = ledger[cid]
        idx = np.asarray(row["point_indices"], dtype=np.int64)
        pts = points[idx]
        candidates = []
        for cam in cameras:
            uv = project(cam, pts)
            if uv is not None and len(uv[0]) >= 5:
                candidates.append((len(uv[0]), cam, uv))
        candidates.sort(key=lambda x: -x[0])
        print(cid, row["class"], "support", len(idx), "frames", len(candidates), "top", [c[0] for c in candidates[:3]])
        for rank, (_, cam, (u, v)) in enumerate(candidates[:3]):
            image_path = lab / "fastRecon/dense/sparse/0/images" / f"{cam.image_name}.jpg"
            if not image_path.is_file():
                continue
            image = Image.open(image_path).convert("RGB")
            draw = ImageDraw.Draw(image)
            x0, x1 = float(u.min()), float(u.max())
            y0, y1 = float(v.min()), float(v.max())
            pad = max(12.0, 0.5 * max(x1 - x0, y1 - y0))
            box = (max(0, x0 - pad), max(0, y0 - pad), min(image.width, x1 + pad), min(image.height, y1 + pad))
            for uu, vv in zip(u, v):
                draw.ellipse((float(uu) - 2, float(vv) - 2, float(uu) + 2, float(vv) + 2), outline=(255, 0, 0), width=2)
            crop = image.crop(box)
            crop.save(args.output_dir / f"{cid:03d}_{row['class']}_r{rank}.jpg", quality=90)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
