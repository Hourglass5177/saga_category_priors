"""Prepare a small ScanNet++ training scene from shared, read-only assets.

RGB and full mesh files stay in the existing dataset. Reconstruction reads only
geometry, RGB and cameras; instance annotations are inspected separately and
remain references for the later supervised adapter. This is not ScanNet200.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .scannet_saga import (
    _rotation_matrix_to_qvec,
    _valid_pose,
    _write_initial_point_cloud,
)


def scaled_camera(frame: dict, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    """Use this frame's aligned OpenCV camera-to-world pose and intrinsics."""
    pose = np.asarray(frame["aligned_pose"], dtype=np.float64)
    intrinsic = np.asarray(frame["intrinsic"], dtype=np.float64).copy()
    if not _valid_pose(pose):
        raise ValueError("Invalid aligned iPhone pose")
    if intrinsic.shape != (3, 3) or not np.isfinite(intrinsic).all():
        raise ValueError("Invalid iPhone intrinsics")
    if width <= 0 or height <= 0 or min(intrinsic[0, 0], intrinsic[1, 1]) <= 0:
        raise ValueError("Invalid focal length or image dimensions")
    intrinsic[0] *= width / 1920
    intrinsic[1] *= height / 1440
    return intrinsic, np.linalg.inv(pose)


def official_training_scene(raw_root: Path, scene_id: str) -> None:
    # Also reject path traversal before resolving any scene file.
    if len(scene_id) != 10 or any(c not in "0123456789abcdef" for c in scene_id):
        raise ValueError("Expected a ScanNet++ scene ID")
    allowed = set((raw_root / "splits/nvs_sem_train.txt").read_text().split())
    if scene_id not in allowed:
        raise ValueError(f"{scene_id} is not in the official ScanNet++ training split")


def read_shared_geometry(path: Path) -> tuple[np.ndarray, np.ndarray]:
    from plyfile import PlyData

    mesh = PlyData.read(path, mmap="r", known_list_len={"face": {"vertex_indices": 3}})
    vertices = np.column_stack([mesh["vertex"][axis] for axis in ("x", "y", "z")])
    faces = np.asarray(mesh["face"]["vertex_indices"])
    if not len(vertices) or not len(faces) or not np.isfinite(vertices).all():
        raise ValueError("Empty or nonfinite source geometry")
    if faces.shape[1:] != (3,) or faces.min() < 0 or faces.max() >= len(vertices):
        raise ValueError("Invalid triangle indices")
    # Deliberately do not consume plane_id, label_int or PLY comments.
    return vertices, faces


def sample_surface(vertices: np.ndarray, faces: np.ndarray, count: int, seed: int) -> np.ndarray:
    """Area sampling avoids treating nonuniform mesh vertices as a point cloud."""
    if count <= 0:
        raise ValueError("Point count must be positive")
    area = np.empty(len(faces), dtype=np.float64)
    for start in range(0, len(faces), 100_000):
        tri = vertices[faces[start:start + 100_000]].astype(np.float64)
        area[start:start + len(tri)] = np.linalg.norm(
            np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    if not np.isfinite(area).all() or area.sum() <= 0:
        raise ValueError("Source mesh has no finite surface area")
    rng = np.random.default_rng(seed)
    triangle = vertices[faces[rng.choice(len(faces), count, p=area / area.sum())]]
    root = np.sqrt(rng.random(count))
    v = rng.random(count)
    weights = np.column_stack([1 - root, root * (1 - v), root * v])
    return (triangle * weights[..., None]).sum(axis=1).astype(np.float32)


def annotation_summary(scene: Path, vertex_count: int) -> dict:
    """Keep raw object groups intact; never mistake plane labels for instances."""
    segmentation = np.asarray(json.loads((scene / "scans/segments.json").read_text())["segIndices"])
    if len(segmentation) != vertex_count:
        raise ValueError("Original segments and shared geometry have different vertex counts")
    groups = json.loads((scene / "scans/segments_anno.json").read_text())["segGroups"]
    segment_ids = set(np.unique(segmentation).tolist())
    missing = [g["id"] for g in groups if not segment_ids.intersection(g["segments"])]
    if missing:
        raise ValueError(f"Annotated groups have no corresponding geometry: {missing[:8]}")
    return {"raw_groups": len(groups), "raw_categories": len({g["label"] for g in groups}),
            "group_ids": [g["id"] for g in groups],
            "segments": str(scene / "scans/segments.json"),
            "instances": str(scene / "scans/segments_anno.json"),
            "labels_used_for_reconstruction": False,
            "note": "Raw annotation references only; taxonomy, ambiguous membership and Gaussian targets still require adaptation."}


def prepare_shared_training_scene(batch_root: Path, output_root: Path, scene_id: str,
                                  *, max_frames: int = 64, initial_points: int = 100_000) -> dict:
    batch_root, output_root = batch_root.resolve(), output_root.resolve()
    raw_root = (batch_root / "raw").resolve(strict=True)
    official_training_scene(raw_root, scene_id)
    if max_frames < 2:
        raise ValueError("At least two frames are required")
    base = output_root / scene_id
    if base.exists():
        raise FileExistsError(f"Preparation already exists: {base}")
    source = raw_root / "data" / scene_id
    poses_path = source / "iphone/pose_intrinsic_imu.json"
    poses = json.loads(poses_path.read_text())
    rgb = batch_root / "pxp_rendered" / scene_id / "rgb"
    available = sorted(p for p in rgb.glob("*.jpg") if p.stem in poses)
    if len(available) < 2:
        raise ValueError("Fewer than two shared RGB frames have camera poses")
    positions = np.unique(np.rint(np.linspace(0, len(available) - 1,
                                            min(max_frames, len(available)))).astype(int))
    selected = [available[i] for i in positions]
    mesh_path = batch_root / "pxp_planes" / scene_id / "planes.ply"
    vertices, faces = read_shared_geometry(mesh_path)
    seed = int.from_bytes(hashlib.sha256(scene_id.encode()).digest()[:8], "little")
    points = sample_surface(vertices, faces, initial_points, seed)
    annotations = annotation_summary(source, len(vertices))

    # Validate all cameras and image decodes before creating the output.
    cameras, records, images = [], [], []
    coverage = np.zeros(len(points), dtype=bool)
    projection_error = 0.0
    for image_id, path in enumerate(selected, 1):
        with Image.open(path) as image:
            width, height = image.size
            image.verify()
        intrinsic, w2c = scaled_camera(poses[path.stem], width, height)
        qvec = _rotation_matrix_to_qvec(w2c[:3, :3])
        # Re-read with the same COLMAP rotation convention as SAGA.
        from scipy.spatial.transform import Rotation
        roundtrip = Rotation.from_quat(qvec[[1, 2, 3, 0]]).as_matrix()
        projection_error = max(projection_error, float(np.abs(roundtrip - w2c[:3, :3]).max()))
        if projection_error > 2e-3:
            raise ValueError("COLMAP camera rotation does not preserve the aligned pose")
        fx, fy, cx, cy = intrinsic[0, 0], intrinsic[1, 1], intrinsic[0, 2], intrinsic[1, 2]
        cameras.append(f"{image_id} PINHOLE {width} {height} {fx:.17g} {fy:.17g} {cx:.17g} {cy:.17g}")
        values = [*qvec, *w2c[:3, 3]]
        images.extend([f"{image_id} " + " ".join(f"{v:.17g}" for v in values)
                       + f" {image_id} {path.name}", ""])
        records.append({"image_id": image_id, "frame_index": int(path.stem.split("_")[-1]),
                        "filename": path.name, "source": str(path), "width": width, "height": height})
        camera_points = points @ w2c[:3, :3].T + w2c[:3, 3]
        z = camera_points[:, 2]
        pixels = camera_points @ intrinsic.T / np.maximum(z[:, None], 1e-8)
        coverage |= ((z > 0) & (pixels[:, 0] >= 0) & (pixels[:, 0] < width)
                     & (pixels[:, 1] >= 0) & (pixels[:, 1] < height))
    if not coverage.any():
        raise ValueError("No source geometry projects in front of the selected cameras")

    sparse = base / "fastRecon/dense/sparse/0"
    image_dir = sparse / "images"
    image_dir.mkdir(parents=True)
    for path in selected:
        (image_dir / path.name).symlink_to(path)
    (sparse / "cameras.txt").write_text("# Per-frame PINHOLE cameras\n" + "\n".join(cameras) + "\n")
    (sparse / "images.txt").write_text("# Shared RGB, aligned world-to-camera poses\n" + "\n".join(images) + "\n")
    # Original color was not retained by planes.ply. Neutral initialization is
    # explicit; reconstruction must learn appearance from the linked real RGB.
    _write_initial_point_cloud(sparse / "points3D.ply", points, np.full((len(points), 3), 127, np.uint8))
    manifest = {"kind": "scannetpp_shared_training_scene", "scene_id": scene_id,
                "protocol": "scannetpp", "stage": "shared_data_prepared_not_trained",
                "official_train_list": str(raw_root / "splits/nvs_sem_train.txt"),
                "source": {"mesh": str(mesh_path), "poses": str(poses_path), "rgb": str(rgb)},
                "frame_selection": {"source_frames": len(available), "frames": records,
                                    "max_frames": max_frames, "selected_valid_frames": len(records)},
                "initial_point_cloud": {"vertices": len(points), "sampling": "triangle_area",
                                        "appearance": "neutral_gray_no_source_mesh_rgb"},
                "coordinate_system": "ScanNet++ aligned metric mesh and per-frame aligned_pose",
                "gaussian_to_gt_transform": np.eye(4).tolist(),
                "annotations": annotations,
                "checks": {"camera_rotation_roundtrip_max_abs": projection_error,
                           "points_in_any_camera_frustum_fraction": float(coverage.mean()),
                           "frustum_fraction_is_not_visibility_or_segmentation_quality": True},
                "shared_source_files_copied": 0,
                "required_read_only_mounts": [str(batch_root), str(raw_root)],
                "next": "Reconstruct after current paired experiment; prepare image evidence and ScanNet++ instance targets before training."}
    (base / "scene_preparation_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
