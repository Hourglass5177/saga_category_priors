#!/usr/bin/env python3
"""Synthetic unit tests for ``tools/scannetpp_scene_prep.py``.

No real ScanNet++ data, GPU or torch is required.  The suite covers the
pieces that are easy to get subtly wrong:

* quaternion <-> rotation conversion and the images.txt round trip;
* intrinsic scaling from the native 1920x1440 calibration to the rendered
  resolution;
* the geometric self-check gates (orthogonality, determinant, frustum
  coverage, camera distance, pose round-trip);
* pose source auto-detection when ``pose`` lives in a different frame;
* frame discovery / filtering, including the mkv stride selection logic;
* the points3D.ply layout expected by SAGA;
* an end-to-end preparation of a synthetic scene, including parsing the
  generated files with SAGA's own ``scene/colmap_loader.py`` when available;
* (when OpenCV is available) decoding a synthetic mkv with the real decoder.

Run directly (as required by the task)::

    PYTHONPATH=/mnt/data/3dgs-research/project/work/scale/saga \
      /mnt/data/3dgs-research/project/work/scale/venv/bin/python \
      tests/test_scannetpp_scene_prep.py
"""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT_HINT = Path(__file__).resolve().parents[1]
if (REPO_ROOT_HINT / "tools/scannetpp_scene_prep.py").is_file():
    sys.path.insert(0, str(REPO_ROOT_HINT))

import tools.scannetpp_scene_prep as prep  # noqa: E402

REPO_ROOT = Path(prep.__file__).resolve().parents[1]

try:
    from PIL import Image

    HAVE_PIL = True
except ImportError:  # pragma: no cover - environment dependent
    HAVE_PIL = False

try:
    from plyfile import PlyData

    HAVE_PLYFILE = True
except ImportError:  # pragma: no cover - environment dependent
    HAVE_PLYFILE = False


# ---------------------------------------------------------------------------
# Synthetic scene helpers
# ---------------------------------------------------------------------------


def rotation_about(axis, angle):
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    K = np.array(
        [
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ]
    )
    return np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * K @ K


def look_at_c2w(center, target=(0.0, 0.0, 0.0), up=(0.0, 1.0, 0.0)):
    """Camera-to-world matrix for a camera at ``center`` looking at ``target``."""

    center = np.asarray(center, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    z = target - center
    z = z / np.linalg.norm(z)
    up = np.asarray(up, dtype=np.float64)
    x = np.cross(up, z)
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    c2w = np.eye(4)
    c2w[:3, :3] = np.column_stack([x, y, z])
    c2w[:3, 3] = center
    return c2w


def make_w2c(center, target=(0.0, 0.0, 0.0)):
    return np.linalg.inv(look_at_c2w(center, target))


def camera_frames(count):
    return [
        prep.FrameRef(key=f"frame_{index * 25:06d}", filename=f"frame_{index * 25:06d}.jpg")
        for index in range(count)
    ]


def synthetic_point_cloud(points=3000, seed=42):
    rng = np.random.default_rng(seed)
    return np.column_stack(
        [
            rng.uniform(-2.0, 2.0, points),
            rng.uniform(-1.5, 1.5, points),
            rng.uniform(-0.3, 0.3, points),
        ]
    ).astype(np.float32)


SYNTHETIC_CAMERAS = (
    np.array([-0.9, 0.0, -2.5]),
    np.array([0.0, 0.0, -3.0]),
    np.array([0.9, 0.0, -2.5]),
)
# Native calibration; rendered frames are exactly 1/3 of it, so the scaled
# intrinsics are the round numbers 500, 500, 320, 240.
NATIVE_K = np.array([[1500.0, 0.0, 960.0], [0.0, 1500.0, 720.0], [0.0, 0.0, 1.0]])
SCALED_K = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]])
IMAGE_SIZE = (640, 480)


def write_ascii_ply(path, points, colors=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["ply", "format ascii 1.0", f"element vertex {len(points)}"]
    lines += ["property float x", "property float y", "property float z"]
    if colors is not None:
        lines += ["property uchar red", "property uchar green", "property uchar blue"]
    lines.append("end_header")
    for index, (x, y, z) in enumerate(points):
        row = f"{x:.6f} {y:.6f} {z:.6f}"
        if colors is not None:
            red, green, blue = colors[index]
            row += f" {int(red)} {int(green)} {int(blue)}"
        lines.append(row)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_pose_entries(cameras, intrinsic, shift=(5.0, 5.0, 5.0)):
    """Camera-to-world poses; ``pose`` lives in a shifted "ARKit" frame."""

    arkit_from_scan = np.eye(4)
    arkit_from_scan[:3, :3] = rotation_about((0.0, 0.0, 1.0), 0.7)
    arkit_from_scan[:3, 3] = np.asarray(shift, dtype=np.float64)
    entries = {}
    for index, center in enumerate(cameras):
        aligned = look_at_c2w(center)
        arkit = np.linalg.inv(arkit_from_scan) @ aligned
        entries[f"frame_{index * 25:06d}"] = {
            "timestamp": float(index),
            "pose": arkit.tolist(),
            "aligned_pose": aligned.tolist(),
            "intrinsic": np.asarray(intrinsic, dtype=np.float64).tolist(),
        }
    return entries


def write_synthetic_scene(root: Path, sid: str = "0123456789") -> dict:
    """Create a tiny ScanNet++-like tree and return the relevant paths."""

    root = Path(root)
    raw_root = root / "raw"
    rendered_root = root / "rendered"
    planes_root = root / "planes"
    output_root = root / "out"
    scene_dir = raw_root / "data" / sid
    (scene_dir / "iphone").mkdir(parents=True)
    (scene_dir / "scans").mkdir(parents=True)

    points = synthetic_point_cloud()
    write_ascii_ply(planes_root / sid / "planes.ply", points)

    entries = build_pose_entries(SYNTHETIC_CAMERAS, NATIVE_K)
    # Extra pose frames without jpgs exercise jpg/pose filtering.
    entries["frame_999999"] = dict(entries["frame_000000"])
    (scene_dir / "iphone/pose_intrinsic_imu.json").write_text(
        json.dumps(entries), encoding="utf-8"
    )

    rgb_dir = rendered_root / sid / "rgb"
    rgb_dir.mkdir(parents=True)
    rng = np.random.default_rng(7)
    for index in range(len(SYNTHETIC_CAMERAS)):
        name = f"frame_{index * 25:06d}.jpg"
        noise = rng.integers(0, 255, size=(480, 640, 3), dtype=np.uint8)
        if HAVE_PIL:
            Image.fromarray(noise).save(rgb_dir / name, quality=60)
        else:  # pragma: no cover - PIL is a SAGA dependency
            (rgb_dir / name).write_bytes(b"not a jpeg")

    return {
        "root": root,
        "sid": sid,
        "raw_root": raw_root,
        "rendered_root": rendered_root,
        "planes_root": planes_root,
        "output_root": output_root,
        "scene_dir": scene_dir,
        "points": points,
    }


def parse_args(fixture, extra=()):
    return prep.build_arg_parser().parse_args(
        [
            "--sid",
            fixture["sid"],
            "--raw-root",
            str(fixture["raw_root"]),
            "--rendered-root",
            str(fixture["rendered_root"]),
            "--planes-root",
            str(fixture["planes_root"]),
            "--output",
            str(fixture["output_root"]),
            "--max-frames",
            "10",
            "--points",
            "2000",
            *extra,
        ]
    )


_COLMAP_LOADER = None
_COLMAP_LOADER_LOADED = False


def saga_colmap_loader():
    """Load ``scene/colmap_loader.py`` without importing the ``scene`` package."""

    global _COLMAP_LOADER, _COLMAP_LOADER_LOADED
    if _COLMAP_LOADER_LOADED:
        return _COLMAP_LOADER
    _COLMAP_LOADER_LOADED = True
    path = REPO_ROOT / "scene/colmap_loader.py"
    if not path.is_file():
        return None
    try:
        spec = importlib.util.spec_from_file_location("saga_colmap_loader_for_tests", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)  # type: ignore[union-attr]
        _COLMAP_LOADER = module
    except Exception:  # pragma: no cover - defensive
        _COLMAP_LOADER = None
    return _COLMAP_LOADER


# ---------------------------------------------------------------------------
# Quaternion / images.txt
# ---------------------------------------------------------------------------


class QuaternionAndImagesTxtTest(unittest.TestCase):
    def test_qvec_roundtrip_and_known_camera_center(self):
        centers = [np.array([1.0, 2.0, 3.0]), np.array([-2.0, 0.5, 1.0])]
        rotations = [
            rotation_about((0.0, 0.0, 1.0), 0.9),
            rotation_about((1.0, -1.0, 0.5), -2.1),
        ]
        for center, rotation in zip(centers, rotations):
            w2c = np.eye(4)
            w2c[:3, :3] = rotation
            w2c[:3, 3] = -rotation @ center  # so that C = -R^T t = center

            qvec = prep.rotmat2qvec(rotation)
            self.assertEqual(qvec.shape, (4,))
            self.assertAlmostEqual(float(np.linalg.norm(qvec)), 1.0, places=12)
            self.assertGreaterEqual(float(qvec[0]), 0.0)
            np.testing.assert_allclose(prep.qvec2rotmat(qvec), rotation, atol=1e-12)

            line = prep.format_image_line(1, qvec, w2c[:3, 3], 1, "frame_000000.jpg")
            parsed = prep.parse_image_line(line)
            self.assertEqual(parsed["image_id"], 1)
            self.assertEqual(parsed["camera_id"], 1)
            self.assertEqual(parsed["name"], "frame_000000.jpg")
            np.testing.assert_allclose(parsed["qvec"], qvec, atol=1e-15)
            np.testing.assert_allclose(parsed["tvec"], w2c[:3, 3], atol=1e-12)

            restored = prep.qvec2rotmat(parsed["qvec"])
            restored_center = -restored.T @ parsed["tvec"]
            np.testing.assert_allclose(restored_center, center, atol=1e-9)

            # Projections must not move when the pose is serialised.
            points = np.array([[0.1, -0.2, 2.0], [1.0, 0.5, 4.0]])
            u1, v1, _ = prep.project_points(points, w2c, SCALED_K)
            restored_pose = np.eye(4)
            restored_pose[:3, :3] = restored
            restored_pose[:3, 3] = parsed["tvec"]
            u2, v2, _ = prep.project_points(points, restored_pose, SCALED_K)
            np.testing.assert_allclose(u1, u2, atol=1e-9)
            np.testing.assert_allclose(v1, v2, atol=1e-9)

    def test_images_txt_has_two_lines_per_image_and_parses(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "images.txt"
            records = []
            for image_id in (1, 2):
                qvec = prep.rotmat2qvec(rotation_about((0.0, 1.0, 0.0), 0.3 * image_id))
                records.append(
                    (image_id, qvec, np.array([1.0, 2.0, 3.0]), 1, f"frame_{image_id}.jpg")
                )
            prep.write_images_txt(path, records)

            lines = path.read_text(encoding="utf-8").splitlines()
            self.assertTrue(lines[0].startswith("# Image list"))
            data_lines = lines[len(prep.IMAGES_HEADER):]
            self.assertEqual(len(data_lines), 2 * len(records))
            for index in range(0, len(data_lines), 2):
                parsed = prep.parse_image_line(data_lines[index])
                self.assertEqual(parsed["name"], f"frame_{index // 2 + 1}.jpg")
                self.assertEqual(parsed["camera_id"], 1)
                self.assertEqual(data_lines[index + 1], "")
            self.assertEqual(path.read_text(encoding="utf-8")[-2:], "\n\n")

            loader = saga_colmap_loader()
            if loader is not None:
                images = loader.read_extrinsics_text(str(path))
                self.assertEqual(sorted(images), [1, 2])
                self.assertEqual(images[1].name, "frame_1.jpg")
                self.assertEqual(images[2].camera_id, 1)
                self.assertEqual(images[1].xys.shape, (0, 2))


# ---------------------------------------------------------------------------
# Intrinsics
# ---------------------------------------------------------------------------


class IntrinsicTest(unittest.TestCase):
    def test_scale_from_native_to_rendered_and_projection_invariance(self):
        K_native = np.array(
            [[1425.69, 0.0, 956.58], [0.0, 1425.69, 724.81], [0.0, 0.0, 1.0]]
        )
        original, source = prep.infer_original_size(K_native, (640, 480))
        self.assertEqual(original, (1920, 1440))
        self.assertIn("principal_point", source)

        scaled, sx, sy = prep.scale_intrinsic(K_native, original, (640, 480))
        self.assertAlmostEqual(sx, 1.0 / 3.0)
        self.assertAlmostEqual(sy, 1.0 / 3.0)
        params = prep.intrinsic_params(scaled)
        self.assertAlmostEqual(params["fx"], 1425.69 / 3.0, places=9)
        self.assertAlmostEqual(params["cx"], 956.58 / 3.0, places=9)
        self.assertAlmostEqual(params["cy"], 724.81 / 3.0, places=9)
        prep.validate_scaled_intrinsic(params, (640, 480))

        # A point in camera space projects to the same relative pixel position.
        point = np.array([[0.4, -0.3, 2.0]])
        u_native, v_native, _ = prep.project_points(point, np.eye(4), K_native)
        u_scaled, v_scaled, _ = prep.project_points(point, np.eye(4), scaled)
        self.assertAlmostEqual(float(u_scaled[0]), float(u_native[0]) / 3.0, places=9)
        self.assertAlmostEqual(float(v_scaled[0]), float(v_native[0]) / 3.0, places=9)

    def test_fallback_and_override(self):
        weird = np.array([[800.0, 0.0, 120.0], [0.0, 800.0, 110.0], [0.0, 0.0, 1.0]])
        original, source = prep.infer_original_size(weird, (640, 480))
        self.assertEqual(original, (1920, 1440))
        self.assertEqual(source, "assumed_1920x1440")

        original, source = prep.infer_original_size(
            weird, (640, 480), override=(1280, 960)
        )
        self.assertEqual(original, (1280, 960))
        self.assertEqual(source, "cli")

        # An image already at the native resolution needs no scaling.
        original, source = prep.infer_original_size(NATIVE_K, (1920, 1440))
        self.assertEqual(original, (1920, 1440))
        self.assertEqual(source, "image_matches_native")

    def test_non_uniform_scaling_and_invalid_principal_point(self):
        K = np.array([[1500.0, 0.0, 960.0], [0.0, 1500.0, 720.0], [0.0, 0.0, 1.0]])
        scaled, sx, sy = prep.scale_intrinsic(K, (1920, 1440), (640, 360))
        self.assertAlmostEqual(sx, 1.0 / 3.0)
        self.assertAlmostEqual(sy, 0.25)
        params = prep.intrinsic_params(scaled)
        self.assertAlmostEqual(params["cy"], 180.0)
        prep.validate_scaled_intrinsic(params, (640, 360))
        with self.assertRaises(prep.ScenePrepError):
            prep.validate_scaled_intrinsic(
                {"fx": 500.0, "fy": 500.0, "cx": 900.0, "cy": 240.0}, (640, 480)
            )


# ---------------------------------------------------------------------------
# Self-check gates
# ---------------------------------------------------------------------------


class GeometricCheckTest(unittest.TestCase):
    def _synthetic(self):
        points = synthetic_point_cloud(points=4000)
        frames = camera_frames(len(SYNTHETIC_CAMERAS))
        w2cs = [make_w2c(center) for center in SYNTHETIC_CAMERAS]
        return points, frames, w2cs

    def test_good_scene_passes(self):
        points, frames, w2cs = self._synthetic()
        checks, diagnostics = prep.run_geometric_checks(
            points, frames, w2cs, SCALED_K, IMAGE_SIZE, np.random.default_rng(0)
        )
        prep.require_checks(checks, diagnostics)
        self.assertTrue(checks["passed"])
        self.assertGreaterEqual(checks["frustum_union_fraction"], 0.3)
        self.assertLess(checks["rotation_orthogonality_max"], 1e-9)
        self.assertLess(checks["pose_roundtrip_reprojection_px"], 1e-6)
        self.assertEqual(len(diagnostics), 3)

    def test_orthogonality_gate_rejects_sheared_matrix(self):
        points, frames, w2cs = self._synthetic()
        broken = [matrix.copy() for matrix in w2cs]
        broken[1][:3, :3] = broken[1][:3, :3] @ np.array(
            [[1.0, 0.02, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        )
        checks, diagnostics = prep.run_geometric_checks(
            points, frames, broken, SCALED_K, IMAGE_SIZE, np.random.default_rng(0)
        )
        self.assertFalse(checks["rotation_orthogonality_ok"])
        with self.assertRaises(prep.ScenePrepError) as context:
            prep.require_checks(checks, diagnostics)
        self.assertIn("orthonormal", str(context.exception))
        self.assertEqual(len(context.exception.diagnostics), 3)

    def test_determinant_gate_rejects_reflection(self):
        points, frames, _ = self._synthetic()
        reflected = []
        for center in SYNTHETIC_CAMERAS:
            w2c = make_w2c(center)
            w2c[:3, :3] = w2c[:3, :3] @ np.diag([-1.0, 1.0, 1.0])
            reflected.append(w2c)
        checks, _ = prep.run_geometric_checks(
            points, frames, reflected, SCALED_K, IMAGE_SIZE, np.random.default_rng(0)
        )
        self.assertLess(checks["rotation_orthogonality_max"], 1e-9)
        self.assertFalse(checks["rotation_determinant_ok"])
        with self.assertRaises(prep.ScenePrepError) as context:
            prep.require_checks(checks, [])
        self.assertIn("reflection", str(context.exception))

    def test_coverage_gate_rejects_cloud_behind_cameras(self):
        points = synthetic_point_cloud(points=1000)
        frames = camera_frames(2)
        # Cameras at z = +6 looking towards +z: the cloud at z ~ 0 is behind.
        behind = []
        for center in (np.array([0.0, 0.0, 6.0]), np.array([0.5, 0.0, 6.0])):
            w2c = np.eye(4)
            w2c[:3, 3] = -center
            behind.append(w2c)
        checks, _ = prep.run_geometric_checks(
            points, frames, behind, SCALED_K, IMAGE_SIZE, np.random.default_rng(0)
        )
        self.assertEqual(checks["frustum_union_fraction"], 0.0)
        with self.assertRaises(prep.ScenePrepError) as context:
            prep.require_checks(checks, [])
        self.assertIn("not covered", str(context.exception))

    def test_camera_distance_gate(self):
        points = synthetic_point_cloud(points=1000)
        frames = camera_frames(1)
        far = make_w2c(np.array([0.0, 0.0, -100.0]))
        checks, _ = prep.run_geometric_checks(
            points, frames, [far], SCALED_K, IMAGE_SIZE, np.random.default_rng(0)
        )
        self.assertFalse(checks["camera_centroid_distance_m"]["ok"])
        with self.assertRaises(prep.ScenePrepError) as context:
            prep.require_checks(checks, [])
        self.assertIn("distance", str(context.exception))

    def test_single_near_pass_does_not_fail_the_distance_gate(self):
        points = synthetic_point_cloud(points=2000)
        frames = camera_frames(3)
        w2cs = [
            make_w2c(np.array([0.2, 0.0, 0.0])),
            make_w2c(np.array([1.0, 0.0, 0.0])),
            make_w2c(np.array([0.0, 0.0, 1.0])),
        ]
        checks, _ = prep.run_geometric_checks(
            points, frames, w2cs, SCALED_K, IMAGE_SIZE, np.random.default_rng(0)
        )
        distance = checks["camera_centroid_distance_m"]
        self.assertLess(distance["min"], 0.5)
        self.assertGreaterEqual(distance["median"], 0.5)
        self.assertLessEqual(distance["max"], 20.0)
        self.assertTrue(distance["ok"])


class PoseSelectionTest(unittest.TestCase):
    def test_auto_picks_aligned_pose_when_pose_is_another_frame(self):
        points = synthetic_point_cloud(points=3000)
        frames = camera_frames(len(SYNTHETIC_CAMERAS))
        pose_data = build_pose_entries(SYNTHETIC_CAMERAS, NATIVE_K)
        config = prep.choose_pose_config(
            pose_data, frames, points, SCALED_K, IMAGE_SIZE
        )
        self.assertEqual(config["source"], "aligned_pose")
        self.assertEqual(config["convention"], "camera_to_world")
        best = config["probe_scores"]["aligned_pose:camera_to_world"]
        self.assertGreater(best, 0.5)
        self.assertGreater(best, config["probe_scores"]["pose:camera_to_world"])

    def test_forced_wrong_convention_fails_loudly(self):
        points = synthetic_point_cloud(points=1000)
        frames = camera_frames(len(SYNTHETIC_CAMERAS))
        pose_data = build_pose_entries(SYNTHETIC_CAMERAS, NATIVE_K)
        with self.assertRaises(prep.ScenePrepError):
            prep.choose_pose_config(
                pose_data,
                frames,
                points,
                SCALED_K,
                IMAGE_SIZE,
                source="aligned_pose",
                convention="world_to_camera",
            )
        with self.assertRaises(prep.ScenePrepError):
            prep.choose_pose_config(
                pose_data,
                frames,
                points,
                SCALED_K,
                IMAGE_SIZE,
                source="pose",
                convention="world_to_camera",
            )


# ---------------------------------------------------------------------------
# Frame discovery / point sampling / PLY
# ---------------------------------------------------------------------------


class FrameSelectionTest(unittest.TestCase):
    def test_filters_missing_poses_and_honours_max_frames(self):
        if not HAVE_PIL:
            self.skipTest("PIL is required to create jpg fixtures")
        with tempfile.TemporaryDirectory() as tmp:
            rgb_dir = Path(tmp)
            names = [
                "frame_000000",
                "frame_000025",
                "frame_000050",
                "frame_000075",
                "frame_999999",
            ]
            for name in names:
                Image.fromarray(np.zeros((8, 8, 3), np.uint8)).save(rgb_dir / f"{name}.jpg")
            pose_data = {name: {} for name in names[:4]}

            frames, skipped = prep.select_rendered_frames(pose_data, rgb_dir, 10)
            self.assertEqual([frame.key for frame in frames], names[:4])
            self.assertEqual(skipped, ["frame_999999.jpg"])

            frames, _ = prep.select_rendered_frames(pose_data, rgb_dir, 2)
            self.assertEqual([frame.key for frame in frames], names[:2])

    def test_mixed_resolutions_are_rejected(self):
        if not HAVE_PIL:
            self.skipTest("PIL is required to create jpg fixtures")
        with tempfile.TemporaryDirectory() as tmp:
            rgb_dir = Path(tmp)
            Image.fromarray(np.zeros((480, 640, 3), np.uint8)).save(rgb_dir / "a.jpg")
            Image.fromarray(np.zeros((240, 320, 3), np.uint8)).save(rgb_dir / "b.jpg")
            frames = [
                prep.FrameRef(key="a", filename="a.jpg", image_path=rgb_dir / "a.jpg"),
                prep.FrameRef(key="b", filename="b.jpg", image_path=rgb_dir / "b.jpg"),
            ]
            with self.assertRaises(prep.ScenePrepError) as context:
                prep.ensure_consistent_image_sizes(frames)
            self.assertIn("mixed resolutions", str(context.exception))


class MkvSelectionTest(unittest.TestCase):
    def test_stride_naming_and_count_mismatch(self):
        pose_data = {f"frame_{index:06d}": {} for index in range(25)}
        frames, info = prep.select_mkv_frames(
            pose_data, max_frames=3, stride=10, frame_count=25
        )
        self.assertEqual([frame.video_index for frame in frames], [0, 10, 20])
        self.assertEqual(
            [frame.filename for frame in frames],
            ["frame_000000.jpg", "frame_000010.jpg", "frame_000020.jpg"],
        )
        self.assertTrue(info["count_matches"])
        self.assertTrue(info["contiguous_pose_keys"])

        frames, info = prep.select_mkv_frames(
            pose_data, max_frames=5, stride=10, frame_count=12
        )
        self.assertEqual([frame.video_index for frame in frames], [0, 10])
        self.assertFalse(info["count_matches"])
        self.assertEqual(info["usable_frames"], 12)

    def test_irregular_pose_keys_follow_sorted_order(self):
        pose_data = {"frame_000000": {}, "frame_000002": {}, "frame_000004": {}}
        frames, info = prep.select_mkv_frames(
            pose_data, max_frames=10, stride=2, frame_count=3
        )
        self.assertEqual(
            [frame.key for frame in frames], ["frame_000000", "frame_000004"]
        )
        self.assertFalse(info["contiguous_pose_keys"])

    def test_invalid_stride_is_rejected(self):
        with self.assertRaises(prep.ScenePrepError):
            prep.select_mkv_frames({"frame_000000": {}}, 10, stride=0, frame_count=1)

    def test_resolve_sids_reads_text_and_shortlist_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            text_list = Path(tmp) / "scenes.txt"
            text_list.write_text(
                "# comment\n8e6ff28354\n578511c8a9\n\n8e6ff28354\n", encoding="utf-8"
            )
            args = prep.build_arg_parser().parse_args(["--list", str(text_list)])
            self.assertEqual(prep.resolve_sids(args), ["8e6ff28354", "578511c8a9"])

            json_list = Path(tmp) / "shortlist.json"
            json_list.write_text(
                json.dumps(
                    {"scenes": [{"sid": "8e6ff28354"}, {"sid": "4e0b8cbd33"}]}
                ),
                encoding="utf-8",
            )
            args = prep.build_arg_parser().parse_args(["--list", str(json_list)])
            self.assertEqual(prep.resolve_sids(args), ["8e6ff28354", "4e0b8cbd33"])


class MkvDecodeTest(unittest.TestCase):
    """Exercise the real OpenCV decoder when the module can be imported."""

    @classmethod
    def setUpClass(cls):
        try:
            cls.cv2 = prep.load_cv2()
        except prep.ScenePrepError as exc:  # pragma: no cover - environment dependent
            raise unittest.SkipTest(f"OpenCV unavailable: {exc}")

    def test_decode_selected_frames_and_probe(self):
        import cv2

        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "clip.mkv"
            writer = cv2.VideoWriter(
                str(video), cv2.VideoWriter_fourcc(*"MJPG"), 30, (64, 48)
            )
            if not writer.isOpened():
                self.skipTest("OpenCV VideoWriter cannot create mkv/MJPG here")
            try:
                for index in range(30):
                    frame = np.zeros((48, 64, 3), np.uint8)
                    frame[:, :] = (index * 8 % 256, 30, 60)
                    writer.write(frame)
            finally:
                writer.release()

            probe = prep.probe_mkv(video)
            self.assertEqual((probe["width"], probe["height"]), (64, 48))
            self.assertEqual(probe["frame_count"], 30)

            frames = [
                prep.FrameRef(
                    key=f"frame_{index:06d}",
                    filename=f"frame_{index:06d}.jpg",
                    video_index=index,
                )
                for index in (0, 10, 20)
            ]
            image_dir = Path(tmp) / "images"
            decoded = prep.decode_mkv_frames(video, frames, image_dir=image_dir)
            self.assertEqual(decoded["decoded"], 3)
            self.assertEqual(decoded["resolution"], [64, 48])
            for frame in frames:
                self.assertTrue((image_dir / frame.filename).is_file())
                self.assertEqual((frame.width, frame.height), (64, 48))

            # Frame index is preserved: later frames are "bluer".
            means = []
            for frame in frames:
                image = cv2.imread(str(image_dir / frame.filename))
                means.append(float(image[:, :, 0].mean()))
            self.assertLess(means[0], means[2])


class PointCloudTest(unittest.TestCase):
    def test_sample_points_colors_and_replacement(self):
        xyz = synthetic_point_cloud(points=10)
        points, colors, sampling = prep.sample_points(
            xyz, None, 4, np.random.default_rng(0)
        )
        self.assertEqual(points.shape, (4, 3))
        self.assertTrue(np.all(colors == 128))
        self.assertEqual(sampling["colors"], "neutral_gray")
        self.assertFalse(sampling["replacement"])

        points, colors, sampling = prep.sample_points(
            xyz, None, 25, np.random.default_rng(0)
        )
        self.assertEqual(points.shape, (25, 3))
        self.assertTrue(sampling["replacement"])

        vertex_colors = np.tile(np.array([[10, 20, 30]], np.uint8), (len(xyz), 1))
        _, colors, sampling = prep.sample_points(
            xyz, vertex_colors, 4, np.random.default_rng(0)
        )
        self.assertTrue(np.all(colors == np.array([10, 20, 30], np.uint8)))
        self.assertEqual(sampling["colors"], "vertex")

    def test_nonfinite_vertices_are_dropped(self):
        xyz = np.array([[0.0, 0.0, 0.0], [np.nan, 0.0, 0.0], [1.0, 1.0, 1.0]])
        _, _, sampling = prep.sample_points(xyz, None, 1, np.random.default_rng(0))
        self.assertEqual(sampling["dropped_nonfinite"], 1)
        self.assertEqual(sampling["source_vertices"], 2)

    def test_ply_writer_layout(self):
        points = np.array([[0.5, -1.0, 2.0], [3.0, 4.0, 5.0]], np.float32)
        colors = np.array([[1, 2, 3], [250, 251, 252]], np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "points3D.ply"
            prep.write_points3d_ply(path, points, colors)
            raw = path.read_bytes()
            header_end = raw.index(b"end_header\n") + len(b"end_header\n")
            header = raw[:header_end].decode("ascii")
            self.assertIn("format binary_little_endian 1.0", header)
            self.assertIn("element vertex 2", header)
            for prop in ("x", "y", "z", "nx", "ny", "nz"):
                self.assertIn(f"property float {prop}\n", header)
            for prop in ("red", "green", "blue"):
                self.assertIn(f"property uchar {prop}\n", header)
            self.assertEqual(len(raw) - header_end, 2 * 27)

            if HAVE_PLYFILE:
                data = PlyData.read(str(path))["vertex"]
                self.assertEqual(len(data), 2)
                np.testing.assert_allclose(
                    np.column_stack([data["x"], data["y"], data["z"]]), points
                )
                np.testing.assert_allclose(data["nx"], np.zeros(2))
                self.assertEqual(
                    np.column_stack([data["red"], data["green"], data["blue"]]).tolist(),
                    colors.tolist(),
                )

    def test_read_ply_vertices_with_and_without_colors(self):
        if not HAVE_PLYFILE:
            self.skipTest("plyfile is required by read_ply_vertices")
        points = synthetic_point_cloud(points=50)
        colors = np.tile(np.array([[11, 22, 33]], np.uint8), (len(points), 1))
        with tempfile.TemporaryDirectory() as tmp:
            colored = Path(tmp) / "colored.ply"
            plain = Path(tmp) / "plain.ply"
            write_ascii_ply(colored, points, colors)
            write_ascii_ply(plain, points)
            xyz, read_colors = prep.read_ply_vertices(colored)
            np.testing.assert_allclose(xyz, points, atol=1e-5)
            self.assertIsNotNone(read_colors)
            np.testing.assert_array_equal(read_colors, colors)
            _, read_colors = prep.read_ply_vertices(plain)
            self.assertIsNone(read_colors)


# ---------------------------------------------------------------------------
# End to end
# ---------------------------------------------------------------------------


class EndToEndTest(unittest.TestCase):
    def test_prepare_scene_writes_a_parseable_colmap_scene(self):
        if not (HAVE_PIL and HAVE_PLYFILE):
            self.skipTest("PIL and plyfile are required for the end-to-end test")
        with tempfile.TemporaryDirectory() as tmp:
            fixture = write_synthetic_scene(Path(tmp))
            args = parse_args(fixture)
            summary = prep.prepare_scene(fixture["sid"], args)

            self.assertTrue(summary["checks"]["passed"])
            self.assertEqual(summary["frames"], 3)
            self.assertEqual(summary["resolution"], [640, 480])
            self.assertEqual(summary["points"], 2000)
            self.assertEqual(summary["camera_model"], "PINHOLE")
            self.assertEqual(summary["pose_source"], "aligned_pose")
            self.assertEqual(summary["pose_convention"], "camera_to_world")
            self.assertEqual(summary["original_resolution"], [1920, 1440])
            self.assertIsNone(summary["frame_stride"])
            self.assertIsNone(summary["video"])
            self.assertAlmostEqual(summary["intrinsic"]["fx"], 500.0)
            self.assertAlmostEqual(summary["intrinsic"]["cx"], 320.0)
            self.assertAlmostEqual(summary["intrinsic"]["cy"], 240.0)
            self.assertGreater(summary["extent_m"], 3.0)

            sparse = (
                fixture["output_root"]
                / "scenes"
                / fixture["sid"]
                / "fastRecon/dense/sparse/0"
            )
            self.assertTrue((sparse / "cameras.txt").is_file())
            self.assertTrue((sparse / "images.txt").is_file())
            self.assertTrue((sparse / "points3D.ply").is_file())
            self.assertTrue((sparse / "images/frame_000000.jpg").is_file())

            camera_lines = (sparse / "cameras.txt").read_text(encoding="utf-8").splitlines()
            self.assertEqual(camera_lines[0], "# Camera list with one line of data per camera:")
            fields = camera_lines[2].split()
            self.assertEqual(fields[0], "1")
            self.assertEqual(fields[1], "PINHOLE")
            self.assertEqual(fields[2:4], ["640", "480"])
            np.testing.assert_allclose([float(v) for v in fields[4:8]], [500, 500, 320, 240])

            image_lines = (sparse / "images.txt").read_text(encoding="utf-8").splitlines()
            data_lines = image_lines[len(prep.IMAGES_HEADER):]
            self.assertEqual(len(data_lines), 6)
            parsed = [
                prep.parse_image_line(data_lines[index])
                for index in range(0, 6, 2)
            ]
            self.assertEqual([record["image_id"] for record in parsed], [1, 2, 3])
            self.assertEqual(
                [record["name"] for record in parsed],
                ["frame_000000.jpg", "frame_000025.jpg", "frame_000050.jpg"],
            )
            for index in range(1, 6, 2):
                self.assertEqual(data_lines[index], "")
            for record in parsed:
                self.assertEqual(record["camera_id"], 1)
                self.assertAlmostEqual(float(np.linalg.norm(record["qvec"])), 1.0, places=12)

            data = PlyData.read(str(sparse / "points3D.ply"))["vertex"]
            self.assertEqual(len(data), 2000)
            self.assertEqual(
                data.data.dtype.names,
                ("x", "y", "z", "nx", "ny", "nz", "red", "green", "blue"),
            )
            self.assertTrue((sparse.parent.parent.parent.parent / "scannetpp_prep_report.json").is_file())

            loader = saga_colmap_loader()
            if loader is not None:
                cameras = loader.read_intrinsics_text(str(sparse / "cameras.txt"))
                self.assertIn(1, cameras)
                self.assertEqual(cameras[1].model, "PINHOLE")
                self.assertEqual((cameras[1].width, cameras[1].height), (640, 480))
                np.testing.assert_allclose(cameras[1].params, [500, 500, 320, 240])
                images = loader.read_extrinsics_text(str(sparse / "images.txt"))
                self.assertEqual(sorted(images), [1, 2, 3])
                self.assertEqual(images[1].name, "frame_000000.jpg")
                np.testing.assert_allclose(images[1].tvec, parsed[0]["tvec"], atol=1e-12)

    def test_dry_run_writes_nothing(self):
        if not (HAVE_PIL and HAVE_PLYFILE):
            self.skipTest("PIL and plyfile are required for the dry-run test")
        with tempfile.TemporaryDirectory() as tmp:
            fixture = write_synthetic_scene(Path(tmp))
            args = parse_args(fixture, extra=["--dry-run"])
            summary = prep.prepare_scene(fixture["sid"], args)
            self.assertTrue(summary["dry_run"])
            self.assertEqual(summary["frames"], 3)
            self.assertFalse(fixture["output_root"].exists())

    def test_prepare_scene_rejects_broken_pose(self):
        if not (HAVE_PIL and HAVE_PLYFILE):
            self.skipTest("PIL and plyfile are required for the failure test")
        with tempfile.TemporaryDirectory() as tmp:
            fixture = write_synthetic_scene(Path(tmp))
            pose_path = fixture["scene_dir"] / "iphone/pose_intrinsic_imu.json"
            pose_data = json.loads(pose_path.read_text(encoding="utf-8"))
            broken = np.array(pose_data["frame_000000"]["aligned_pose"], dtype=np.float64)
            broken[:3, :3] = broken[:3, :3] @ np.diag([1.05, 0.98, 1.0])
            pose_data["frame_000000"]["aligned_pose"] = broken.tolist()
            pose_path.write_text(json.dumps(pose_data), encoding="utf-8")

            args = parse_args(fixture, extra=["--dry-run"])
            with self.assertRaises(prep.ScenePrepError) as context:
                prep.prepare_scene(fixture["sid"], args)
            self.assertIn("orthonormal", str(context.exception))
            self.assertEqual(len(context.exception.diagnostics), 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
