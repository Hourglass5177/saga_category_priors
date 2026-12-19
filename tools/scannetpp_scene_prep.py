#!/usr/bin/env python3
"""Build a SAGA-compatible COLMAP scene from a ScanNet++ iPhone capture.

The SAGA pipeline expects, for every scene::

    <output>/scenes/<sid>/fastRecon/dense/sparse/0/cameras.txt
    <output>/scenes/<sid>/fastRecon/dense/sparse/0/images.txt
    <output>/scenes/<sid>/fastRecon/dense/sparse/0/points3D.ply
    <output>/scenes/<sid>/fastRecon/dense/sparse/0/images/<frame>.jpg

ScanNet++ ships per-frame ``pose`` / ``intrinsic`` in
``iphone/pose_intrinsic_imu.json`` but no COLMAP model, so this tool
synthesises the three text/binary files and decodes the RGB frames.

Image source (mkv first)
------------------------
The primary source is ``iphone/rgb.mkv`` decoded with OpenCV: it exists for
every capture, including the mesh + annotation scenes used downstream (none
of those have rendered jpgs).  ``<rendered-root>/<sid>/rgb/*.jpg`` is used
only when it already contains jpgs (a faster path for the scenes that have
them).  Frames are decoded sequentially and every ``--frame-stride``-th
decoded frame is kept (default 10), up to ``--max-frames``.

Frame -> pose mapping: ScanNet++ encodes ``rgb.mkv`` in the same order as the
pose json, so the i-th decoded video frame corresponds to the i-th sorted
``frame_XXXXXX`` key (the output file name is that key, e.g.
``frame_000010.jpg``).  This is verified, not assumed silently: the video
frame count reported by OpenCV is compared with the number of pose keys and
a mismatch is reported and truncated to the common prefix.  If the counts
differ the mapping is only a prefix hypothesis; the report says so.

OpenCV is not installed in the shared venv on the L40.  ``load_cv2()``
therefore tries the normal import, then ``--cv2-path`` / the
``SCANNETPP_CV2_PATH`` environment variable, then a small list of known
local fallbacks (the uv wheel cache and the category-relations runtime dir).
The chosen module is recorded in the JSON summary.

Pose convention (measured on the archive, not assumed)
------------------------------------------------------
The task brief assumed ``pose`` is world->camera.  On the archive both
``pose`` and ``aligned_pose`` are **camera->world** 4x4 transforms: the
relative rotation ``inv(P_i) @ P_j`` of ``pose`` reproduces the relative
rotation of ``aligned_pose`` to ~1e-8, while reading either one as
world->camera does not.  ``aligned_pose`` lives in the scan/mesh frame
(camera centres fall inside the mesh bounding box); ``pose`` lives in the
ARKit world frame.  Because ``points3D`` is sampled from the scan mesh, the
emitted world->camera matrices must come from ``inv(aligned_pose)``.
``--pose-source auto`` probes the four (source, convention) candidates
against the actual point cloud and chooses the one whose camera centres land
inside the cloud bounding box (then distance plausibility, then frustum
coverage); this matters because a *wrong* frame far enough away can make the
whole cloud project into the image.  ``--pose-source`` / ``--pose-convention``
force a choice.

Why the self-check is a geometric proxy
---------------------------------------
ScanNet++ provides poses and intrinsics but no COLMAP feature tracks, i.e.
no ground-truth 2D-3D correspondences, so a *true* reprojection error cannot
be measured.  Instead the gate verifies that the generated scene is
geometrically self-consistent:

* every emitted rotation is a rotation: ``||R^T R - I||_F < 1e-3`` and
  ``|det(R) - 1| < 1e-3``;
* the sampled cloud is actually covered by the selected cameras: at least
  30% of the check points project inside at least one image
  (per-frame visibility is reported as supplementary information; a single
  room-sized cloud is naturally visible in only a fraction of the frames);
* the median camera-centre distance to the cloud centroid is 0.5-20 m and no
  camera is farther than 20 m (a camera passing closer than 0.5 m is fine on
  small scenes, so the lower bound applies to the median);
* serialising the pose into ``images.txt`` and parsing it back changes any
  pixel projection of a visible point by less than
  ``--max-reprojection-px``.

A pose in the wrong frame, a non-rigid rotation or a cloud no camera sees
therefore fails loudly instead of silently producing an untrainable scene.
Diagnostics for the first three frames are printed on failure.

Format details (matched to the existing template scene)
-------------------------------------------------------
* ``cameras.txt``: one ``PINHOLE`` camera, id 1, ``fx fy cx cy``.  If the
  per-frame intrinsics differ, the first frame is used and the variation is
  reported.
* ``images.txt``: two lines per image, ``IMAGE_ID QW QX QY QZ TX TY TZ
  CAMERA_ID NAME`` followed by an empty ``POINTS2D[]`` line.  Quaternions are
  COLMAP ``qw qx qy qz``; extrinsics are world->camera.  ``NAME`` is the bare
  file name because SAGA reads ``images.txt`` with ``--images_path`` pointing
  at ``sparse/0/images`` (the template scene does the same; a leading
  ``images/`` would resolve to ``sparse/0/images/images/...``).  Use
  ``--image-name-prefix images/`` if a downstream tool wants the prefix.
* ``points3D.ply``: binary little-endian ``x y z nx ny nz red green blue``
  (the template and SAGA's ``fetchPly`` require normals; they are zero here).
  Vertex colours are kept when the source PLY has them (the ScanNet++ mesh
  does); ``pxp_planes/planes.ply`` has no vertex colour, so neutral grey is
  written and reported.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

# --------------------------------------------------------------------------
# Defaults / thresholds
# --------------------------------------------------------------------------

DEFAULT_RAW_ROOT = Path("/mnt/3dgs-archive/scannetpp_raw")
DEFAULT_RENDERED_ROOT = Path("/home/hust/scannetpp_batch/pxp_rendered")
DEFAULT_OUTPUT = Path("scannetpp_prepared")

SPARSE_SUBDIR = Path("fastRecon/dense/sparse/0")

#: ScanNet++ iPhone RGB is 1920x1440 and the shipped intrinsics are expressed
#: at that resolution.  Used when the principal point does not identify a
#: native size; the report then says the size was assumed.
DEFAULT_NATIVE_RESOLUTION = (1920, 1440)
NATIVE_RESOLUTION_CANDIDATES = (
    (1920, 1440),
    (1440, 1080),
    (3840, 2160),
    (4032, 3024),
)

POSE_SOURCES = ("aligned_pose", "pose")
POSE_CONVENTIONS = ("camera_to_world", "world_to_camera")
#: Preference used only to break exact score ties during auto detection.
POSE_PREFERENCE = tuple(
    (source, convention) for source in POSE_SOURCES for convention in POSE_CONVENTIONS
)

UNION_FRACTION_MIN = 0.30
CAMERA_CENTROID_DISTANCE_RANGE_M = (0.5, 20.0)
ORTHOGONALITY_TOL = 1e-3

CHECK_POINTS = 2000
PROBE_FRAMES = 8
PROBE_POINTS = 800
DEFAULT_FRAME_STRIDE = 10

CAMERAS_HEADER = (
    "# Camera list with one line of data per camera:",
    "# CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]",
)
IMAGES_HEADER = (
    "# Image list with two lines of data per image:",
    "# IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME",
    "# POINTS2D[] as (X, Y, POINT3D_ID)",
)

NEUTRAL_COLOR = np.array([128, 128, 128], dtype=np.uint8)
SID_RE = re.compile(r"^[0-9a-f]{8,16}$")
FRAME_KEY_RE = re.compile(r"^frame_(\d+)$")

#: Best-effort local fallbacks for OpenCV (it is not installed in the shared
#: venv).  ``--cv2-path`` / ``SCANNETPP_CV2_PATH`` take precedence.
CV2_FALLBACK_HINTS = (
    Path("/home/hust/3dgs-research/runtime/category-relations/extra-dev2"),
    Path("/home/hust/.cache/uv/archive-v0"),
)

_CV2_MODULE = None
_CV2_INFO: dict | None = None


class ScenePrepError(RuntimeError):
    """Raised when a scene cannot be prepared or fails a hard self-check."""

    def __init__(self, message: str, *, checks: dict | None = None,
                 diagnostics: Sequence[dict] | None = None):
        super().__init__(message)
        self.checks = checks
        self.diagnostics = list(diagnostics or ())


@dataclass
class FrameRef:
    """One RGB frame together with its pose key and source information."""

    key: str
    filename: str
    image_path: Path | None = None
    width: int | None = None
    height: int | None = None
    video_index: int | None = None


# --------------------------------------------------------------------------
# Optional OpenCV discovery
# --------------------------------------------------------------------------


def load_cv2(extra_path: str | Path | None = None):
    """Import OpenCV, probing a few local locations when it is not on sys.path.

    The shared venv does not contain opencv-python, but the machine has two
    unpacked working copies.  Returns the module and caches it.
    """

    global _CV2_MODULE, _CV2_INFO
    if _CV2_MODULE is not None:
        return _CV2_MODULE

    try:  # normal case
        import cv2  # type: ignore

        _CV2_MODULE = cv2
        _CV2_INFO = _cv2_info(cv2)
        return cv2
    except Exception as exc:  # ImportError or a broken shared library
        initial_error = exc

    candidates: list[Path] = []
    if extra_path:
        candidates.append(Path(extra_path))
    env = os.environ.get("SCANNETPP_CV2_PATH")
    if env:
        candidates.extend(Path(part) for part in env.split(os.pathsep) if part)
    for hint in CV2_FALLBACK_HINTS:
        if hint.name == "archive-v0" and hint.is_dir():
            candidates.extend(sorted(path.parent for path in hint.glob("*/cv2")))
        else:
            candidates.append(hint)

    errors: list[str] = []
    for candidate in candidates:
        parent = candidate.parent if candidate.name == "cv2" else candidate
        if not (parent / "cv2").is_dir():
            continue
        sys.path.insert(0, str(parent))
        try:
            import cv2  # type: ignore

            _CV2_MODULE = cv2
            _CV2_INFO = _cv2_info(cv2)
            return cv2
        except Exception as exc:  # bad ABI / missing shared library
            errors.append(f"{parent}: {exc}")
            try:
                sys.path.remove(str(parent))
            except ValueError:  # pragma: no cover - defensive
                pass
    details = [f"initial import: {initial_error}"]
    details.extend(errors)
    raise ScenePrepError(
        "opencv-python is required to decode iphone/rgb.mkv but cannot be "
        "imported; install it into the active environment or pass "
        f"--cv2-path / set SCANNETPP_CV2_PATH ({'; '.join(details)})"
    )


def _cv2_info(cv2) -> dict:
    return {
        "backend": "opencv",
        "version": str(getattr(cv2, "__version__", "unknown")),
        "module": str(getattr(cv2, "__file__", "unknown")),
    }


def cv2_info() -> dict | None:
    return dict(_CV2_INFO) if _CV2_INFO else None


# --------------------------------------------------------------------------
# Rotation / pose helpers (COLMAP conventions)
# --------------------------------------------------------------------------


def qvec2rotmat(qvec: Sequence[float]) -> np.ndarray:
    """Convert a COLMAP quaternion ``(qw, qx, qy, qz)`` to a rotation matrix."""

    q = np.asarray(qvec, dtype=np.float64).reshape(-1)
    if q.size != 4:
        raise ValueError(f"qvec must have 4 entries, got {q.size}")
    norm = np.linalg.norm(q)
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError("qvec must be finite and non-zero")
    w, x, y, z = q / norm
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def rotmat2qvec(R: np.ndarray) -> np.ndarray:
    """Convert a rotation matrix to a COLMAP quaternion with ``qw >= 0``.

    This is the same eigen-decomposition used by COLMAP's
    ``rotation_matrix_to_quaternion`` (and by the SAGA legacy helper), so the
    round trip through ``images.txt`` is well defined for every rotation.
    """

    R = np.asarray(R, dtype=np.float64)
    if R.shape != (3, 3):
        raise ValueError(f"rotation must be 3x3, got {R.shape}")
    Rxx, Ryx, Rzx, Rxy, Ryy, Rzy, Rxz, Ryz, Rzz = R.flat
    K = (
        np.array(
            [
                [Rxx - Ryy - Rzz, 0.0, 0.0, 0.0],
                [Ryx + Rxy, Ryy - Rxx - Rzz, 0.0, 0.0],
                [Rzx + Rxz, Rzy + Ryz, Rzz - Rxx - Ryy, 0.0],
                [Ryz - Rzy, Rzx - Rxz, Rxy - Ryx, Rxx + Ryy + Rzz],
            ]
        )
        / 3.0
    )
    eigvals, eigvecs = np.linalg.eigh(K)
    qvec = eigvecs[[3, 0, 1, 2], np.argmax(eigvals)]
    if qvec[0] < 0:
        qvec = -qvec
    return qvec


def rotation_orthogonality_error(R: np.ndarray) -> float:
    """Return ``||R^T R - I||_F`` for a 3x3 matrix."""

    R = np.asarray(R, dtype=np.float64)
    if R.shape != (3, 3):
        raise ValueError(f"rotation must be 3x3, got {R.shape}")
    return float(np.linalg.norm(R.T @ R - np.eye(3)))


def as_pose_matrix(value, *, context: str = "pose") -> np.ndarray:
    """Validate a JSON 4x4 pose and return it as float64."""

    try:
        matrix = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:  # pragma: no cover - defensive
        raise ScenePrepError(f"{context} is not numeric: {exc}") from exc
    if matrix.shape != (4, 4):
        raise ScenePrepError(f"{context} must be 4x4, got {matrix.shape}")
    if not np.isfinite(matrix).all():
        raise ScenePrepError(f"{context} contains non-finite values")
    if not np.allclose(matrix[3], (0.0, 0.0, 0.0, 1.0), atol=1e-6):
        raise ScenePrepError(f"{context} bottom row is not [0, 0, 0, 1]: {matrix[3]}")
    return matrix


def as_intrinsic_matrix(value, *, context: str = "intrinsic") -> np.ndarray:
    """Validate a JSON 3x3 intrinsic matrix."""

    try:
        matrix = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:  # pragma: no cover - defensive
        raise ScenePrepError(f"{context} is not numeric: {exc}") from exc
    if matrix.shape != (3, 3):
        raise ScenePrepError(f"{context} must be 3x3, got {matrix.shape}")
    if not np.isfinite(matrix).all():
        raise ScenePrepError(f"{context} contains non-finite values")
    if matrix[2, 2] == 0 or matrix[0, 0] <= 0 or matrix[1, 1] <= 0:
        raise ScenePrepError(
            "intrinsic must have positive fx/fy and non-zero K[2,2]: "
            f"{matrix.tolist()}"
        )
    return matrix


def w2c_from_pose(matrix, convention: str, *, context: str = "pose") -> np.ndarray:
    """Return the world->camera matrix for a stored 4x4 pose."""

    pose = as_pose_matrix(matrix, context=context)
    if convention == "camera_to_world":
        matrix = np.linalg.inv(pose)
    elif convention == "world_to_camera":
        matrix = pose.copy()
    else:
        raise ValueError(f"unknown pose convention: {convention!r}")
    if not np.allclose(matrix[3], (0.0, 0.0, 0.0, 1.0), atol=1e-6):
        raise ScenePrepError(f"inverted {context} has an invalid bottom row")
    return matrix


# --------------------------------------------------------------------------
# Intrinsics
# --------------------------------------------------------------------------


def intrinsic_params(K: np.ndarray) -> dict:
    K = np.asarray(K, dtype=np.float64)
    return {
        "fx": float(K[0, 0]),
        "fy": float(K[1, 1]),
        "cx": float(K[0, 2]),
        "cy": float(K[1, 2]),
    }


def infer_original_size(
    K: np.ndarray,
    image_size: tuple[int, int],
    override: tuple[int, int] | None = None,
    candidates: Sequence[tuple[int, int]] = NATIVE_RESOLUTION_CANDIDATES,
) -> tuple[tuple[int, int], str]:
    """Infer the resolution at which ``K`` was expressed.

    Returns ``(original_size, source)``.  The principal point being close to
    the centre of a canonical resolution is the signal; when no candidate
    matches, ScanNet++'s documented 1920x1440 is assumed and ``source`` says
    so.
    """

    width, height = int(image_size[0]), int(image_size[1])
    if width <= 0 or height <= 0:
        raise ScenePrepError(f"invalid image size: {image_size}")
    if override is not None:
        ow, oh = int(override[0]), int(override[1])
        if ow <= 0 or oh <= 0:
            raise ScenePrepError(f"invalid --orig-size: {override}")
        return (ow, oh), "cli"

    if (width, height) in candidates:
        return (width, height), "image_matches_native"

    aspect = width / height
    cx, cy = float(K[0, 2]), float(K[1, 2])
    best: tuple[float, tuple[int, int]] | None = None
    for cw, ch in candidates:
        if abs(cw / ch - aspect) / aspect > 0.02:
            continue
        offset = abs(cx / cw - 0.5) + abs(cy / ch - 0.5)
        if abs(cx / cw - 0.5) <= 0.06 and abs(cy / ch - 0.5) <= 0.06:
            if best is None or offset < best[0]:
                best = (offset, (cw, ch))
    if best is not None:
        return best[1], f"principal_point_matches_{best[1][0]}x{best[1][1]}"

    return DEFAULT_NATIVE_RESOLUTION, "assumed_1920x1440"


def scale_intrinsic(
    K: np.ndarray, original_size: tuple[int, int], image_size: tuple[int, int]
) -> tuple[np.ndarray, float, float]:
    """Scale ``K`` from the original resolution to the actual image size."""

    K = np.asarray(K, dtype=np.float64)
    ow, oh = int(original_size[0]), int(original_size[1])
    width, height = int(image_size[0]), int(image_size[1])
    if ow <= 0 or oh <= 0:
        raise ScenePrepError(f"invalid original size: {original_size}")
    sx = width / ow
    sy = height / oh
    scaled = K.copy()
    scaled[0, :] *= sx
    scaled[1, :] *= sy
    return scaled, sx, sy


def validate_scaled_intrinsic(
    params: dict, image_size: tuple[int, int], *, tolerance: float = 1.0
) -> None:
    """Reject intrinsics that cannot belong to the target image."""

    width, height = image_size
    fx, fy = params["fx"], params["fy"]
    cx, cy = params["cx"], params["cy"]
    if not (np.isfinite(fx) and np.isfinite(fy) and fx > 0 and fy > 0):
        raise ScenePrepError(f"invalid focal length after scaling: fx={fx}, fy={fy}")
    if not (-tolerance <= cx <= width + tolerance):
        raise ScenePrepError(
            f"principal point cx={cx:.3f} is outside the {width}px image; "
            "the original resolution guess is probably wrong (use --orig-size)"
        )
    if not (-tolerance <= cy <= height + tolerance):
        raise ScenePrepError(
            f"principal point cy={cy:.3f} is outside the {height}px image; "
            "the original resolution guess is probably wrong (use --orig-size)"
        )


# --------------------------------------------------------------------------
# Data discovery
# --------------------------------------------------------------------------


def scene_directory(raw_root: Path, sid: str) -> Path:
    """Resolve ``<raw_root>/data/<sid>`` (also tolerating ``<raw_root>/<sid>``)."""

    raw_root = Path(raw_root)
    candidate = raw_root / "data" / sid
    if candidate.is_dir():
        return candidate
    alternate = raw_root / sid
    if alternate.is_dir():
        return alternate
    return candidate


def load_pose_intrinsic(path: Path) -> dict:
    """Load and sanity-check ``pose_intrinsic_imu.json``."""

    path = Path(path)
    if not path.is_file():
        raise ScenePrepError(f"pose/intrinsic file not found: {path}")
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise ScenePrepError(f"cannot read {path}: {exc}") from exc
    if not isinstance(data, dict) or not data:
        raise ScenePrepError(f"{path} is not a non-empty JSON object")
    return data


def frame_key_for(image_path: Path) -> str:
    return Path(image_path).stem


def select_rendered_frames(
    pose_data: dict, rgb_dir: Path, max_frames: int
) -> tuple[list[FrameRef], list[str]]:
    """Pick the first ``max_frames`` jpgs that (a) exist and (b) have a pose."""

    rgb_dir = Path(rgb_dir)
    files = sorted(p for p in rgb_dir.glob("*.jpg") if p.is_file())
    frames: list[FrameRef] = []
    skipped: list[str] = []
    for path in files:
        key = frame_key_for(path)
        if key not in pose_data:
            skipped.append(path.name)
            continue
        frames.append(FrameRef(key=key, filename=path.name, image_path=path))
        if len(frames) >= max_frames:
            break
    return frames, skipped


def pose_keys(pose_data: dict) -> list[str]:
    """Sorted ``frame_XXXXXX`` keys of a pose json."""

    keys = sorted(key for key in pose_data if FRAME_KEY_RE.match(str(key)))
    return keys


def select_mkv_frames(
    pose_data: dict,
    max_frames: int,
    stride: int = DEFAULT_FRAME_STRIDE,
    frame_count: int | None = None,
    spread: bool = False,
) -> tuple[list[FrameRef], dict]:
    """Select every ``stride``-th video frame that has a pose key.

    ``spread``: ignore ``stride`` and take ``max_frames`` frames evenly spaced over the
    whole video (first and last included), so the frames cover the full capture.

    The i-th decoded video frame is mapped to the i-th sorted pose key; when
    the video frame count disagrees with the pose count only the common
    prefix is used and the mismatch is reported.
    """

    if stride <= 0:
        raise ScenePrepError(f"--frame-stride must be positive, got {stride}")
    keys = pose_keys(pose_data)
    if not keys:
        raise ScenePrepError("pose json has no frame_XXXXXX keys")
    pose_count = len(keys)
    usable = pose_count
    count_matches: bool | None = None
    if frame_count is not None and frame_count > 0:
        count_matches = frame_count == pose_count
        usable = min(pose_count, frame_count)
    if spread:
        indices = sorted(set(np.linspace(0, usable - 1, max_frames).round().astype(int).tolist()))
    else:
        indices = list(range(0, usable, stride))[:max_frames]
    frames = [
        FrameRef(
            key=keys[index],
            filename=f"{keys[index]}.jpg",
            video_index=index,
        )
        for index in indices
    ]
    info = {
        "video_frames": frame_count,
        "pose_frames": pose_count,
        "usable_frames": usable,
        "count_matches": count_matches,
        "contiguous_pose_keys": pose_count == int(FRAME_KEY_RE.match(keys[-1]).group(1)) + 1,
        "stride": stride,
        **({"spread": True} if spread else {}),
        "selected_indices": indices,
        "mapping": "i-th decoded video frame <-> i-th sorted pose key",
    }
    return frames, info


def probe_mkv(mkv_path: Path) -> dict:
    """Return width/height/frame_count/fps for ``rgb.mkv`` using OpenCV."""

    cv2 = load_cv2()
    mkv_path = Path(mkv_path)
    if not mkv_path.is_file():
        raise ScenePrepError(f"rgb video not found: {mkv_path}")
    cap = cv2.VideoCapture(str(mkv_path))
    if not cap.isOpened():
        raise ScenePrepError(f"cannot open {mkv_path} with OpenCV")
    try:
        width = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
        height = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        count = int(round(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
    finally:
        cap.release()
    if width <= 0 or height <= 0:
        raise ScenePrepError(f"cannot read frame size from {mkv_path}")
    return {
        "width": width,
        "height": height,
        "frame_count": count if count > 0 else None,
        "fps": fps if fps > 0 else None,
    }


def decode_mkv_frames(
    mkv_path: Path,
    frames: Sequence[FrameRef],
    image_dir: Path | None = None,
) -> dict:
    """Decode the selected frames sequentially (and optionally write jpgs).

    Skipped frames are consumed with ``grab()`` so only the selected ones are
    actually decoded.  The returned dict records how many frames were decoded
    and the observed resolution.
    """

    cv2 = load_cv2()
    if not frames:
        raise ScenePrepError("no frames selected for decoding")
    mkv_path = Path(mkv_path)
    cap = cv2.VideoCapture(str(mkv_path))
    if not cap.isOpened():
        raise ScenePrepError(f"cannot open {mkv_path} with OpenCV")
    if image_dir is not None:
        image_dir = Path(image_dir)
        image_dir.mkdir(parents=True, exist_ok=True)
    current = 0
    decoded = 0
    sizes: set[tuple[int, int]] = set()
    try:
        for frame in frames:
            target = frame.video_index
            if target is None:
                raise ScenePrepError(f"frame {frame.key} has no video index")
            while current < target:
                if not cap.grab():
                    raise ScenePrepError(
                        f"{mkv_path} ended while seeking to frame {target}"
                    )
                current += 1
            ok, image = cap.read()
            if not ok or image is None:
                raise ScenePrepError(
                    f"failed to decode video frame {target} ({frame.key})"
                )
            current += 1
            height, width = image.shape[:2]
            frame.width, frame.height = int(width), int(height)
            sizes.add((int(width), int(height)))
            decoded += 1
            if image_dir is not None:
                destination = image_dir / frame.filename
                written = cv2.imwrite(
                    str(destination), image, [cv2.IMWRITE_JPEG_QUALITY, 95]
                )
                if not written:
                    raise ScenePrepError(f"failed to write {destination}")
                frame.image_path = destination
    finally:
        cap.release()
    if len(sizes) != 1:
        raise ScenePrepError(f"decoded frames have mixed resolutions: {sorted(sizes)}")
    return {
        "decoded": decoded,
        "resolution": list(next(iter(sizes))) if sizes else None,
    }


def read_image_size(path: Path) -> tuple[int, int]:
    from PIL import Image

    try:
        with Image.open(path) as image:
            width, height = image.size
    except OSError as exc:
        raise ScenePrepError(f"cannot read image {path}: {exc}") from exc
    if width <= 0 or height <= 0:
        raise ScenePrepError(f"invalid image dimensions for {path}: {width}x{height}")
    return int(width), int(height)


def ensure_consistent_image_sizes(frames: Sequence[FrameRef]) -> tuple[int, int]:
    """Read every selected image header and require a single resolution."""

    sizes: dict[tuple[int, int], list[str]] = {}
    for frame in frames:
        if frame.image_path is None:
            continue
        size = read_image_size(frame.image_path)
        frame.width, frame.height = size
        sizes.setdefault(size, []).append(frame.filename)
    if not sizes:
        raise ScenePrepError("no readable RGB frames were selected")
    if len(sizes) > 1:
        detail = ", ".join(
            f"{size}: {names[:3]}{'...' if len(names) > 3 else ''}"
            for size, names in sizes.items()
        )
        raise ScenePrepError(f"selected images have mixed resolutions ({detail})")
    return next(iter(sizes))


# --------------------------------------------------------------------------
# Point cloud
# --------------------------------------------------------------------------


def choose_point_source(scene_dir: Path, planes_root: Path, sid: str) -> tuple[Path, str]:
    """Prefer the aligned ScanNet++ mesh, fall back to the pxp plane cloud."""

    mesh = Path(scene_dir) / "scans/mesh_aligned_0.05.ply"
    if mesh.is_file():
        return mesh, "scannetpp_mesh"
    planes = Path(planes_root) / sid / "planes.ply"
    if planes.is_file():
        return planes, "pxp_planes"
    raise ScenePrepError(
        f"no point source for {sid}: neither {mesh} nor {planes} exists"
    )


def read_ply_vertices(path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    """Read vertex positions and optional vertex colours from a PLY file.

    Only the ``vertex`` element is materialised; faces are ignored.  This
    keeps the 100+ MB ScanNet++ meshes manageable.
    """

    try:
        from plyfile import PlyData
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ScenePrepError("plyfile is required to read the source point cloud") from exc
    path = Path(path)
    if not path.is_file():
        raise ScenePrepError(f"point cloud not found: {path}")
    try:
        ply = PlyData.read(str(path), mmap="r")
        vertex = ply["vertex"]
        names = set(vertex.data.dtype.names or ())
        missing = {"x", "y", "z"} - names
        if missing:
            raise ScenePrepError(f"{path} has no vertex properties {sorted(missing)}")
        xyz = np.column_stack(
            [np.asarray(vertex[axis], dtype=np.float64) for axis in ("x", "y", "z")]
        ).astype(np.float32)
        colors: np.ndarray | None = None
        if {"red", "green", "blue"} <= names:
            colors = np.column_stack(
                [np.asarray(vertex[axis]) for axis in ("red", "green", "blue")]
            ).astype(np.uint8)
    except ScenePrepError:
        raise
    except Exception as exc:  # plyfile raises its own exception types
        raise ScenePrepError(f"cannot read {path}: {exc}") from exc
    if len(xyz) == 0:
        raise ScenePrepError(f"{path} contains no vertices")
    return xyz, colors


def sample_points(
    xyz: np.ndarray,
    colors: np.ndarray | None,
    count: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Randomly sample ``count`` vertices (without replacement when possible)."""

    xyz = np.asarray(xyz, dtype=np.float32)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ScenePrepError(f"vertex array must be (N, 3), got {xyz.shape}")
    if count <= 0:
        raise ScenePrepError(f"--points must be positive, got {count}")

    finite = np.isfinite(xyz).all(axis=1)
    dropped = int((~finite).sum())
    if dropped:
        xyz = xyz[finite]
        if colors is not None:
            colors = np.asarray(colors)[finite]
    if len(xyz) == 0:
        raise ScenePrepError("point cloud has no finite vertices")

    replace = count > len(xyz)
    indices = rng.choice(len(xyz), size=count, replace=replace)
    points = xyz[indices].astype(np.float32)
    if colors is None or len(colors) != len(xyz):
        point_colors = np.tile(NEUTRAL_COLOR, (count, 1))
        color_source = "neutral_gray"
    else:
        point_colors = np.asarray(colors, dtype=np.uint8)[indices]
        color_source = "vertex"
    sampling = {
        "source_vertices": int(len(xyz)),
        "sampled": int(count),
        "replacement": bool(replace),
        "dropped_nonfinite": dropped,
        "colors": color_source,
    }
    return points, point_colors, sampling


def write_points3d_ply(path: Path, points: np.ndarray, colors: np.ndarray) -> None:
    """Write a binary PLY with the same vertex layout as the template scene."""

    points = np.asarray(points, dtype=np.float32)
    colors = np.asarray(colors, dtype=np.uint8)
    if points.shape != colors.shape or points.shape[1] != 3:
        raise ValueError("points and colors must both be (N, 3)")
    dtype = [
        ("x", "<f4"),
        ("y", "<f4"),
        ("z", "<f4"),
        ("nx", "<f4"),
        ("ny", "<f4"),
        ("nz", "<f4"),
        ("red", "u1"),
        ("green", "u1"),
        ("blue", "u1"),
    ]
    vertices = np.zeros(len(points), dtype=dtype)
    vertices["x"], vertices["y"], vertices["z"] = points.T
    vertices["nx"] = 0.0
    vertices["ny"] = 0.0
    vertices["nz"] = 0.0
    vertices["red"], vertices["green"], vertices["blue"] = colors.T

    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {len(points)}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property float nx\n"
        "property float ny\n"
        "property float nz\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    )
    path = Path(path)
    with path.open("wb") as handle:
        handle.write(header.encode("ascii"))
        vertices.tofile(handle)


# --------------------------------------------------------------------------
# COLMAP text files
# --------------------------------------------------------------------------


def write_cameras_txt(
    path: Path, image_size: tuple[int, int], params: dict, camera_id: int = 1
) -> None:
    width, height = int(image_size[0]), int(image_size[1])
    line = (
        f"{camera_id} PINHOLE {width} {height} "
        f"{params['fx']:.17g} {params['fy']:.17g} "
        f"{params['cx']:.17g} {params['cy']:.17g}"
    )
    Path(path).write_text("\n".join((*CAMERAS_HEADER, line)) + "\n", encoding="utf-8")


def format_image_line(
    image_id: int, qvec: Sequence[float], tvec: Sequence[float],
    camera_id: int, name: str,
) -> str:
    values = [*qvec, *tvec]
    if len(values) != 7:
        raise ValueError("an image record needs 4 quaternion + 3 translation values")
    numbers = " ".join(f"{float(value):.17g}" for value in values)
    return f"{int(image_id)} {numbers} {int(camera_id)} {name}"


def parse_image_line(line: str) -> dict:
    parts = line.split()
    if len(parts) < 10:
        raise ValueError(f"not a COLMAP image line: {line!r}")
    return {
        "image_id": int(parts[0]),
        "qvec": np.array([float(v) for v in parts[1:5]], dtype=np.float64),
        "tvec": np.array([float(v) for v in parts[5:8]], dtype=np.float64),
        "camera_id": int(parts[8]),
        "name": " ".join(parts[9:]),
    }


def write_images_txt(path: Path, records: Iterable[tuple[int, np.ndarray, np.ndarray, int, str]]) -> None:
    lines = list(IMAGES_HEADER)
    for image_id, qvec, tvec, camera_id, name in records:
        lines.append(format_image_line(image_id, qvec, tvec, camera_id, name))
        lines.append("")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------
# Projection and self-checks
# --------------------------------------------------------------------------


def project_points(
    points: np.ndarray, w2c: np.ndarray, K: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project world points to pixels; returns ``(u, v, z)`` with z in camera."""

    points = np.asarray(points, dtype=np.float64)
    R = w2c[:3, :3]
    t = w2c[:3, 3]
    camera = points @ R.T + t
    z = camera[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = K[0, 0] * camera[:, 0] / z + K[0, 2]
        v = K[1, 1] * camera[:, 1] / z + K[1, 2]
    return u, v, z


def in_image_mask(
    u: np.ndarray, v: np.ndarray, z: np.ndarray, image_size: tuple[int, int]
) -> np.ndarray:
    width, height = image_size
    return (
        np.isfinite(u)
        & np.isfinite(v)
        & (z > 1e-6)
        & (u >= 0)
        & (u < width)
        & (v >= 0)
        & (v < height)
    )


def frustum_union_fraction(
    points: np.ndarray,
    w2c_matrices: Sequence[np.ndarray],
    K: np.ndarray,
    image_size: tuple[int, int],
) -> float:
    """Fraction of points projecting inside at least one image."""

    points = np.asarray(points, dtype=np.float64)
    if len(points) == 0:
        return 0.0
    union = np.zeros(len(points), dtype=bool)
    for w2c in w2c_matrices:
        u, v, z = project_points(points, w2c, K)
        union |= in_image_mask(u, v, z, image_size)
    return float(union.mean())


def pose_roundtrip_max_px(
    points: np.ndarray,
    w2c_matrices: Sequence[np.ndarray],
    K: np.ndarray,
    image_size: tuple[int, int],
) -> float:
    """Max pixel drift from formatting a pose and parsing it back.

    Only points that are actually visible in the image are compared: points
    near the camera plane amplify sub-pixel pose differences into huge
    numbers without telling us anything about the serialisation.
    """

    points = np.asarray(points, dtype=np.float64)
    if len(points) == 0:
        return 0.0
    max_error = 0.0
    for w2c in w2c_matrices:
        qvec = rotmat2qvec(w2c[:3, :3])
        line = format_image_line(1, qvec, w2c[:3, 3], 1, "frame.jpg")
        parsed = parse_image_line(line)
        restored = np.eye(4)
        restored[:3, :3] = qvec2rotmat(parsed["qvec"])
        restored[:3, 3] = parsed["tvec"]
        u1, v1, z1 = project_points(points, w2c, K)
        visible = in_image_mask(u1, v1, z1, image_size)
        if not visible.any():
            continue
        u2, v2, _ = project_points(points, restored, K)
        error = max(
            float(np.max(np.abs(u1[visible] - u2[visible]))),
            float(np.max(np.abs(v1[visible] - v2[visible]))),
        )
        max_error = max(max_error, error)
    return float(max_error)


def choose_pose_config(
    pose_data: dict,
    frames: Sequence[FrameRef],
    points: np.ndarray,
    K: np.ndarray,
    image_size: tuple[int, int],
    source: str = "auto",
    convention: str = "auto",
) -> dict:
    """Pick the (pose source, convention) that actually projects the cloud."""

    if source not in ("auto", *POSE_SOURCES):
        raise ValueError(f"unknown pose source: {source!r}")
    if convention not in ("auto", *POSE_CONVENTIONS):
        raise ValueError(f"unknown pose convention: {convention!r}")

    sources = list(POSE_SOURCES) if source == "auto" else [source]
    conventions = list(POSE_CONVENTIONS) if convention == "auto" else [convention]
    available = [
        candidate
        for candidate in sources
        if all(candidate in pose_data[frame.key] for frame in frames)
    ]
    if not available:
        raise ScenePrepError(
            "no candidate pose field is present in every selected frame "
            f"(requested {sources})"
        )

    points = np.asarray(points, dtype=np.float64)
    probe_points = (
        points
        if len(points) <= PROBE_POINTS
        else points[np.linspace(0, len(points) - 1, PROBE_POINTS).round().astype(int)]
    )
    probe_indices = (
        np.arange(len(frames))
        if len(frames) <= PROBE_FRAMES
        else np.linspace(0, len(frames) - 1, PROBE_FRAMES).round().astype(int)
    )
    bbox_min = points.min(axis=0)
    bbox_max = points.max(axis=0)
    centroid = points.mean(axis=0)

    metrics: dict[str, dict] = {}
    for candidate in available:
        for candidate_convention in conventions:
            matrices = [
                w2c_from_pose(
                    pose_data[frames[index].key][candidate],
                    candidate_convention,
                    context=f"{candidate} of {frames[index].key}",
                )
                for index in probe_indices
            ]
            centres = np.array(
                [-matrix[:3, :3].T @ matrix[:3, 3] for matrix in matrices]
            )
            inside_bbox = np.all(
                (centres >= bbox_min) & (centres <= bbox_max), axis=1
            )
            distances = np.linalg.norm(centres - centroid, axis=1)
            key = f"{candidate}:{candidate_convention}"
            metrics[key] = {
                "union_fraction": frustum_union_fraction(
                    probe_points, matrices, K, image_size
                ),
                "median_camera_centroid_distance_m": float(np.median(distances)),
                "camera_inside_cloud_bbox_fraction": float(inside_bbox.mean()),
            }

    # Correctness signal, deliberately ordered: a pose that puts the cameras
    # inside the scanned volume is almost certainly the right frame, whereas
    # raw frustum coverage can be gamed by a wrong pose that is so far away
    # that the whole cloud collapses into the image (seen on real scenes).
    def rank(key: str) -> tuple:
        metric = metrics[key]
        distance_ok = (
            CAMERA_CENTROID_DISTANCE_RANGE_M[0]
            <= metric["median_camera_centroid_distance_m"]
            <= CAMERA_CENTROID_DISTANCE_RANGE_M[1]
        )
        return (
            round(metric["camera_inside_cloud_bbox_fraction"], 3),
            int(distance_ok),
            round(metric["union_fraction"], 9),
            -POSE_PREFERENCE.index(tuple(key.split(":"))),
        )

    best_key = max(metrics, key=rank)
    if metrics[best_key]["union_fraction"] <= 0:
        raise ScenePrepError(
            "no pose candidate projects the sampled cloud into any image "
            f"(scores: {metrics}); the point cloud and camera frame disagree"
        )
    best_source, best_convention = best_key.split(":")
    ranked = sorted(metrics.items(), key=lambda item: rank(item[0]), reverse=True)
    return {
        "source": best_source,
        "convention": best_convention,
        "auto": bool(source == "auto" or convention == "auto"),
        "probe_metrics": metrics,
        "probe_scores": {
            key: metric["union_fraction"] for key, metric in metrics.items()
        },
        "runner_up": ranked[1][0] if len(ranked) > 1 else None,
        "runner_up_score": ranked[1][1]["union_fraction"] if len(ranked) > 1 else None,
    }


def run_geometric_checks(
    points: np.ndarray,
    frames: Sequence[FrameRef],
    w2c_matrices: Sequence[np.ndarray],
    K: np.ndarray,
    image_size: tuple[int, int],
    rng: np.random.Generator,
    max_reprojection_px: float = 2.0,
    check_point_count: int = CHECK_POINTS,
) -> tuple[dict, list[dict]]:
    """Run the geometric proxy self-check; returns ``(checks, diagnostics)``."""

    points = np.asarray(points, dtype=np.float64)
    if len(points) == 0 or len(frames) == 0:
        raise ScenePrepError("cannot run geometric checks on an empty scene")
    count = min(check_point_count, len(points))
    indices = rng.choice(len(points), size=count, replace=False)
    check_points = points[indices]
    centroid = points.mean(axis=0)

    width, height = image_size
    union = np.zeros(count, dtype=bool)
    pair_inside = 0
    pair_total = 0
    per_frame_fraction: list[float] = []
    distances: list[float] = []
    orthogonality_max = 0.0
    determinant_deviation_max = 0.0
    diagnostics: list[dict] = []

    for index, (frame, w2c) in enumerate(zip(frames, w2c_matrices)):
        R = np.asarray(w2c[:3, :3], dtype=np.float64)
        orthogonality = rotation_orthogonality_error(R)
        orthogonality_max = max(orthogonality_max, orthogonality)
        determinant_deviation = abs(float(np.linalg.det(R)) - 1.0)
        determinant_deviation_max = max(determinant_deviation_max, determinant_deviation)
        centre = -R.T @ np.asarray(w2c[:3, 3], dtype=np.float64)
        distance = float(np.linalg.norm(centre - centroid))
        distances.append(distance)

        u, v, z = project_points(check_points, w2c, K)
        inside = in_image_mask(u, v, z, image_size)
        union |= inside
        fraction = float(inside.mean())
        per_frame_fraction.append(fraction)
        pair_inside += int(inside.sum())
        pair_total += int(count)

        if index < 3:
            valid_depth = z[inside]
            diagnostics.append(
                {
                    "image_id": index + 1,
                    "frame": frame.key,
                    "camera_center": [float(value) for value in centre],
                    "centroid_distance_m": distance,
                    "in_image_fraction": fraction,
                    "median_depth_m": (
                        float(np.median(valid_depth)) if valid_depth.size else None
                    ),
                    "rotation_orthogonality_error": orthogonality,
                    "pose_ok": None,  # filled below
                }
            )

    union_fraction = float(union.mean())
    pair_fraction = float(pair_inside / pair_total) if pair_total else 0.0
    distance_min, distance_max = float(min(distances)), float(max(distances))
    distance_median = float(np.median(distances))
    low, high = CAMERA_CENTROID_DISTANCE_RANGE_M
    roundtrip = pose_roundtrip_max_px(check_points, w2c_matrices, K, image_size)

    checks = {
        "passed": False,
        "rotation_orthogonality_max": orthogonality_max,
        "rotation_orthogonality_ok": bool(orthogonality_max < ORTHOGONALITY_TOL),
        "rotation_determinant_deviation_max": determinant_deviation_max,
        "rotation_determinant_ok": bool(determinant_deviation_max < ORTHOGONALITY_TOL),
        "frustum_union_fraction": union_fraction,
        "frustum_union_ok": bool(union_fraction >= UNION_FRACTION_MIN),
        "in_image_pair_fraction": pair_fraction,
        "per_frame_in_image_fraction": {
            "min": float(np.min(per_frame_fraction)),
            "median": float(np.median(per_frame_fraction)),
            "max": float(np.max(per_frame_fraction)),
        },
        "camera_centroid_distance_m": {
            "min": distance_min,
            "median": distance_median,
            "max": distance_max,
            # Scene-level check: the trajectory must sit in the room, but a
            # camera passing close to the surface centroid is physically fine
            # (seen on small ScanNet++ scenes), so the median carries the
            # lower bound while the maximum carries the upper bound.
            "ok": bool(low <= distance_median <= high and distance_max <= high),
        },
        "pose_roundtrip_reprojection_px": roundtrip,
        "pose_roundtrip_ok": bool(roundtrip < max_reprojection_px),
        "frames_checked": len(frames),
        "points_checked": count,
        "thresholds": {
            "frustum_union_fraction": UNION_FRACTION_MIN,
            "camera_centroid_distance_m": [low, high],
            "rotation_orthogonality": ORTHOGONALITY_TOL,
            "max_reprojection_px": float(max_reprojection_px),
        },
    }
    checks["passed"] = bool(
        checks["rotation_orthogonality_ok"]
        and checks["rotation_determinant_ok"]
        and checks["frustum_union_ok"]
        and checks["camera_centroid_distance_m"]["ok"]
        and checks["pose_roundtrip_ok"]
    )
    for diagnostic in diagnostics:
        diagnostic["pose_ok"] = checks["passed"]
    return checks, diagnostics


def require_checks(checks: dict, diagnostics: Sequence[dict]) -> None:
    """Raise with the first three frame diagnostics when a gate fails."""

    failures: list[str] = []
    if not checks["rotation_orthogonality_ok"]:
        failures.append(
            "pose rotation is not orthonormal "
            f"(max ||R^T R - I||_F = {checks['rotation_orthogonality_max']:.3e} "
            f">= {ORTHOGONALITY_TOL:.1e})"
        )
    if not checks["rotation_determinant_ok"]:
        failures.append(
            "pose rotation is a reflection, not a rotation "
            f"(max |det(R) - 1| = {checks['rotation_determinant_deviation_max']:.3e} "
            f">= {ORTHOGONALITY_TOL:.1e})"
        )
    if not checks["frustum_union_ok"]:
        failures.append(
            "point cloud is not covered by the cameras "
            f"(union fraction {checks['frustum_union_fraction']:.3f} < "
            f"{UNION_FRACTION_MIN:.2f}; per-frame median "
            f"{checks['per_frame_in_image_fraction']['median']:.3f})"
        )
    if not checks["camera_centroid_distance_m"]["ok"]:
        low, high = CAMERA_CENTROID_DISTANCE_RANGE_M
        failures.append(
            "camera-to-cloud-centroid distance outside "
            f"{low}-{high} m (median="
            f"{checks['camera_centroid_distance_m']['median']:.3f}, max="
            f"{checks['camera_centroid_distance_m']['max']:.3f})"
        )
    if not checks["pose_roundtrip_ok"]:
        failures.append(
            "images.txt round-trip changes projections by "
            f"{checks['pose_roundtrip_reprojection_px']:.3g} px "
            f">= {checks['thresholds']['max_reprojection_px']} px"
        )
    if failures:
        raise ScenePrepError(
            "geometric self-check failed: " + "; ".join(failures),
            checks=checks,
            diagnostics=diagnostics,
        )


# --------------------------------------------------------------------------
# Per-frame intrinsics
# --------------------------------------------------------------------------


def per_frame_intrinsic_stats(
    pose_data: dict,
    frames: Sequence[FrameRef],
    original_size: tuple[int, int],
    image_size: tuple[int, int],
    reference: dict,
) -> dict:
    """Describe how much the per-frame intrinsics differ from the first frame."""

    deviations = {"fx": 0.0, "fy": 0.0, "cx": 0.0, "cy": 0.0}
    for frame in frames:
        K = as_intrinsic_matrix(
            pose_data[frame.key]["intrinsic"], context=f"intrinsic of {frame.key}"
        )
        scaled, _, _ = scale_intrinsic(K, original_size, image_size)
        params = intrinsic_params(scaled)
        for name in deviations:
            deviations[name] = max(
                deviations[name], abs(params[name] - reference[name])
            )
    max_abs = max(deviations.values())
    return {
        "max_abs_deviation_px": max_abs,
        "by_param": deviations,
        "varies": bool(max_abs > 1e-6),
    }


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------


def materialize_images(
    frames: Sequence[FrameRef],
    image_dir: Path,
    mode: str,
) -> str:
    """Link or copy already-decoded frames into ``image_dir``."""

    image_dir = Path(image_dir)
    image_dir.mkdir(parents=True, exist_ok=True)
    if mode == "none":
        return "none"

    used = "symlink" if mode in ("auto", "symlink") else "copy"
    for frame in frames:
        if frame.image_path is None:
            raise ScenePrepError(f"frame {frame.key} has no image to materialize")
        source = Path(frame.image_path)
        destination = image_dir / frame.filename
        if destination.exists() or destination.is_symlink():
            destination.unlink()
        if mode == "copy":
            shutil.copy2(source, destination)
            continue
        try:
            destination.symlink_to(source.resolve())
        except OSError:
            # Windows without developer mode, or a filesystem without symlinks.
            shutil.copy2(source, destination)
            used = "copy_fallback"
    return used


def _json_float(value) -> float | None:
    if value is None:
        return None
    value = float(value)
    return value if np.isfinite(value) else None


# --------------------------------------------------------------------------
# Scene preparation
# --------------------------------------------------------------------------


def resolve_sids(args: argparse.Namespace) -> list[str]:
    """Resolve ``--sid`` and ``--list`` (plain text or a shortlist json)."""

    sids: list[str] = []
    if args.sid:
        sids.extend(args.sid)
    if args.list_path is not None:
        list_path = Path(args.list_path)
        if not list_path.is_file():
            raise ScenePrepError(f"--list file not found: {list_path}")
        text = list_path.read_text(encoding="utf-8")
        if list_path.suffix.lower() == ".json":
            try:
                data = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ScenePrepError(f"cannot parse {list_path}: {exc}") from exc
            if isinstance(data, dict):
                data = data.get("scenes", data.get("sids", []))
            if not isinstance(data, list):
                raise ScenePrepError(f"{list_path} has no scene list")
            for item in data:
                if isinstance(item, str):
                    sids.append(item)
                elif isinstance(item, dict) and "sid" in item:
                    sids.append(str(item["sid"]))
                else:
                    raise ScenePrepError(
                        f"{list_path} contains an unsupported scene entry: {item!r}"
                    )
        else:
            for line in text.splitlines():
                line = line.strip()
                if line and not line.startswith("#"):
                    sids.append(line)
    deduplicated: list[str] = []
    for sid in sids:
        if sid not in deduplicated:
            deduplicated.append(sid)
    return deduplicated


def validate_sid(sid: str) -> str:
    sid = str(sid).strip()
    if not SID_RE.match(sid):
        raise ScenePrepError(f"invalid ScanNet++ scene id: {sid!r}")
    return sid


def scene_seed(sid: str, salt: int = 0) -> int:
    digest = hashlib.sha256(f"{sid}:{salt}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little")


def prepare_scene(sid: str, args: argparse.Namespace, output_root: Path | None = None) -> dict:
    """Prepare one scene and return its JSON summary."""

    sid = validate_sid(sid)
    raw_root = Path(args.raw_root)
    rendered_root = Path(args.rendered_root)
    planes_root = (
        Path(args.planes_root)
        if args.planes_root is not None
        else rendered_root.parent / "pxp_planes"
    )
    output_root = Path(args.output if output_root is None else output_root)

    scene_dir = scene_directory(raw_root, sid)
    pose_path = scene_dir / "iphone/pose_intrinsic_imu.json"
    pose_data = load_pose_intrinsic(pose_path)

    warnings: list[str] = []
    rgb_dir = rendered_root / sid / "rgb"
    rendered_frames, skipped = select_rendered_frames(pose_data, rgb_dir, args.max_frames)
    if args.image_source == "rendered" and not rendered_frames:
        raise ScenePrepError(
            f"--image-source rendered but no usable jpgs under {rgb_dir}"
        )

    mkv_path = scene_dir / "iphone/rgb.mkv"
    mkv_selection: dict | None = None
    mkv_probe: dict | None = None
    decoder_info: dict | None = None
    frames: list[FrameRef]
    image_source: str

    if rendered_frames and args.image_source in ("auto", "rendered"):
        frames = rendered_frames
        image_source = "pxp_rendered"
        image_size = ensure_consistent_image_sizes(frames)
        if skipped:
            warnings.append(
                f"skipped {len(skipped)} jpg(s) without a pose entry "
                f"(e.g. {skipped[:3]})"
            )
    else:
        if not mkv_path.is_file():
            raise ScenePrepError(
                f"no RGB source for {sid}: {rgb_dir} has no usable jpgs and "
                f"{mkv_path} does not exist"
            )
        if rgb_dir.is_dir() and not rendered_frames and args.image_source == "auto":
            warnings.append(
                f"{rgb_dir} exists but contains no usable jpgs; decoded rgb.mkv"
            )
        load_cv2(args.cv2_path)
        decoder_info = cv2_info()
        mkv_probe = probe_mkv(mkv_path)
        frames, mkv_selection = select_mkv_frames(
            pose_data,
            args.max_frames,
            args.frame_stride,
            mkv_probe["frame_count"],
            spread=args.spread_frames,
        )
        if not frames:
            raise ScenePrepError(f"no usable frames selected from {mkv_path}")
        image_source = "rgb.mkv"
        first = decode_mkv_frames(mkv_path, frames[:1])
        image_size = tuple(first["resolution"])
        if mkv_probe["frame_count"] is None:
            warnings.append("OpenCV could not report the video frame count")
        elif mkv_selection["count_matches"] is False:
            warnings.append(
                "video frame count "
                f"{mkv_probe['frame_count']} != pose frames "
                f"{mkv_selection['pose_frames']}; using the "
                f"{mkv_selection['usable_frames']}-frame prefix"
            )
        if not mkv_selection["contiguous_pose_keys"]:
            warnings.append(
                "pose keys are not contiguous; the i-th video frame is mapped "
                "to the i-th sorted key"
            )
        if tuple(image_size) != (mkv_probe["width"], mkv_probe["height"]):
            warnings.append(
                "decoded frame size "
                f"{image_size[0]}x{image_size[1]} differs from OpenCV metadata "
                f"{mkv_probe['width']}x{mkv_probe['height']}; using the decoded size"
            )
    width, height = image_size

    # --- resolution / intrinsics -----------------------------------------
    first_key = frames[0].key
    K_native = as_intrinsic_matrix(
        pose_data[first_key]["intrinsic"], context=f"intrinsic of {first_key}"
    )
    original_size, original_source = infer_original_size(
        K_native, image_size, override=args.orig_size
    )
    K, scale_x, scale_y = scale_intrinsic(K_native, original_size, image_size)
    params = intrinsic_params(K)
    validate_scaled_intrinsic(params, image_size)
    if abs(scale_x - scale_y) / max(scale_x, scale_y) > 0.01:
        warnings.append(
            f"non-uniform intrinsic scaling (sx={scale_x:.6f}, sy={scale_y:.6f}); "
            "images may be cropped rather than resized"
        )
    if original_source == "assumed_1920x1440":
        warnings.append(
            "original resolution could not be inferred from the principal point; "
            "assumed 1920x1440 (pass --orig-size to override)"
        )

    intrinsic_stats = per_frame_intrinsic_stats(
        pose_data, frames, original_size, image_size, params
    )
    if intrinsic_stats["varies"]:
        warnings.append(
            "per-frame intrinsics differ by up to "
            f"{intrinsic_stats['max_abs_deviation_px']:.4f} px; "
            f"using frame {first_key}"
        )

    # --- point cloud ------------------------------------------------------
    point_path, point_kind = choose_point_source(scene_dir, planes_root, sid)
    xyz, vertex_colors = read_ply_vertices(point_path)
    rng = np.random.default_rng(args.seed if args.seed is not None else scene_seed(sid))
    points, point_colors, sampling = sample_points(
        xyz, vertex_colors, args.points, rng
    )
    if sampling["colors"] == "neutral_gray":
        warnings.append(
            f"{point_kind} has no vertex colours; neutral grey initialisation"
        )
    if sampling["replacement"]:
        warnings.append(
            f"only {sampling['source_vertices']} source vertices for "
            f"--points {args.points}; sampled with replacement"
        )

    # --- poses ------------------------------------------------------------
    pose_config = choose_pose_config(
        pose_data,
        frames,
        points,
        K,
        image_size,
        source=args.pose_source,
        convention=args.pose_convention,
    )
    if (pose_config["source"], pose_config["convention"]) != (
        "aligned_pose",
        "camera_to_world",
    ):
        warnings.append(
            "pose resolved to "
            f"{pose_config['source']}:{pose_config['convention']} "
            "(not the archive default aligned_pose:camera_to_world)"
        )
    w2c_matrices: list[np.ndarray] = []
    for frame in frames:
        w2c_matrices.append(
            w2c_from_pose(
                pose_data[frame.key][pose_config["source"]],
                pose_config["convention"],
                context=f"{pose_config['source']} of {frame.key}",
            )
        )

    # --- self-check -------------------------------------------------------
    check_rng = np.random.default_rng(
        (args.seed if args.seed is not None else scene_seed(sid)) ^ 0x5EED
    )
    checks, diagnostics = run_geometric_checks(
        points,
        frames,
        w2c_matrices,
        K,
        image_size,
        check_rng,
        max_reprojection_px=args.max_reprojection_px,
    )
    require_checks(checks, diagnostics)

    bbox_min = points.min(axis=0)
    bbox_max = points.max(axis=0)
    extent = (bbox_max - bbox_min).astype(np.float64)
    scene_out = output_root / "scenes" / sid

    summary = {
        "sid": sid,
        "frames": len(frames),
        "camera_model": "PINHOLE",
        "resolution": [int(width), int(height)],
        "points": int(len(points)),
        "extent_m": _json_float(float(extent.max())),
        "checks": checks,
        "extent_xyz_m": [_json_float(value) for value in extent],
        "original_resolution": [int(original_size[0]), int(original_size[1])],
        "original_resolution_source": original_source,
        "intrinsic": {key: _json_float(value) for key, value in params.items()},
        "intrinsic_scale": [_json_float(scale_x), _json_float(scale_y)],
        "intrinsic_source_frame": first_key,
        "intrinsic_per_frame": intrinsic_stats,
        "image_source": image_source,
        "frame_stride": int(args.frame_stride) if image_source == "rgb.mkv" else None,
        "video": (
            {
                **mkv_selection,
                "probe": mkv_probe,
                "decoder": decoder_info,
            }
            if mkv_selection is not None
            else None
        ),
        "pose_source": pose_config["source"],
        "pose_convention": pose_config["convention"],
        "pose_probe_scores": {
            key: _json_float(value) for key, value in pose_config["probe_scores"].items()
        },
        "pose_probe_metrics": {
            key: {name: _json_float(value) for name, value in metric.items()}
            for key, metric in pose_config["probe_metrics"].items()
        },
        "point_source": {
            "kind": point_kind,
            "path": str(point_path),
            "sampling": sampling,
        },
        "frames_skipped_without_pose": len(skipped),
        "scene_root": str(scene_dir),
        "output": str(scene_out),
        "dry_run": bool(args.dry_run),
        "warnings": warnings,
    }

    if args.dry_run:
        if image_source == "rgb.mkv":
            # Decode the whole selection to prove the video really contains
            # those frames (no files are written).
            decoded = decode_mkv_frames(mkv_path, frames)
            summary["decoded_frames"] = int(decoded["decoded"])
            summary["decoded_resolution"] = decoded["resolution"]
        return summary

    sparse_dir = scene_out / SPARSE_SUBDIR
    sparse_dir.mkdir(parents=True, exist_ok=True)
    write_cameras_txt(sparse_dir / "cameras.txt", image_size, params)
    records = []
    for image_id, (frame, w2c) in enumerate(zip(frames, w2c_matrices), start=1):
        qvec = rotmat2qvec(w2c[:3, :3])
        records.append(
            (
                image_id,
                qvec,
                w2c[:3, 3],
                1,
                f"{args.image_name_prefix}{frame.filename}",
            )
        )
    write_images_txt(sparse_dir / "images.txt", records)
    if image_source == "rgb.mkv":
        decoded = decode_mkv_frames(mkv_path, frames, sparse_dir / "images")
        image_mode = "decoded_from_mkv"
        summary["decoded_frames"] = int(decoded["decoded"])
    else:
        image_mode = materialize_images(
            frames, sparse_dir / "images", args.image_mode
        )
    write_points3d_ply(sparse_dir / "points3D.ply", points, point_colors)
    summary["image_mode"] = image_mode

    report_path = scene_out / "scannetpp_prep_report.json"
    report = dict(summary)
    report["frames_detail"] = [
        {
            "image_id": image_id,
            "frame": frame.key,
            "filename": frame.filename,
            "video_index": frame.video_index,
            "source": str(frame.image_path) if frame.image_path else None,
            "camera_center": [
                float(value)
                for value in (-w2c[:3, :3].T @ w2c[:3, 3])
            ],
        }
        for image_id, (frame, w2c) in enumerate(zip(frames, w2c_matrices), start=1)
    ]
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def parse_orig_size(text: str) -> tuple[int, int]:
    match = re.fullmatch(r"\s*(\d+)\s*[xX,]\s*(\d+)\s*", text)
    if match is None:
        raise argparse.ArgumentTypeError("expected WIDTHxHEIGHT, e.g. 1920x1440")
    return int(match.group(1)), int(match.group(2))


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert ScanNet++ iPhone captures into SAGA/COLMAP scenes.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--sid", action="append", metavar="SID",
                        help="ScanNet++ scene id (repeatable)")
    parser.add_argument("--list", dest="list_path", type=Path, metavar="FILE",
                        help="scene list: plain text (one sid per line) or a "
                             "shortlist json with a 'scenes' array")
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT,
                        help="ScanNet++ archive root (contains data/<sid>)")
    parser.add_argument("--rendered-root", type=Path, default=DEFAULT_RENDERED_ROOT,
                        help="root of the optional pxp_rendered/<sid>/rgb frames")
    parser.add_argument("--planes-root", type=Path, default=None,
                        help="root of pxp_planes/<sid>/planes.ply "
                             "(default: sibling of --rendered-root)")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                        help="output root; scenes go to <output>/scenes/<sid>/")
    parser.add_argument("--max-frames", type=int, default=300,
                        help="maximum number of frames per scene")
    parser.add_argument("--frame-stride", type=int, default=DEFAULT_FRAME_STRIDE,
                        help="keep every Nth decoded mkv frame")
    parser.add_argument("--spread-frames", action="store_true",
                        help="mkv: take --max-frames frames evenly spaced over the whole video "
                             "(--frame-stride is ignored)")
    parser.add_argument("--points", type=int, default=200000,
                        help="number of points sampled from the mesh/plane cloud")
    parser.add_argument("--max-reprojection-px", type=float, default=2.0,
                        help="pose serialisation round-trip tolerance in pixels")
    parser.add_argument("--dry-run", action="store_true",
                        help="read, decode, sample and self-check, but write nothing")
    parser.add_argument("--image-source", choices=("auto", "rendered", "mkv"),
                        default="auto",
                        help="RGB source; auto uses pxp_rendered jpgs when "
                             "present, otherwise decodes rgb.mkv")
    parser.add_argument("--image-mode", choices=("auto", "symlink", "copy", "none"),
                        default="auto",
                        help="how rendered jpgs are put into images/ "
                             "(mkv frames are always written)")
    parser.add_argument("--image-name-prefix", default="",
                        help="prefix for names in images.txt (default: none, "
                             "matching the template scene)")
    parser.add_argument("--pose-source", choices=("auto", *POSE_SOURCES),
                        default="auto", help="pose field to use")
    parser.add_argument("--pose-convention", choices=("auto", *POSE_CONVENTIONS),
                        default="auto", help="stored pose convention")
    parser.add_argument("--orig-size", type=parse_orig_size, default=None,
                        help="intrinsic resolution override, e.g. 1920x1440")
    parser.add_argument("--cv2-path", default=None,
                        help="directory containing cv2/ when OpenCV is not "
                             "importable (also SCANNETPP_CV2_PATH)")
    parser.add_argument("--seed", type=int, default=None,
                        help="sampling seed (default: derived from the scene id)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.max_frames <= 0:
        parser.error("--max-frames must be positive")
    if args.frame_stride <= 0:
        parser.error("--frame-stride must be positive")
    if args.points <= 0:
        parser.error("--points must be positive")
    if args.max_reprojection_px <= 0:
        parser.error("--max-reprojection-px must be positive")
    try:
        sids = resolve_sids(args)
    except ScenePrepError as exc:
        parser.error(str(exc))
    if not sids:
        parser.error("pass --sid <scene id> and/or --list <file>")

    failures = 0
    for sid in sids:
        try:
            summary = prepare_scene(sid, args)
            print(json.dumps(summary, ensure_ascii=False))
        except ScenePrepError as exc:
            failures += 1
            payload = {
                "sid": sid,
                "error": str(exc),
                "checks": exc.checks,
                "dry_run": bool(args.dry_run),
            }
            print(json.dumps(payload, ensure_ascii=False))
            for diagnostic in exc.diagnostics:
                print(
                    json.dumps({"sid": sid, "diagnostic": diagnostic}, ensure_ascii=False),
                    file=sys.stderr,
                )
        except Exception as exc:  # pragma: no cover - unexpected
            failures += 1
            traceback.print_exc()
            print(
                json.dumps(
                    {"sid": sid, "error": f"unexpected error: {exc!r}"},
                    ensure_ascii=False,
                )
            )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
