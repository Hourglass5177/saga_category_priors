"""Small ScanNet image/annotation inputs for the observation-correction study.

The annotation images are official filtered projections of the labelled mesh.
They are weak supervision, not manually drawn RGB masks. Zero/unknown labels
and optionally uncertain instance boundaries never become background targets.
"""
from __future__ import annotations

import argparse
from functools import lru_cache
import importlib.util
import io
import json
from pathlib import Path
import re
import zipfile


TRAIN_SCENES = ("scene0191_00", "scene0119_00")
EVALUATION_SCENES = ("scene0378_01", "scene0100_00")
SCENES = TRAIN_SCENES + EVALUATION_SCENES
DATA_ROOT = Path("/mnt/data/3dgs-research/data/scannet-2d")
OUTPUT_ROOT = Path("/mnt/data/3dgs-research/outputs/观察校正")
HOST_ROOT = Path("/home/hust/3dgs-research")
ANNOTATION_SUFFIXES = ("_2d-instance-filt.zip", "_2d-label-filt.zip")


def scene_spec(scene_id: str, *, host: bool | None = None,
               annotation_root: str | Path = DATA_ROOT) -> dict:
    """Locate the existing reconstruction without copying or modifying it."""
    if scene_id not in SCENES:
        raise ValueError(f"Scene outside this small study: {scene_id}")
    if host is None:
        host = not Path("/saga-validation/joint-instance").is_dir()
    project = (HOST_ROOT / "cloud-root/autodl-tmp/saga"
               if host else Path("/root/autodl-tmp/saga"))
    validation = HOST_ROOT / "validation" if host else Path("/saga-validation")
    training = scene_id in TRAIN_SCENES
    root = (validation / "joint-instance/train-scenes" / scene_id
            if training else project / "data/scannet-saga" / scene_id)
    annotations = Path(annotation_root) / "scans" / scene_id
    return {
        "scene_id": scene_id,
        "split": "train" if training else "evaluation",
        "official_split": "train" if training else "val",
        "scene_root": root,
        "rgb_root": root / "fastRecon/dense/sparse/0/images",
        "sparse_root": root / "fastRecon/dense/sparse/0",
        "model_root": root / "output_models",
        "gaussians": root / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply",
        "preparation": root / "scene_preparation_manifest.json",
        "evidence_root": validation / "joint-instance/evidence" / scene_id,
        "instance_zip": annotations / (scene_id + ANNOTATION_SUFFIXES[0]),
        "semantic_zip": annotations / (scene_id + ANNOTATION_SUFFIXES[1]),
        "label_map": project / "data/scannet-minimal/scannetv2-labels.combined.tsv",
        "sam_checkpoint": project / "workspace/saga/weights/sam_vit_h_4b8939.pth",
        # The training reconstructions have no old contrastive SAGA clusters.
        "has_old_saga": (root / "saga/contrastive_feature_point_cloud.ply").is_file(),
        "annotation_source": "official_filtered_mesh_projection",
    }


def evaluation_3d_spec(scene_id: str) -> dict:
    """References used only after predictions freeze, never localization inputs."""
    spec = scene_spec(scene_id, host=True)
    project = HOST_ROOT / "cloud-root/autodl-tmp/saga"
    scan = project / "data/scannet-minimal/scans" / scene_id
    result = {
        "aggregation": str(scan / (scene_id + ".aggregation.json")),
        "segments": str(scan / (scene_id + "_vh_clean_2.0.010000.segs.json")),
        "gaussian_ply": str(spec["gaussians"]),
        "usage": "offline_evaluation_only",
        "radius_m": .05,
    }
    if scene_id in TRAIN_SCENES:
        prefix = HOST_ROOT / "validation/joint-instance/targets" / scene_id
        result.update(
            mesh_mapping=str(prefix) + "-mapping.npy",
            mesh_target=str(prefix) + "-mesh.npz",
            input=str(HOST_ROOT / "validation/joint-instance/inputs-native"
                      / (scene_id + ".npz")),
            source="existing_joint_instance_evaluation",
            unknown_instance_ids=[-1],
        )
    else:
        prefix = OUTPUT_ROOT / "准备/三维参考" / scene_id
        result.update(json.loads(prefix.with_suffix(".json").read_text(encoding="utf-8")))
        result["unknown_instance_ids"] = [0, -1]
    return result


def frame_index(frame: str | int) -> int:
    """Use the original .sens frame index, never a position in a sampled list."""
    if isinstance(frame, int):
        if frame < 0:
            raise ValueError("Frame index must be nonnegative")
        return frame
    stem = Path(frame).stem
    match = re.fullmatch(r"(?:frame[-_])?(\d+)", stem)
    if match is None:
        raise ValueError(f"Unsupported ScanNet frame name: {frame}")
    return int(match.group(1))


def selected_frames(scene_id: str, count: int = 8, *, host: bool | None = None) -> list[dict]:
    """Reuse the two training selections; sample evaluation frames deterministically."""
    if count <= 0:
        raise ValueError("count must be positive")
    spec = scene_spec(scene_id, host=host)
    preparation = json.loads(spec["preparation"].read_text(encoding="utf-8"))
    frames = preparation["frame_selection"]["frames"]
    by_name = {row["filename"]: row for row in frames}
    previous = spec["evidence_root"] / "selected-views.json"
    if scene_id in TRAIN_SCENES and previous.is_file():
        names = json.loads(previous.read_text(encoding="utf-8"))["views"]
        if count != len(names):
            raise ValueError("The training view selection is frozen at eight frames")
    else:
        number = min(count, len(frames))
        indices = [int(i * (len(frames) - 1) / (number - 1))
                   for i in range(number)] if number > 1 else [0]
        names = [frames[i]["filename"] for i in indices]
    rows = []
    for name in names:
        row = by_name[name]
        index = frame_index(name)
        if int(row["frame_index"]) != index:
            raise ValueError(f"Preparation frame/name mismatch: {scene_id}/{name}")
        rgb = spec["rgb_root"] / name
        if not rgb.is_file():
            raise FileNotFoundError(rgb)
        rows.append({"name": name, "frame_index": index, "rgb": rgb,
                     "rgb_size": (int(preparation["camera"]["width"]),
                                  int(preparation["camera"]["height"]))})
    return rows


@lru_cache(maxsize=16)
def _zip_frames(path: str, modified_ns: int, size: int) -> dict[int, str]:
    del modified_ns, size  # Cache keys invalidate an archive replaced after download.
    result = {}
    with zipfile.ZipFile(path) as archive:
        for name in archive.namelist():
            if not name.lower().endswith(".png"):
                continue
            index = frame_index(name)
            if index in result:
                raise ValueError(f"Ambiguous annotation frame {index} in {path}")
            result[index] = name
    return result


def _read_annotation_image(path: Path, index: int):
    import numpy as np
    from PIL import Image

    stat = path.stat()
    frames = _zip_frames(str(path), stat.st_mtime_ns, stat.st_size)
    if index not in frames:
        raise KeyError(f"No annotation for original frame {index}: {path}")
    with zipfile.ZipFile(path) as archive:
        with Image.open(io.BytesIO(archive.read(frames[index]))) as image:
            values = np.array(image)
    if values.ndim != 2 or values.dtype.kind not in "ui":
        raise ValueError(f"Expected an integer instance/semantic image: {path}")
    return values, frames[index]


def _known_interior(instance_ids, semantic_ids, boundary_pixels: int):
    import numpy as np

    known = (instance_ids > 0) & (semantic_ids > 0)
    # Keep labels intact; only weaken supervision near projected boundaries.
    for _ in range(boundary_pixels):
        previous = known.copy()
        known[:] = False
        known[1:-1, 1:-1] = (
            previous[1:-1, 1:-1]
            & previous[:-2, 1:-1] & previous[2:, 1:-1]
            & previous[1:-1, :-2] & previous[1:-1, 2:]
            & (instance_ids[1:-1, 1:-1] == instance_ids[:-2, 1:-1])
            & (instance_ids[1:-1, 1:-1] == instance_ids[2:, 1:-1])
            & (instance_ids[1:-1, 1:-1] == instance_ids[1:-1, :-2])
            & (instance_ids[1:-1, 1:-1] == instance_ids[1:-1, 2:])
            & (semantic_ids[1:-1, 1:-1] == semantic_ids[:-2, 1:-1])
            & (semantic_ids[1:-1, 1:-1] == semantic_ids[2:, 1:-1])
            & (semantic_ids[1:-1, 1:-1] == semantic_ids[1:-1, :-2])
            & (semantic_ids[1:-1, 1:-1] == semantic_ids[1:-1, 2:])
        )
    return np.asarray(known, bool)


def load_annotation(scene_id: str, frame: str | int, rgb_size: tuple[int, int] | None = None,
                    *, annotation_root: str | Path = DATA_ROOT, boundary_pixels: int = 2,
                    allow_resize: bool = False, host: bool | None = None) -> dict:
    """Return labels in original RGB coordinates, with an explicit unknown mask.

    ``rgb_size`` is (width, height). The four selected scenes need no transform.
    A caller using resized RGB must explicitly request nearest-neighbour resize;
    a changed aspect ratio is rejected. No Gaussian-to-mesh labels are read.
    """
    import numpy as np
    from PIL import Image

    if boundary_pixels < 0:
        raise ValueError("boundary_pixels must be nonnegative")
    spec = scene_spec(scene_id, annotation_root=annotation_root, host=host)
    index = frame_index(frame)
    instance, instance_member = _read_annotation_image(spec["instance_zip"], index)
    semantic, semantic_member = _read_annotation_image(spec["semantic_zip"], index)
    if instance.shape != semantic.shape:
        raise ValueError("Instance and semantic annotations have different coordinates")
    source_size = (instance.shape[1], instance.shape[0])
    target_size = source_size if rgb_size is None else tuple(map(int, rgb_size))
    if len(target_size) != 2 or min(target_size) <= 0:
        raise ValueError("rgb_size must contain positive width and height")
    if target_size != source_size:
        if not allow_resize:
            raise ValueError(f"RGB/annotation size mismatch: {target_size} vs {source_size}")
        scale_x, scale_y = target_size[0] / source_size[0], target_size[1] / source_size[1]
        if abs(scale_x - scale_y) > 1 / min(source_size):
            raise ValueError("Annotation resize cannot repair a changed field of view")
        instance = np.asarray(Image.fromarray(instance).resize(target_size, Image.Resampling.NEAREST))
        semantic = np.asarray(Image.fromarray(semantic).resize(target_size, Image.Resampling.NEAREST))
    known = _known_interior(instance, semantic, boundary_pixels)
    return {
        "scene_id": scene_id, "frame_index": index,
        "instance_ids": instance, "semantic_ids": semantic,
        "known": known, "unknown": ~known,
        "source_size": source_size, "rgb_size": target_size,
        "scale_xy": (target_size[0] / source_size[0], target_size[1] / source_size[1]),
        "boundary_pixels": boundary_pixels,
        "instance_member": instance_member, "semantic_member": semantic_member,
        "source": "official_filtered_mesh_projection",
    }


def target_regions(annotation: dict, instance_id: int) -> dict:
    """Other labelled instances are negatives; unlabelled pixels remain unknown."""
    if instance_id <= 0:
        raise ValueError("Zero/unlabelled cannot be an object target")
    foreground = annotation["known"] & (annotation["instance_ids"] == instance_id)
    background = annotation["known"] & (annotation["instance_ids"] != instance_id)
    return {"foreground": foreground, "background": background,
            "unknown": annotation["unknown"]}


def download_annotations(official_script: str | Path, scenes=SCENES, *,
                         annotation_root: str | Path = DATA_ROOT) -> list[dict]:
    """Reuse the project's official downloader, restricted to eight small archives."""
    official_script = Path(official_script)
    module_spec = importlib.util.spec_from_file_location("scannet_download", official_script)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    module.BASE_URL = "https://kaldir.vc.in.tum.de/scannet/"
    records = []
    for scene_id in scenes:
        if scene_id not in SCENES:
            raise ValueError(f"Scene outside this small study: {scene_id}")
        directory = Path(annotation_root) / "scans" / scene_id
        module.download_scan(scene_id, str(directory), list(ANNOTATION_SUFFIXES), False)
        for suffix in ANNOTATION_SUFFIXES:
            path = directory / (scene_id + suffix)
            with zipfile.ZipFile(path) as archive:
                if archive.testzip() is not None:
                    raise ValueError(f"Corrupt annotation archive: {path}")
            records.append({"scene_id": scene_id, "path": str(path), "bytes": path.stat().st_size})
    return records


def alignment_manifest(scenes=SCENES, *, host: bool | None = None) -> dict:
    """Describe the actual chosen frames without loading or altering a model."""
    from PIL import Image

    results = []
    for scene_id in scenes:
        rows = []
        for frame in selected_frames(scene_id, host=host):
            with Image.open(frame["rgb"]) as rgb:
                rgb_size = rgb.size
            annotation = load_annotation(scene_id, frame["name"], rgb_size, host=host)
            rows.append({**frame, "rgb": str(frame["rgb"]), "rgb_size": rgb_size,
                         "instance_member": annotation["instance_member"],
                         "semantic_member": annotation["semantic_member"],
                         "annotation_source_size": annotation["source_size"],
                         "known_fraction": float(annotation["known"].mean())})
        results.append({"scene_id": scene_id, "frames": rows})
    return {"annotation_source": "official_filtered_mesh_projection", "scenes": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-script", type=Path)
    parser.add_argument("--scenes", nargs="+", choices=SCENES, default=list(SCENES))
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()
    if args.download_script:
        print(json.dumps(download_annotations(args.download_script, args.scenes), ensure_ascii=False))
    if args.manifest:
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        args.manifest.write_text(json.dumps(alignment_manifest(args.scenes), ensure_ascii=False, indent=2),
                                 encoding="utf-8")
