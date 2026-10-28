"""ScanNet200 RGB-D views with shared instance IDs and physical-scene splits."""
from __future__ import annotations

import csv
import io
import json
from pathlib import Path
import zipfile
import zlib

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from ..joint_instance.data import taxonomy, physical_id
from ..joint_instance.rendering import PinholeCamera
from ..scannet_saga import read_sens_header, _unpack, _read_exact, _selected_frame_indices


def make_splits(train_ids, validation_ids, *, development_count=56, seed=20261026):
    physical = sorted({physical_id(s) for s in train_ids})
    selected = set(np.random.default_rng(seed).choice(physical, development_count, replace=False))
    return {"train": [s for s in train_ids if physical_id(s) not in selected],
            "development": [s for s in train_ids if physical_id(s) in selected],
            "evaluation": list(validation_ids), "final_train": list(train_ids), "seed": seed}


def instance_class_map(aggregation_path, label_map_path):
    """Official filtered PNGs encode objectId+1; 0 is unlabelled.

    ScanNet200 uses the TSV ``id`` field, not the NYU40 column.
    """
    with open(label_map_path, encoding="utf-8", newline="") as stream:
        raw_to_id = {r["raw_category"]: int(r["id"]) for r in csv.DictReader(stream, delimiter="\t")}
    raw_to_index = {raw: i for i, raw in enumerate(taxonomy()["label_ids"])}
    groups = json.loads(Path(aggregation_path).read_text(encoding="utf-8"))["segGroups"]
    return {int(g.get("objectId", g["id"])) + 1: raw_to_index.get(raw_to_id.get(g["label"]), -1)
            for g in groups}


def read_instance_png(archive_path, frame_index):
    with zipfile.ZipFile(archive_path) as archive:
        member = next(name for name in archive.namelist()
                      if name.endswith(".png") and int(Path(name).stem) == int(frame_index))
        with Image.open(io.BytesIO(archive.read(member))) as image:
            return np.asarray(image).astype(np.int64)


def semantic_from_instances(instances, mapping):
    labels = np.full(instances.shape, -1, dtype=np.int64)
    for instance_id, class_id in mapping.items():
        labels[instances == instance_id] = class_id
    return labels


def register_depth(depth, intrinsic_depth, intrinsic_color, depth_to_color, width, height):
    """Depth-camera z to color-camera z, with a nearest-surface z-buffer."""
    yy, xx = np.nonzero(depth > 0)
    rays = np.column_stack((xx, yy, np.ones_like(xx))) @ np.linalg.inv(intrinsic_depth).T
    points = rays * depth[yy, xx, None]
    points = points @ depth_to_color[:3, :3].T + depth_to_color[:3, 3]
    visible = points[:, 2] > 0
    points = points[visible]
    projected = points @ intrinsic_color.T
    xy = np.rint(projected[:, :2] / projected[:, 2:]).astype(np.int64)
    inside = (xy[:, 0] >= 0) & (xy[:, 0] < width) & (xy[:, 1] >= 0) & (xy[:, 1] < height)
    xy, points = xy[inside], points[inside]
    result = np.full(width * height, np.inf, np.float32)
    np.minimum.at(result, xy[:, 1] * width + xy[:, 0], points[:, 2])
    result[~np.isfinite(result)] = 0
    return result.reshape(height, width)


def resize_affine(width, height, out_width, out_height):
    """Pixel-center transform used by PIL resizing and align_corners=False."""
    sx, sy = out_width / width, out_height / height
    return np.array([[sx, 0., (sx - 1) / 2], [0., sy, (sy - 1) / 2], [0., 0., 1.]], np.float32)


def prepare_rgbd_scene(sens_path, output_dir, *, scene_id, aggregation_path,
                      label_map_path, instance_archive, axis_alignment=None,
                      frame_stride=20, max_frames=None, gaussian_ply=None):
    """Extend the existing .sens reader with depth; preserve original frame IDs."""
    output = Path(output_dir)
    (output / "rgb").mkdir(parents=True, exist_ok=True)
    (output / "depth").mkdir(parents=True, exist_ok=True)
    alignment = np.eye(4) if axis_alignment is None else np.asarray(axis_alignment)
    frames = []
    with Path(sens_path).open("rb") as stream:
        header = read_sens_header(stream)
        depth_to_color = np.linalg.inv(header.extrinsic_color) @ header.extrinsic_depth
        selected = _selected_frame_indices(header.num_frames, frame_stride, max_frames)
        for index in range(header.num_frames):
            pose = np.asarray(_unpack(stream, "16f")).reshape(4, 4)
            _, _, color_size, depth_size = _unpack(stream, "4Q")
            if index not in selected or not np.isfinite(pose).all():
                stream.seek(color_size + depth_size, 1)
                continue
            color = _read_exact(stream, color_size)
            packed_depth = _read_exact(stream, depth_size)
            if header.depth_compression == "zlib_ushort":
                packed_depth = zlib.decompress(packed_depth)
            elif header.depth_compression != "raw_ushort":
                raise ValueError(f"Depth codec {header.depth_compression} requires the official SensorData decoder")
            depth = np.frombuffer(packed_depth, dtype="<u2").reshape(header.depth_height, header.depth_width)
            ext = ".jpg" if header.color_compression == "jpeg" else ".png"
            rgb_name, depth_name = f"rgb/{index:06d}{ext}", f"depth/{index:06d}.png"
            (output / rgb_name).write_bytes(color)
            Image.fromarray(depth).save(output / depth_name)
            frames.append(dict(frame_index=index, image=rgb_name, depth=depth_name,
                               c2w=(alignment @ pose @ np.linalg.inv(depth_to_color)).tolist()))
    payload = dict(scene_id=scene_id, physical_scene_id=physical_id(scene_id), frames=frames,
                   K=header.intrinsic_color[:3, :3].tolist(),
                   K_depth=header.intrinsic_depth[:3, :3].tolist(),
                   depth_to_color=depth_to_color.tolist(),
                   width=header.color_width, height=header.color_height, depth_shift=header.depth_shift,
                   instance_archive=str(Path(instance_archive).resolve()),
                   instance_classes=instance_class_map(aggregation_path, label_map_path),
                   gaussian_ply=None if gaussian_ply is None else str(Path(gaussian_ply).resolve()))
    path = output / "scene.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def load_scene_views(manifest_path, indices=None, *, long_side=512, annotations=True):
    """Load a scene; resizing uses one explicit image-to-network matrix."""
    path = Path(manifest_path)
    meta = json.loads(path.read_text(encoding="utf-8"))
    mapping = {int(k): int(v) for k, v in meta["instance_classes"].items()}
    rows = meta["frames"] if indices is None else [meta["frames"][i] for i in indices]
    width, height = meta["width"], meta["height"]
    ratio = long_side / max(width, height)
    out_w, out_h = max(16, round(width * ratio / 16) * 16), max(16, round(height * ratio / 16) * 16)
    affine = resize_affine(width, height, out_w, out_h)
    K = affine @ np.asarray(meta["K"], np.float32)
    views = []
    for number, row in enumerate(rows):
        image = Image.open(path.parent / row["image"]).convert("RGB").resize((out_w, out_h), Image.Resampling.LANCZOS)
        rgb = np.asarray(image).copy()
        raw_depth = np.asarray(Image.open(path.parent / row["depth"]), np.float32) / meta["depth_shift"]
        depth = register_depth(raw_depth, np.asarray(meta["K_depth"]), K,
                               np.asarray(meta["depth_to_color"]), out_w, out_h)
        pose = np.asarray(row["c2w"], np.float32)
        sample = dict(img=torch.from_numpy(rgb).permute(2, 0, 1).float().div(127.5).sub(1),
                      image=rgb, depthmap=torch.from_numpy(depth), valid_depth=torch.from_numpy(depth > 0),
                      camera_pose=torch.from_numpy(pose), camera_intrinsics=torch.from_numpy(K),
                      c2w=torch.from_numpy(pose), K=torch.from_numpy(K),
                      true_shape=torch.tensor([out_h, out_w]), image_transform=torch.from_numpy(affine),
                      scene_id=meta["scene_id"], frame_index=row["frame_index"],
                      camera_id=number, class_set=";".join(taxonomy()["class_names"]))
        if annotations:
            ids = read_instance_png(meta["instance_archive"], row["frame_index"])
            ids = np.asarray(Image.fromarray(ids.astype(np.int32)).resize((out_w, out_h), Image.Resampling.NEAREST)).copy()
            classes = semantic_from_instances(ids, mapping)
            sample.update(pan_inst_id=torch.from_numpy(ids.astype(np.int64)),
                          pan_cls_id=torch.from_numpy(classes),
                          pan_valid_mask=torch.from_numpy((ids > 0) & (classes >= 0)))
        views.append(sample)
    return views, meta


def camera_from_view(view):
    h, w = [int(x) for x in view["true_shape"]]
    return PinholeCamera(torch.linalg.inv(view["camera_pose"]), view["camera_intrinsics"],
                         w, h, int(view["camera_id"]))


class ScanNetViews(Dataset):
    """Scene-uniform training, mixing nearby and scene-wide camera observations."""
    def __init__(self, manifests, *, views_per_sample=5, long_side=512, seed=20261026):
        self.manifests = [Path(p) for p in manifests]
        self.views_per_sample, self.long_side, self.seed = views_per_sample, long_side, seed
        self.epoch = 0

    def __len__(self):
        return len(self.manifests)

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __getitem__(self, index):
        path = self.manifests[index]
        count = len(json.loads(path.read_text(encoding="utf-8"))["frames"])
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch, index]))
        # At least two nearby views provide overlap; remaining views cover the scene.
        anchor = int(rng.integers(count))
        near = np.arange(max(0, anchor - 3), min(count, anchor + 4))
        selected = list(rng.choice(near, min(2, self.views_per_sample, len(near)), replace=False))
        rest = np.setdiff1d(np.arange(count), selected)
        selected += list(rng.choice(rest, min(self.views_per_sample - len(selected), len(rest)), replace=False))
        return load_scene_views(path, sorted(selected), long_side=self.long_side)
