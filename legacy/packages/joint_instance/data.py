"""Scene-wide inputs and physically disjoint splits; annotations load separately."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from .types import ObservationGroup, RayBundle, SceneInput, SceneTargets


def taxonomy() -> dict:
    return json.loads(Path(__file__).with_name("scannet200.json").read_text())


def physical_id(scene_id: str) -> str:
    return scene_id.rsplit("_", 1)[0]


def read_manifest(path: str | Path) -> dict:
    path = Path(path)
    manifest = json.loads(path.read_text())
    seen: dict[str, str] = {}
    for split in ("train", "development", "evaluation"):
        for row in manifest.get(split, []):
            identity = physical_id(row["scene_id"])
            if row.get("physical_scene_id", identity) != identity:
                raise ValueError("Physical identity must be derived from the ScanNet scene ID")
            if identity in seen and seen[identity] != split:
                raise ValueError(f"Physical scene leakage: {identity} in {seen[identity]} and {split}")
            seen[identity] = split
            for key in ("input", "target", "mesh_target", "mesh_mapping"):
                if key in row:
                    p = Path(row[key])
                    row[key] = str(p if p.is_absolute() else path.parent / p)
    official_train = manifest.get("official_train_list")
    if manifest.get("protocol") == "scannet200":
        if not official_train:
            raise ValueError("ScanNet200 training requires the official training list")
        p = Path(official_train)
        allowed = set((p if p.is_absolute() else path.parent / p).read_text().split())
        if any(r["scene_id"] not in allowed for r in manifest.get("train", [])):
            raise ValueError("A training scene is absent from the official training split")
        if manifest.get("label_ids", taxonomy()["label_ids"]) != taxonomy()["label_ids"]:
            raise ValueError("ScanNet200 requires its official ordered 200-class vocabulary")
    return manifest


def save_scene(scene: SceneInput, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {"xyz": scene.xyz.cpu().numpy(), "features": scene.features.cpu().numpy()}
    if scene.ray_features is not None:
        arrays["ray_features"] = scene.ray_features.cpu().numpy()
    arrays.update({"rays_" + k: v.cpu().numpy() for k, v in vars(scene.rays).items()})
    groups = []
    for i, group in enumerate(scene.observations):
        prefix = f"group_{i}_"
        for key in ("ray_indices", "masks", "features", "alternative_weights"):
            value = getattr(group, key)
            if value is not None:
                arrays[prefix + key] = value.cpu().numpy()
        groups.append({"group_id": group.group_id, "view_id": group.view_id})
    arrays["metadata"] = np.asarray(json.dumps(dict(scene_id=scene.scene_id,
        physical_scene_id=scene.physical_scene_id, observations=groups, metadata=scene.metadata)))
    np.savez_compressed(path, **arrays)


def load_scene(path: str | Path) -> SceneInput:
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["metadata"]))
        tensor = lambda key: torch.from_numpy(data[key].copy())
        rays = RayBundle(**{k: tensor("rays_" + k) for k in RayBundle.__dataclass_fields__})
        groups = []
        for i, group in enumerate(meta["observations"]):
            p = f"group_{i}_"
            groups.append(ObservationGroup(**group, ray_indices=tensor(p + "ray_indices"),
                masks=tensor(p + "masks"), features=tensor(p + "features"),
                alternative_weights=tensor(p + "alternative_weights") if p + "alternative_weights" in data else None))
        return SceneInput(meta["scene_id"], meta["physical_scene_id"], tensor("xyz"),
                          tensor("features"), rays, groups, meta["metadata"],
                          tensor("ray_features") if "ray_features" in data else None)


def load_targets(path: str | Path) -> SceneTargets:
    with np.load(path, allow_pickle=False) as data:
        roles = json.loads(str(data["role_labels"])) if "role_labels" in data else {}
        return SceneTargets(torch.from_numpy(data["instance_ids"].copy()).long(),
            torch.from_numpy(data["instance_classes"].copy()).long(),
            torch.from_numpy(data["weights"].copy()).float() if "weights" in data else None,
            {key: torch.tensor(value, dtype=torch.float32) for key, value in roles.items()})


def _quaternion_rotation(quaternion: np.ndarray) -> np.ndarray:
    q = quaternion / np.maximum(np.linalg.norm(quaternion, axis=-1, keepdims=True), 1e-12)
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack([1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y),
                     2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x),
                     2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)], -1).reshape(q.shape[:-1] + (3, 3))


def read_gaussians(path: str | Path, feature_path: str | Path | None = None) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    from plyfile import PlyData
    vertex = PlyData.read(str(path))["vertex"]
    xyz = np.column_stack([vertex[k] for k in ("x", "y", "z")]).astype(np.float32)
    scale = np.column_stack([vertex[f"scale_{i}"] for i in range(3)]).astype(np.float32)
    rotation = _quaternion_rotation(np.column_stack([vertex[f"rot_{i}"] for i in range(4)]))
    transform = rotation * np.exp(scale[:, None, :])
    covariance = transform @ transform.transpose(0, 2, 1)
    opacity = 1 / (1 + np.exp(-np.clip(np.asarray(vertex["opacity"]), -40, 40)))
    rgb = np.column_stack([vertex[f"f_dc_{i}"] for i in range(3)]) * .28209479177387814 + .5
    features = [np.clip(rgb, 0, 1), scale, opacity[:, None]]
    if feature_path:
        p = Path(feature_path)
        if p.suffix == ".npy":
            frozen = np.load(p, allow_pickle=False)
        else:
            f = PlyData.read(str(p))["vertex"]
            names = sorted([n for n in f.data.dtype.names if n.startswith("f_") and n[2:].isdigit()], key=lambda n: int(n[2:]))
            fxyz = np.column_stack([f[k] for k in ("x", "y", "z")])
            if not np.allclose(xyz, fxyz, atol=1e-5):
                raise ValueError("Frozen Gaussian features have a different point order")
            frozen = np.column_stack([f[n] for n in names])
        if len(frozen) != len(xyz) or not np.isfinite(frozen).all():
            raise ValueError("Frozen features must cover every Gaussian in source order")
        features.append(frozen)
    return tuple(torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)) for a in
                 (xyz, covariance, opacity, np.concatenate(features, axis=1)))


def read_cameras(sparse: str | Path) -> list[tuple[str, Any]]:
    """Read undistorted COLMAP text cameras without importing CUDA scene modules."""
    from .rendering import PinholeCamera
    sparse = Path(sparse)
    cameras = {}
    for line in (sparse / "cameras.txt").read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        cid, model, width, height, *values = line.split()
        values = list(map(float, values))
        if model == "PINHOLE":
            fx, fy, cx, cy = values
        elif model == "SIMPLE_PINHOLE":
            fx, cx, cy = values
            fy = fx
        else:
            raise ValueError("Use undistorted PINHOLE cameras")
        cameras[int(cid)] = (int(width), int(height), torch.tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]]))
    lines = iter((sparse / "images.txt").read_text().splitlines())
    result = []
    for line in lines:
        if not line.strip() or line.startswith("#"):
            continue
        fields = line.split()
        _, qw, qx, qy, qz, tx, ty, tz, cid, name = fields[:10]
        extrinsic = np.eye(4, dtype=np.float32)
        extrinsic[:3, :3] = _quaternion_rotation(np.asarray([qw, qx, qy, qz], dtype=float))
        extrinsic[:3, 3] = [float(tx), float(ty), float(tz)]
        width, height, intrinsics = cameras[int(cid)]
        result.append((name, PinholeCamera(torch.from_numpy(extrinsic), intrinsics, width, height, len(result))))
        next(lines, None)  # The second line contains 2D correspondences and may be empty.
    return result


def prepare_scene(scene_root: str | Path, output: str | Path, *, views: int = 8,
                  rays_per_view: int = 2048, seed: int = 0,
                  frozen_features: str | Path | None = None,
                  dense_features: str | Path | None = None,
                  proposal_dir: str | Path | None = None,
                  excluded_views: tuple[str, ...] = (), renderer: str = "native",
                  geometry_path: str | Path | None = None, dataset: str = "scannet") -> SceneInput:
    """CPU reference preparation. Sample common pixels; never sample away Gaussians.

    Optional dense_features contains frozen full-image HxWxD .npy feature maps.
    Existing SAGA feature PLYs can be an explicitly declared shared initialization.
    They are not equivalent to new dense image features and metadata records that.
    """
    from .rendering import rasterize_gaussians
    root = Path(scene_root)
    preparation = json.loads((root / "scene_preparation_manifest.json").read_text())
    if dataset == "scannet":
        if preparation.get("coordinate_system") != "ScanNet axisAlignment applied to cameras and mesh":
            raise ValueError("This ScanNet adapter requires aligned cameras and geometry with gravity on z")
    elif dataset == "scannetpp":
        from category_priors.scannetpp_saga import official_training_scene
        if (preparation.get("kind") != "scannetpp_shared_training_scene" or
                preparation.get("coordinate_system") != "ScanNet++ aligned metric mesh and per-frame aligned_pose"):
            raise ValueError("ScanNet++ requires its own aligned camera/mesh preparation")
        if root.name not in {"00777c41d4", "00a231a370"}:
            raise ValueError("ScanNet++ pilot is restricted to the two authorized training scenes")
        official_training_scene(Path(preparation["official_train_list"]).parent.parent, root.name)
    else:
        raise ValueError("Explicit dataset adapter must be scannet or scannetpp")
    if excluded_views and frozen_features:
        raise ValueError("Scene-trained frozen features cannot establish semantic-view holdout; use dense frozen image features lifted from allowed views")
    geometry = Path(geometry_path) if geometry_path else root / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply"
    xyz, covariance, opacity, features = read_gaussians(geometry, frozen_features)
    candidates = [(n, c) for n, c in read_cameras(root / "fastRecon/dense/sparse/0") if Path(n).stem not in excluded_views]
    camera_settings = None
    if renderer == "native":
        from .native_rendering import camera_at_reconstruction_resolution, read_reconstruction_camera_settings
        camera_settings = read_reconstruction_camera_settings(root / "output_models")
        candidates = [(n, camera_at_reconstruction_resolution(c, camera_settings)) for n, c in candidates]
    elif renderer != "ewa_reference":
        raise ValueError("Renderer must be native or the explicitly idealised ewa_reference")
    if not candidates:
        raise ValueError("No semantic evidence cameras remain")
    indices = np.linspace(0, len(candidates)-1, min(views, len(candidates))).astype(int)
    chosen = [candidates[i] for i in indices]
    rng = np.random.default_rng(seed)
    coordinates, cameras, groups, dense_values = [], [], [], []
    offset = 0
    for v, (name, camera) in enumerate(chosen):
        camera.view_index = v
        cameras.append(camera)
        count = min(rays_per_view, camera.width * camera.height)
        pixels = rng.choice(camera.width * camera.height, count, replace=False)
        coordinates.append(torch.from_numpy(np.column_stack([pixels % camera.width, pixels // camera.width])).float())
        source = (Path(proposal_dir) if proposal_dir else root / "saga/masks") / (Path(name).stem + ".pt")
        if source.with_suffix(".npz").exists():
            source = source.with_suffix(".npz")
        if source.exists():
            if source.suffix == ".npz":
                with np.load(source, allow_pickle=False) as saved:
                    shape = tuple(saved["shape"].tolist())
                    masks = torch.from_numpy(np.unpackbits(saved["packed"], count=int(np.prod(shape))).reshape(shape).copy())
            else:
                masks = torch.load(source, map_location="cpu", weights_only=True)
            if isinstance(masks, dict):
                masks = masks["masks"]
            masks = masks.float()
            if masks.ndim == 4 and masks.shape[1] == 1:
                masks = masks[:, 0]
            masks = torch.nn.functional.interpolate(masks[:, None], size=(camera.height, camera.width), mode="nearest")[:, 0]
            group_file = source.with_suffix(".groups.json")
            grouped_indices = json.loads(group_file.read_text()) if group_file.exists() else [[i] for i in range(len(masks))]
            for gi, alternatives in enumerate(grouped_indices):
                selected = masks[alternatives]
                # Observed shape features only, no teacher category or instance ID.
                area = selected.mean((-2, -1))
                horizontal = (selected[:, :, 1:] - selected[:, :, :-1]).abs().mean((-2, -1))
                vertical = (selected[:, 1:] - selected[:, :-1]).abs().mean((-2, -1))
                boundary = (selected[:, 0].mean(-1) + selected[:, -1].mean(-1) +
                            selected[:, :, 0].mean(-1) + selected[:, :, -1].mean(-1)) / 4
                mass = selected.sum((-2, -1)).clamp_min(1)
                center_x = (selected.sum(-2) * torch.linspace(0, 1, camera.width)).sum(-1) / mass
                center_y = (selected.sum(-1) * torch.linspace(0, 1, camera.height)).sum(-1) / mass
                obsfeatures = torch.stack([area, horizontal, vertical, boundary, center_x, center_y,
                    torch.full_like(area, min(len(alternatives), 10)/10), torch.ones_like(area)], -1)
                groups.append(ObservationGroup(f"{Path(name).stem}:{gi}", Path(name).stem,
                    torch.arange(offset, offset+count), selected.reshape(len(selected), -1)[:, pixels], obsfeatures))
        if dense_features:
            dense = torch.from_numpy(np.load(Path(dense_features) / (Path(name).stem + ".npy"), allow_pickle=False)).float()
            if dense.ndim != 3:
                raise ValueError("Dense feature maps must have H,W,D axes")
            dense = torch.nn.functional.interpolate(dense.permute(2, 0, 1)[None], (camera.height, camera.width), mode="bilinear", align_corners=False)[0]
            dense_values.append(dense.reshape(dense.shape[0], -1)[:, pixels].T)
        offset += count
    with torch.no_grad():
        if renderer == "native":
            from .native_rendering import rasterize_native_gaussians
            rays = rasterize_native_gaussians(xyz, covariance, opacity, cameras, coordinates,
                principal_point_shift=camera_settings["allow_principle_point_shift"])
        else:
            rays = rasterize_gaussians(xyz, covariance, opacity, cameras, coordinates)
    dense, dense_slice = None, None
    if dense_values:
        dense = torch.cat(dense_values)
        dense_slice = [features.shape[1], features.shape[1] + dense.shape[1]]
        lifted = torch.zeros(len(xyz), dense.shape[1])
        mass = torch.zeros(len(xyz))
        for start in range(0, len(rays.weight), 100000):
            s = slice(start, start+100000)
            lifted.index_add_(0, rays.gaussian_index[s], rays.weight[s, None] * dense[rays.ray_index[s]])
            mass.index_add_(0, rays.gaussian_index[s], rays.weight[s])
        features = torch.cat([features, lifted / mass.clamp_min(1e-8)[:, None], (mass > 0).float()[:, None]], -1)
    scene = SceneInput(root.name, physical_id(root.name), xyz, features, rays, groups,
        {"source_geometry": str(geometry), "gaussians": len(xyz), "views": [n for n, _ in chosen],
         "excluded_semantic_views": list(excluded_views), "sampled_pixels_per_view": rays_per_view,
         "ray_pixels": torch.cat(coordinates).tolist(), "view_image_sizes": [[c.width, c.height] for c in cameras],
         "seed": seed, "renderer": "cpu_native_rules_all_contributors" if renderer == "native" else "cpu_ewa_reference_all_contributors",
         "render_camera_settings": None if camera_settings is None else {
             key: camera_settings[key] for key in ("resolution", "allow_principle_point_shift")},
         "feature_source": "dense_frozen_images" if dense_features else "frozen_saga_features" if frozen_features else "geometry_rgb_only",
         "frozen_features": str(frozen_features) if frozen_features else None,
         "proposal_source": str(proposal_dir) if proposal_dir else str(root / "saga/masks"),
         "proposal_grouping": "explicit_sidecar_or_selected_only_legacy_box",
         "coordinate_frame": "aligned_scan_gravity_z" if dataset == "scannet" else "scannetpp_aligned_pose_metric",
         "dataset": dataset,
         "dense_feature_slice": dense_slice,
         "dense_support_index": dense_slice[1] if dense_slice else None,
         "gaussian_to_gt_transform": preparation.get("gaussian_to_gt_transform", np.eye(4).tolist())}, dense)
    save_scene(scene, output)
    return scene


def prepare_scannetpp_scene(scene_root, output, **kwargs):
    """Dedicated image/geometry entry; no ScanNet200 labels are read here."""
    return prepare_scene(scene_root, output, dataset="scannetpp", **kwargs)


def prepare_targets(scene_path: str | Path, scans_root: str | Path, mapping_tsv: str | Path,
                    output: str | Path, *, max_distance: float = .05) -> dict:
    """Annotations are separate files; mesh export correspondence uses geometry only."""
    from plyfile import PlyData
    from scipy.spatial import cKDTree
    scene = load_scene(scene_path)
    root = Path(scans_root) / scene.scene_id
    prefix = root / scene.scene_id
    vertices = PlyData.read(str(prefix) + "_vh_clean_2.ply")["vertex"]
    xyz = np.column_stack([vertices[k] for k in ("x", "y", "z")])
    for line in Path(str(prefix) + ".txt").read_text().splitlines():
        if line.startswith("axisAlignment"):
            transform = np.asarray(list(map(float, line.split("=")[1].split()))).reshape(4, 4)
            xyz = xyz @ transform[:3, :3].T + transform[:3, 3]
            break
    else:
        raise ValueError("Missing ScanNet alignment")
    with Path(mapping_tsv).open(newline="", encoding="utf8") as stream:
        label_map = {}
        for row in csv.DictReader(stream, delimiter="\t"):
            label_map.setdefault(row["raw_category"], int(row["id"]))
    classes_spec = taxonomy()
    valid_ids = classes_spec["label_ids"]
    background_ids = {label for label, name in zip(valid_ids, classes_spec["class_names"]) if name in ("wall", "floor")}
    segments = np.asarray(json.loads(Path(str(prefix) + "_vh_clean_2.0.010000.segs.json").read_text())["segIndices"])
    groups = json.loads(Path(str(prefix) + ".aggregation.json").read_text())["segGroups"]
    mesh_ids = np.full(len(xyz), -1, dtype=np.int64)
    classes = []
    official_ids = np.zeros(len(xyz), dtype=np.int64)
    for group in groups:
        selected = np.isin(segments, group["segments"])
        label = label_map.get(group["label"], -1)
        if label in background_ids:
            mesh_ids[selected] = 0
            continue
        j = len(classes) + 1
        if j >= 1000:
            raise ValueError("Official instance encoding requires fewer than 1000 objects per scene")
        classes.append(valid_ids.index(label) if label in valid_ids else -1)
        mesh_ids[selected] = j
        if label in valid_ids:
            official_ids[selected] = label * 1000 + j
    gaussian_transform = np.asarray(scene.metadata.get("gaussian_to_gt_transform", np.eye(4)))
    gaussian_xyz = scene.xyz.numpy() @ gaussian_transform[:3, :3].T + gaussian_transform[:3, 3]
    distance, nearest = cKDTree(xyz).query(gaussian_xyz, workers=4)
    ids = mesh_ids[nearest]
    ids[distance > max_distance] = -1
    # Do not silently discard an object absent from the Gaussian reconstruction.
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, instance_ids=ids, instance_classes=np.asarray(classes), weights=(distance <= max_distance).astype(np.float32))
    mesh_target = out.with_name(out.stem + "-mesh.npz")
    np.savez_compressed(mesh_target, instance_ids=mesh_ids, instance_classes=np.asarray(classes))
    mesh_distance, gaussian_index = cKDTree(gaussian_xyz).query(xyz, workers=4)
    gaussian_index[mesh_distance > max_distance] = -1
    mapping = out.with_name(out.stem + "-mapping.npy")
    np.save(mapping, gaussian_index)
    official = out.with_name(out.stem + "-official.txt")
    np.savetxt(official, official_ids, fmt="%d")
    return {"scene_id": scene.scene_id, "physical_scene_id": scene.physical_scene_id,
            "input": str(scene_path), "target": str(out), "mesh_target": str(mesh_target),
            "mesh_mapping": str(mapping), "official_gt": str(official), "instances": len(classes),
            "unrepresented_instances": int(sum(not np.any(ids == j) for j in range(1, len(classes)+1)))}
