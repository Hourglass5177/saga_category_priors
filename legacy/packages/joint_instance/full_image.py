"""Float32 full-image T-alpha sufficient statistics, independent of loss rays.

Only per-view sums are persisted. The native renderer streams its accepted
contributions; neither full pixel/point edges nor invented unseen features are
stored. Cache construction and feature aggregation run on CPU.
"""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .data import load_scene, read_gaussians, read_cameras
from .native_rendering import (rasterize_native_gaussians,
    camera_at_reconstruction_resolution, read_reconstruction_camera_settings)


def fingerprint(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


class FullImageCache:
    def __init__(self, root):
        self.root = Path(root)
        self.metadata = json.loads((self.root / "cache.json").read_text())
        if self.metadata["schema"] != "full_image_talpha_v1":
            raise ValueError("Unknown full-image cache")

    def view(self, index):
        directory = self.root / str(index)
        result = dict(self.metadata["views"][index])
        for name in ("indices", "mass", "feature_sum", "coverage", "role_features"):
            result[name] = np.load(directory / (name + ".npy"), mmap_mode="r", allow_pickle=False)
        return result

    def aggregate(self, scene, retained):
        if scene.xyz.device.type != "cpu":
            raise ValueError("Aggregate full image cache before moving the scene to GPU")
        if self.metadata["scene_id"] != scene.scene_id or self.metadata["xyz_sha256"] != fingerprint(scene.xyz.numpy()):
            raise ValueError("Full image cache geometry/order mismatch")
        features = scene.features.clone()
        start, stop = scene.metadata["dense_feature_slice"]
        lifted = features[:, start:stop]
        lifted.zero_()
        mass = torch.zeros(len(scene.xyz), dtype=torch.float32)
        for index in retained:
            view = self.view(index)
            # Block reads keep peak RAM bounded even for large visible surfaces.
            for first in range(0, len(view["indices"]), 8192):
                sl = slice(first, first + 8192)
                ids = torch.from_numpy(view["indices"][sl].copy()).long()
                lifted.index_add_(0, ids, torch.from_numpy(view["feature_sum"][sl].copy()))
                mass.index_add_(0, ids, torch.from_numpy(view["mass"][sl].copy()))
        lifted.div_(mass.clamp_min(1e-8)[:, None])
        features[:, scene.metadata["dense_support_index"]] = (mass > 0).float()
        metadata = dict(scene.metadata, full_image_cache=str(self.root), full_image_views=list(retained),
                        full_image_coverage=float((mass > 0).float().mean()))
        return replace(scene, features=features, metadata=metadata)


@torch.no_grad()
def prepare_full_image_cache(input_path, evidence_root, output):
    """Reuse exactly the original selected views, DINO maps and SAM masks."""
    evidence_root, output = Path(evidence_root), Path(output)
    scene = load_scene(input_path)
    allowed = {"00777c41d4", "00a231a370"} if scene.metadata.get("dataset") == "scannetpp" else {"scene0191_00", "scene0119_00"}
    if scene.scene_id not in allowed:
        raise ValueError("Repair preparation is restricted to the two training scenes")
    selection = json.loads((evidence_root / "selected-views.json").read_text())
    if scene.metadata["views"] != selection["views"]:
        raise ValueError("Frozen image selection mismatch")
    if (output / "cache.json").exists():
        raise FileExistsError(output / "cache.json")
    output.mkdir(parents=True, exist_ok=True)
    root = Path(selection["scene_root"])
    if scene.metadata.get("dataset") == "scannetpp":
        from category_priors.scannetpp_saga import official_training_scene
        preparation = json.loads((root / "scene_preparation_manifest.json").read_text())
        official_training_scene(Path(preparation["official_train_list"]).parent.parent, scene.scene_id)
    settings = read_reconstruction_camera_settings(root / "output_models")
    cameras = dict(read_cameras(root / "fastRecon/dense/sparse/0"))
    xyz, covariance, opacity, _ = read_gaussians(scene.metadata["source_geometry"])
    if not torch.equal(xyz, scene.xyz):
        raise ValueError("Geometry changed after original preparation")
    records = []
    for v, name in enumerate(selection["views"]):
        directory = output / str(v)
        directory.mkdir(exist_ok=True)
        camera = camera_at_reconstruction_resolution(cameras[name], settings)
        camera.view_index = v
        stem = Path(name).stem
        dense = torch.from_numpy(np.load(evidence_root / "features" / (stem + ".npy"))).float()
        dense = F.interpolate(dense.permute(2, 0, 1)[None], (camera.height, camera.width),
                              mode="bilinear", align_corners=False)[0].flatten(1).T.contiguous()
        proposal = evidence_root / "proposals" / (stem + ".npz")
        with np.load(proposal, allow_pickle=False) as saved:
            shape = tuple(saved["shape"].tolist())
            masks = torch.from_numpy(np.unpackbits(saved["packed"], count=int(np.prod(shape))).reshape(shape).copy()).float()
        if masks.ndim == 4:
            masks = masks[:, 0]
        masks = F.interpolate(masks[:, None], (camera.height, camera.width), mode="nearest")[:, 0].flatten(1)
        grouped = json.loads(proposal.with_suffix(".groups.json").read_text())
        # Deduplicate by full masks, not by the 512 sampled rays.
        hashes, unique, remap = {}, [], []
        for i, mask in enumerate(masks):
            digest = fingerprint(mask.numpy())
            if digest not in hashes:
                hashes[digest] = len(unique)
                unique.append(i)
            remap.append(hashes[digest])
        masks = masks[unique]
        mapping, features = {}, torch.zeros(len(unique), 8 + 2 * dense.shape[1])
        for gi, alternatives in enumerate(grouped):
            group_id = f"{stem}:{gi}"
            source = next(g for g in scene.observations if g.group_id == group_id)
            rows = [remap[i] for i in alternatives]
            mapping[group_id] = rows
            for ai, row in enumerate(rows):
                features[row, :8] = source.features[ai]
        # Multiplicity is not an image statistic and must not leak duplicate votes.
        features[:, 6] = 0.
        for first in range(0, len(masks), 16):
            m = masks[first:first + 16]
            features[first:first + 16, 8:8+dense.shape[1]] = m @ dense / m.sum(-1).clamp_min(1)[:, None]
            features[first:first + 16, 8+dense.shape[1]:] = (1-m) @ dense / (1-m).sum(-1).clamp_min(1)[:, None]
        mass = torch.zeros(len(xyz))
        feature_sum = torch.zeros(len(xyz), dense.shape[1])
        coverage = torch.zeros(len(xyz), len(masks))

        def accumulate(ri, ids, weight):
            # sparse block multiplication avoids materializing edges x 384.
            point_ids, inverse = torch.unique(ids, return_inverse=True)
            pixel_ids, pixel_inverse = torch.unique(ri, return_inverse=True)
            matrix = torch.sparse_coo_tensor(torch.stack((inverse, pixel_inverse)), weight,
                                            (len(point_ids), len(pixel_ids))).coalesce()
            feature_sum.index_add_(0, point_ids, torch.sparse.mm(matrix, dense[pixel_ids]))
            coverage.index_add_(0, point_ids, torch.sparse.mm(matrix, masks[:, pixel_ids].T.contiguous()))
            mass.index_add_(0, ids, weight)

        rasterize_native_gaussians(xyz, covariance, opacity, [camera],
            principal_point_shift=settings["allow_principle_point_shift"], contribution_sink=accumulate)
        visible = torch.where(mass > 0)[0]
        for key, value in dict(indices=visible, mass=mass[visible], feature_sum=feature_sum[visible],
                                coverage=coverage[visible], role_features=features).items():
            np.save(directory / (key + ".npy"), value.numpy(), allow_pickle=False)
        record = dict(name=name, group_rows=mapping, mask_hashes=list(hashes), visible_gaussians=len(visible),
                      pixels=camera.width*camera.height, unique_masks=len(masks))
        records.append(record)
        print(json.dumps(dict(event="full_image_view", scene_id=scene.scene_id, view=v,
                              visible_gaussians=len(visible), unique_masks=len(masks))), flush=True)
        del mass, feature_sum, coverage, dense, masks
    metadata = dict(schema="full_image_talpha_v1", scene_id=scene.scene_id, xyz_sha256=fingerprint(xyz.numpy()),
                    dtype="float32", views=records, input=str(input_path), evidence=str(evidence_root),
                    renderer="native_all_accepted_Talpha_stream", full_edges_persisted=False)
    (output / "cache.json").write_text(json.dumps(metadata, indent=2))
    return metadata
