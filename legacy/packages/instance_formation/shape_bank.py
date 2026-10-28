"""Frozen SAM3D sparse-structure encodings of explicitly supplied CAD candidates.

The encoder and mesh voxelizer come from the pinned upstream checkouts.  This
module never downloads a checkpoint or substitutes generated/random features.
PartField point bundles are accepted as surface-point inputs; they are not
silently treated as watertight meshes or as measurements in metres.
"""
from __future__ import annotations

import hashlib
import importlib
import importlib.machinery
import json
import os
from pathlib import Path
import subprocess
import sys
import types
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
from torch import Tensor
import torch.nn.functional as F


GENIA_REVISION = "6fbd691ac90248eedb16e1099f2c7bef6831c69c"
SAM3D_REVISION = "f91db411c50efee93d8db7aeb323885650f6f722"
SS_ENCODER_SHA256 = "dcc47810ac568b11fe6e4821ea1c8d6b960dfbda3e5f68e94c19f44b3bf9e83b"
TOKEN_SHAPE = (4096, 8)
BANK_SCHEMA = 1


def source_revision(root: str | Path, expected: str | None = None) -> str:
    root = Path(root).resolve()
    exported = root / ".instance-formation-source.json"
    if not (root / ".git").exists() and exported.is_file():
        provenance = json.loads(exported.read_text(encoding="utf-8"))
        digest = provenance.get("archive_sha256", "")
        if (provenance.get("transport") != "official_commit_archive" or len(digest) != 64
                or any(character not in "0123456789abcdef" for character in digest)):
            raise ValueError(f"Invalid official source export metadata: {exported}")
        revision = provenance["revision"]
        expected_url = f"https://codeload.github.com/{provenance['repository']}/tar.gz/{revision}"
        if provenance.get("url") != expected_url:
            raise ValueError(f"Source archive URL does not match its recorded commit: {exported}")
    else:
        revision = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"], check=True,
            capture_output=True, text=True, timeout=20,
        ).stdout.strip()
    if expected is not None and revision != expected:
        raise ValueError(f"Source revision mismatch: {root}: {revision} != {expected}")
    return revision


def register_genia_source(root: str | Path, *, verify_revision: bool = True) -> Path:
    """Expose GenIA's source-root namespace without installing its CUDA extras."""
    root = Path(root).resolve()
    if not (root / "core/inference.py").is_file():
        raise FileNotFoundError(f"Not a GenIA checkout: {root}")
    if verify_revision:
        source_revision(root, GENIA_REVISION)
    existing = sys.modules.get("genia")
    if existing is not None:
        paths = {Path(p).resolve() for p in getattr(existing, "__path__", ())}
        if root not in paths:
            raise RuntimeError(f"A different GenIA package is already imported: {paths}")
    else:
        package = types.ModuleType("genia")
        package.__path__ = [str(root)]
        package.__package__ = "genia"
        package.__spec__ = importlib.machinery.ModuleSpec("genia", loader=None, is_package=True)
        package.__spec__.submodule_search_locations = [str(root)]
        sys.modules["genia"] = package
    return root


def register_sam3d_source(root: str | Path, *, verify_revision: bool = True) -> Path:
    root = Path(root).resolve()
    if not (root / "sam3d_objects/model/backbone/tdfy_dit/models/sparse_structure_vae.py").is_file():
        raise FileNotFoundError(f"Not a SAM3D checkout: {root}")
    if verify_revision:
        source_revision(root, SAM3D_REVISION)
    existing = sys.modules.get("sam3d_objects")
    if existing is not None and root / "sam3d_objects" not in {
        Path(p).resolve() for p in getattr(existing, "__path__", ())
    }:
        raise RuntimeError("A different SAM3D package is already imported")
    os.environ.setdefault("LIDRA_SKIP_INIT", "true")
    if str(root) not in sys.path:
        sys.path.append(str(root))
    return root


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def latent_to_tokens(latent: Tensor) -> Tensor:
    """GenIA/SAM3D ordering: B,8,16,16,16 -> B,4096,8 (x,y,z)."""
    if latent.ndim != 5 or tuple(latent.shape[1:]) != (8, 16, 16, 16):
        raise ValueError("Sparse-structure latent must be B x 8 x 16 x 16 x 16")
    return latent.flatten(2).transpose(1, 2).contiguous()


def tokens_to_latent(tokens: Tensor) -> Tensor:
    if tokens.ndim != 3 or tuple(tokens.shape[-2:]) != TOKEN_SHAPE:
        raise ValueError("Shape tokens must be B x 4096 x 8")
    return tokens.transpose(1, 2).reshape(-1, 8, 16, 16, 16).contiguous()


def shape_descriptors(tokens: Tensor) -> Tensor:
    """Spatially pooled SS latents; keep 4³ positions rather than only a mean."""
    return F.adaptive_avg_pool3d(tokens_to_latent(tokens).float(), 4).flatten(1)


def points_to_occupancy(points: np.ndarray | Tensor) -> tuple[Tensor, dict[str, Any]]:
    points = np.asarray(points.detach().cpu() if isinstance(points, Tensor) else points,
                        dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
        raise ValueError("Surface points must be finite nonempty N x 3")
    low, high = points.min(0), points.max(0)
    center, scale = (low + high) / 2, float((high - low).max())
    if scale <= 0:
        raise ValueError("Cannot normalize a zero-extent point cloud")
    normalized = np.clip((points - center) / scale, -.5 + 1e-6, .5 - 1e-6)
    coords = np.floor((normalized + .5) * 64).astype(np.int64)
    occupancy = torch.zeros((1, 1, 64, 64, 64), dtype=torch.float32)
    occupancy[0, 0, coords[:, 0], coords[:, 1], coords[:, 2]] = 1
    return occupancy, {"center": center.tolist(), "scale": scale,
                       "coordinate_order": "xyz", "grid_size": 64,
                       "voxelization": "supplied_surface_points_no_interior_fill",
                       "physical_dimensions_known": False}


def mesh_to_occupancy(mesh_path: str | Path, genia_source: str | Path,
                      *, local_rotation: str = "identity") -> tuple[Tensor, dict[str, Any]]:
    """Use GenIA's exact Open3D surface voxelizer and mesh orientation logic."""
    register_genia_source(genia_source)
    from genia.core.shape_inversion import voxelize_mesh
    from genia.core.utils.gt_data import _load_and_orient_mesh
    from genia.core.utils.per_frame_grid import compute_sam3d_normalization
    mesh_path = Path(mesh_path).resolve()
    if not mesh_path.is_file():
        raise FileNotFoundError(mesh_path)
    vertices, _ = _load_and_orient_mesh(str(mesh_path), local_rotation=local_rotation)
    center, scale = compute_sam3d_normalization(vertices)
    occupancy = voxelize_mesh(str(mesh_path), grid_size=64, dilate=0,
                              local_rotation=local_rotation)
    return occupancy, {"center": np.asarray(center).tolist(), "scale": float(scale),
                       "coordinate_order": "xyz", "grid_size": 64,
                       "local_rotation": local_rotation,
                       "voxelization": "genia_open3d_surface_no_interior_fill",
                       "physical_dimensions_known": False}


class FrozenSSShapeEncoder:
    """The real pretrained SAM3D encoder, with deterministic posterior means."""

    def __init__(self, source_root: str | Path, checkpoint: str | Path,
                 config_path: str | Path | None = None, *, device: str = "cpu",
                 checkpoint_sha256: str = SS_ENCODER_SHA256):
        checkpoint = Path(checkpoint).resolve()
        if not checkpoint.is_file() or checkpoint.stat().st_size == 0:
            raise FileNotFoundError(f"Nonempty ss_encoder.ckpt required: {checkpoint}")
        digest = file_sha256(checkpoint)
        if not checkpoint_sha256 or digest != checkpoint_sha256:
            raise ValueError("SAM3D SS encoder checkpoint SHA256 does not match")
        config_path = Path(config_path or checkpoint.with_suffix(".yaml")).resolve()
        if not config_path.is_file():
            raise FileNotFoundError(config_path)
        import yaml
        with config_path.open(encoding="utf-8") as stream:
            config = yaml.safe_load(stream)
        target = config.pop("_target_", "")
        if target.rsplit(".", 1)[-1] not in {"SparseStructureEncoder", "SparseStructureEncoderTdfyWrapper"}:
            raise ValueError(f"Unexpected SS encoder config target: {target}")
        # Use the upstream base class so sampling is explicitly disabled per call.
        for key in ("pretrained_ckpt_path", "sample_posterior", "return_raw"):
            config.pop(key, None)
        config["use_fp16"] = False
        register_sam3d_source(source_root)
        from sam3d_objects.model.backbone.tdfy_dit.models.sparse_structure_vae import SparseStructureEncoder
        model = SparseStructureEncoder(**config)
        weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(weights, strict=True)
        self.model = model.eval().requires_grad_(False).to(device)
        self.device = torch.device(device)
        self.provenance = {"encoder": "sam3d.SparseStructureEncoder.posterior_mean",
                           "source_revision": SAM3D_REVISION, "checkpoint_sha256": digest,
                           "checkpoint": str(checkpoint), "config_sha256": file_sha256(config_path),
                           "posterior_sampling": False, "frozen": True}

    @torch.inference_mode()
    def encode_occupancy(self, occupancy: Tensor) -> Tensor:
        if occupancy.ndim != 5 or tuple(occupancy.shape[1:]) != (1, 64, 64, 64):
            raise ValueError("Encoder occupancy must be B x 1 x 64 x 64 x 64")
        if not torch.isfinite(occupancy).all() or (occupancy < 0).any() or (occupancy > 1).any():
            raise ValueError("Occupancy values must be finite in [0,1]")
        latent = self.model(occupancy.to(self.device, dtype=torch.float32),
                            sample_posterior=False, return_raw=False)
        return latent_to_tokens(latent).float().cpu()


class ShapeBank:
    """Frozen candidate tokens and provenance; full tokens stay on CPU on purpose."""

    def __init__(self, tokens: Tensor, class_ids: Tensor, ids: Sequence[str],
                 class_names: Sequence[str], *, dimensions: Tensor | None = None,
                 dimensions_valid: Tensor | None = None,
                 metadata: Sequence[Mapping[str, Any]] | None = None,
                 partfield_features: Tensor | None = None):
        if tokens.ndim != 3 or tuple(tokens.shape[1:]) != TOKEN_SHAPE or not len(tokens):
            raise ValueError("A shape bank requires N x 4096 x 8 real encoded tokens")
        if tokens.requires_grad or not torch.isfinite(tokens).all():
            raise ValueError("Shape-bank tokens must be finite frozen encodings")
        count = len(tokens)
        class_ids = torch.as_tensor(class_ids, dtype=torch.long).cpu()
        if class_ids.shape != (count,) or len(ids) != count or len(set(ids)) != count:
            raise ValueError("Each candidate needs a unique id and aligned class id")
        if not class_names or len(set(class_names)) != len(class_names):
            raise ValueError("Class names must be nonempty and unique")
        if (class_ids < 0).any() or (class_ids >= len(class_names)).any():
            raise ValueError("Candidate class id is outside class_names")
        self.tokens = tokens.detach().cpu().contiguous()
        self.class_ids, self.ids, self.class_names = class_ids, tuple(ids), tuple(class_names)
        self.descriptors = shape_descriptors(self.tokens)
        self.dimensions = (torch.zeros(count, 3) if dimensions is None else
                           torch.as_tensor(dimensions, dtype=torch.float32).cpu())
        self.dimensions_valid = (torch.zeros(count, 3, dtype=torch.bool) if dimensions_valid is None else
                                torch.as_tensor(dimensions_valid, dtype=torch.bool).cpu())
        if self.dimensions.shape != (count, 3) or self.dimensions_valid.shape != (count, 3):
            raise ValueError("Metric dimensions and validity must be N x 3")
        if not torch.isfinite(self.dimensions).all() or (self.dimensions[self.dimensions_valid] <= 0).any():
            raise ValueError("Known metric dimensions must be finite and positive")
        self.metadata = [dict(row) for row in metadata] if metadata is not None else [{} for _ in ids]
        if len(self.metadata) != count:
            raise ValueError("Metadata must align with candidates")
        self.partfield_features = None
        if partfield_features is not None:
            features = torch.as_tensor(partfield_features).detach().cpu().float()
            if features.shape != (count, 448) or not torch.isfinite(features).all():
                raise ValueError("PartField descriptors must be finite N x 448")
            self.partfield_features = features

    def gather_tokens(self, indices: Tensor, *, device=None) -> Tensor:
        if indices.dtype != torch.long:
            raise ValueError("Candidate indices must be int64")
        values = self.tokens[indices.detach().cpu()]
        return values.to(device=device) if device is not None else values

    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        arrays = {"tokens": self.tokens.numpy(), "class_ids": self.class_ids.numpy(),
                  "dimensions": self.dimensions.numpy(), "dimensions_valid": self.dimensions_valid.numpy()}
        if self.partfield_features is not None:
            arrays["partfield_features"] = self.partfield_features.numpy()
        temporary = directory / "bank.npz.tmp"
        with temporary.open("wb") as stream:
            np.savez(stream, **arrays)
        os.replace(temporary, directory / "bank.npz")
        manifest = {"schema_version": BANK_SCHEMA, "ids": self.ids, "class_names": self.class_names,
                    "metadata": self.metadata, "tokens_shape": list(self.tokens.shape),
                    "array_sha256": file_sha256(directory / "bank.npz")}
        temporary = directory / "index.json.tmp"
        temporary.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(temporary, directory / "index.json")

    @classmethod
    def load(cls, directory: str | Path) -> "ShapeBank":
        directory = Path(directory)
        manifest = json.loads((directory / "index.json").read_text(encoding="utf-8"))
        if manifest["schema_version"] != BANK_SCHEMA:
            raise ValueError("Unsupported shape-bank schema")
        if file_sha256(directory / "bank.npz") != manifest["array_sha256"]:
            raise ValueError("Shape bank checksum mismatch")
        with np.load(directory / "bank.npz", allow_pickle=False) as archive:
            arrays = {key: torch.from_numpy(archive[key].copy()) for key in archive.files}
        return cls(**arrays, ids=manifest["ids"], class_names=manifest["class_names"],
                   metadata=manifest["metadata"])


def build_shape_bank(records: Iterable[Mapping[str, Any]], encoder: FrozenSSShapeEncoder,
                     class_names: Sequence[str], *, genia_source: str | Path | None = None,
                     output: str | Path | None = None) -> ShapeBank:
    """Encode supplied CAD/PartField candidates, preserving physical identities.

    A record contains ``id``, ``class_name`` and exactly one of ``mesh_path``,
    ``points`` or ``point_bundle`` (NPZ with ``xyz``). Optional ``dimensions_m``
    are trusted only when explicitly supplied; normalized CAD extents are never
    interpreted as metric dimensions. Optional ``partfield_features`` are an
    already-computed 448-vector, not a replacement for the SS encoding.
    """
    rows, tokens, class_ids, dimensions, valid, partfield = [], [], [], [], [], []
    ids = []
    for record in records:
        record = dict(record)
        identity, category = str(record["id"]), str(record["class_name"])
        if category not in class_names:
            raise ValueError(f"Unknown category {category!r}")
        inputs = [key for key in ("mesh_path", "points", "point_bundle") if key in record]
        if len(inputs) != 1:
            raise ValueError("Each candidate must supply exactly one geometry source")
        provenance = {"id": identity, "physical_id": record.get("physical_id", identity),
                      "class_name": category, "split": record.get("split"),
                      "training_eligible": record.get("training_eligible", True),
                      "purpose": record.get("purpose", "shape_prior_bank"), **encoder.provenance}
        if "mesh_path" in record:
            if genia_source is None:
                raise ValueError("genia_source is required for upstream mesh voxelization")
            occupancy, normalization = mesh_to_occupancy(
                record["mesh_path"], genia_source, local_rotation=record.get("local_rotation", "identity"))
            provenance.update(source=str(record["mesh_path"]), source_sha256=file_sha256(record["mesh_path"]))
        else:
            if "point_bundle" in record:
                with np.load(record["point_bundle"], allow_pickle=False) as data:
                    points = data["xyz"].copy()
                provenance.update(source=str(record["point_bundle"]),
                                  source_sha256=file_sha256(record["point_bundle"]))
            else:
                points = record["points"]
            occupancy, normalization = points_to_occupancy(points)
        encoded = encoder.encode_occupancy(occupancy)
        if encoded.shape != (1, *TOKEN_SHAPE):
            raise ValueError("The upstream encoder did not produce the required SS token grid")
        tokens.append(encoded[0]); ids.append(identity); class_ids.append(class_names.index(category))
        dimension = record.get("dimensions_m")
        dimensions.append([0., 0., 0.] if dimension is None else dimension)
        valid.append([dimension is not None] * 3)
        provenance["normalization"] = normalization
        provenance["metric_dimension_source"] = record.get("metric_dimension_source")
        rows.append(provenance)
        partfield.append(record.get("partfield_features"))
    if not tokens:
        raise ValueError("No shape candidates were supplied")
    if any(item is not None for item in partfield) and not all(item is not None for item in partfield):
        raise ValueError("Supply aligned PartField descriptors for all candidates or none")
    bank = ShapeBank(torch.stack(tokens), torch.tensor(class_ids), ids, class_names,
                     dimensions=torch.tensor(dimensions), dimensions_valid=torch.tensor(valid), metadata=rows,
                     partfield_features=None if partfield[0] is None else torch.stack([torch.as_tensor(x) for x in partfield]))
    if output is not None:
        bank.save(output)
    return bank
