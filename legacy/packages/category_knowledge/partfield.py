"""Isolated, frozen official PartField inference with exact point-row ownership.

No GPU framework is imported by this module's CPU API. A worker imports the
official checkout and checkpoint, encodes one sampled context and queries every
original coordinate in order. Chunking never changes encoder context.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from .io import load_bundle, read_json, save_bundle, write_json
from .pooling import pool_annotated_features
from .types import KnowledgeGraph, PART_DIM, ids

OFFICIAL_SOURCE = "https://github.com/nv-tlabs/PartField"
OFFICIAL_CHECKPOINT = "https://huggingface.co/mikaelaangel/partfield-ckpt/resolve/main/model_objaverse.ckpt"


def read_input(path):
    path = Path(path)
    if path.is_dir():
        graph = load_bundle(path, KnowledgeGraph)
        arrays = {"xyz": graph.points.copy(), "original_ids": np.arange(len(graph.points), dtype=np.int64)}
    else:
        with np.load(path, allow_pickle=False) as archive:
            arrays = {name: archive[name].copy() for name in
                      ("xyz", "original_ids", "current_owner", "boundary_labels") if name in archive}
    if not {"xyz", "original_ids"}.issubset(arrays):
        raise ValueError("PartField input requires xyz and explicit original_ids")
    xyz = arrays["xyz"]
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz) or not np.isfinite(xyz).all():
        raise ValueError("PartField needs nonempty finite N x 3 coordinates")
    arrays["original_ids"] = ids(arrays["original_ids"], unique=False)
    if len(arrays["original_ids"]) != len(xyz):
        raise ValueError("original_ids must align with xyz")
    if "current_owner" in arrays and arrays["current_owner"].shape != (len(xyz),):
        raise ValueError("current_owner must align with xyz")
    if "boundary_labels" in arrays:
        boundary = arrays["boundary_labels"]
        if (boundary.ndim not in {1, 2} or boundary.shape[0] != len(xyz)
                or boundary.dtype.kind not in "iu" or np.any(boundary < -1)):
            raise ValueError("boundary_labels must be aligned integer N or N x B labels >= -1")
    return arrays


def normalize_for_partfield(xyz):
    xyz = np.asarray(xyz, np.float64)
    low, high = xyz.min(0), xyz.max(0)
    center = (low + high) * .5
    extent = float((high - low).max())
    if not np.isfinite(extent) or extent <= 0:
        raise ValueError("PartField needs nonzero object extent")
    multiplier = 1.8 / extent  # exactly Demo_Dataset.get_model's 2.0 * 0.9
    normalized = ((xyz - center) * multiplier).astype(np.float32)
    return normalized, {"center": center.tolist(), "scale": 1. / multiplier,
                        "multiplier": multiplier, "method": "official_partfield_bbox_0.9",
                        "original_coordinates_preserved": True}


def context_indices(point_count, maximum, seed=0):
    if point_count < 1 or maximum < 1:
        raise ValueError("point_count and context_points must be positive")
    if point_count <= maximum:
        return np.arange(point_count, dtype=np.int64)
    return np.sort(np.random.default_rng(seed).choice(point_count, maximum, replace=False))


def query_chunks(normalized, chunk_size, query):
    """Query exactly the provided rows; usable for CPU alignment contract tests."""
    if int(chunk_size) < 1:
        raise ValueError("chunk_size must be positive")
    result = np.empty((len(normalized), PART_DIM), np.float32)
    for start in range(0, len(normalized), int(chunk_size)):
        stop = min(len(normalized), start + int(chunk_size))
        values = np.asarray(query(normalized[start:stop]), np.float32)
        if values.shape != (stop - start, PART_DIM) or not np.isfinite(values).all():
            raise ValueError("official PartField query must return finite aligned N x 448 features")
        result[start:stop] = values
    return result


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class FrozenPartFieldEncoder:
    """Reuse one frozen official model; each object gets its own complete context.

    ``query_indices`` only selects output rows. It never subsets the encoder's
    input, changes its normalization, or uses labels inside the neural encoder.
    """

    def __init__(self, config):
        self.config = dict(config)
        source_root = Path(config["source_root"]).resolve()
        checkpoint = Path(config["checkpoint"]).resolve()
        if not (source_root / "partfield/model_trainer_pvcnn_only_demo.py").is_file():
            raise FileNotFoundError("source_root must contain the official PartField checkout")
        if not checkpoint.is_file():
            raise FileNotFoundError(f"official PartField checkpoint is missing: {checkpoint}")
        digest = _sha256(checkpoint)
        if config.get("checkpoint_sha256") and digest != config["checkpoint_sha256"]:
            raise ValueError("PartField checkpoint checksum mismatch")
        sys.path.insert(0, str(source_root))
        import torch
        from partfield.config.defaults import _C
        from partfield.model_trainer_pvcnn_only_demo import Model
        from partfield.model.PVCNN.encoder_pc import sample_triplane_feat

        if not torch.cuda.is_available():
            raise RuntimeError("official PartField PVCNN requires a dedicated CUDA environment")
        self.torch, self.query_function = torch, sample_triplane_feat
        self.device = torch.device(config.get("device", "cuda:0"))
        if self.device.type != "cuda":
            raise ValueError("official PartField requires CUDA; CPU substitute features are not supported")
        torch.cuda.set_device(self.device)
        free_bytes, _ = torch.cuda.mem_get_info(self.device)
        if free_bytes < float(config.get("min_free_memory_gb", 6)) * 1024 ** 3:
            raise RuntimeError("insufficient free GPU memory; other processes remain untouched")
        torch.manual_seed(int(config.get("seed", 0)))
        cfg = _C.clone()
        cfg.merge_from_file(str(Path(config.get("model_config", source_root / "configs/final/demo.yaml"))))
        cfg.is_pc, cfg.use_2d_feat = True, False
        model = Model(cfg)
        # The explicitly selected official Lightning checkpoint contains yacs;
        # its full hash is checked once before any model object is constructed.
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(payload.get("state_dict", payload), strict=True)
        del payload
        self.model = model.eval().requires_grad_(False).to(self.device)
        self.precision = config.get("precision", "float16")
        if self.precision not in {"float16", "float32"}:
            raise ValueError("precision must be float16 or float32")
        self.provenance = {
            "checkpoint": str(checkpoint), "checkpoint_sha256": digest,
            "checkpoint_url": OFFICIAL_CHECKPOINT, "source_url": OFFICIAL_SOURCE,
            "source_revision": config.get("source_revision"),
            "source_model_sha256": _sha256(source_root / "partfield/model_trainer_pvcnn_only_demo.py"),
            "runtime_versions": {name: importlib.metadata.version(name)
                                 for name in ("torch", "lightning", "torch-scatter", "numpy")},
            "frozen": True, "precision": self.precision,
        }

    def encode(self, xyz, query_indices=None):
        torch, config = self.torch, self.config
        normalized, normalization = normalize_for_partfield(xyz)
        selected = context_indices(len(normalized), int(config.get("context_points", 100000)),
                                   int(config.get("seed", 0)))
        rows = (np.arange(len(normalized), dtype=np.int64) if query_indices is None
                else np.asarray(query_indices))
        if (rows.ndim != 1 or rows.dtype.kind not in "iu" or not len(rows)
                or rows.min() < 0 or rows.max() >= len(normalized) or len(np.unique(rows)) != len(rows)):
            raise ValueError("query_indices must be unique original point rows within the full context")
        context = torch.from_numpy(normalized[selected]).unsqueeze(0).to(self.device)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16,
                                                    enabled=self.precision == "float16"):
            planes = self.model.triplane_transformer(self.model.pvcnn(context, context))
            part_planes = planes[:, :, 64:]
            if part_planes.shape[2] != PART_DIM:
                raise ValueError("checkpoint/config did not produce official 448-dimensional part planes")

            def query(points):
                tensor = torch.from_numpy(points).unsqueeze(0).to(device=self.device, dtype=part_planes.dtype)
                return self.query_function(part_planes, tensor).squeeze(0).float().cpu().numpy()

            features = query_chunks(normalized[rows], int(config.get("chunk_size", 8192)), query)
        normalization.update(self.provenance)
        normalization.update({"encoder_context_rows": selected.tolist(),
                              "context_seed": int(config.get("seed", 0)), "encoder_passes": 1,
                              "point_count": len(normalized), "query_point_count": len(rows),
                              "feature_dim": PART_DIM,
                              "point_order": "exact_input_rows" if query_indices is None else "query_indices_order"})
        return features, normalization


def _worker(config):
    arrays = read_input(config["input"])
    encoder = FrozenPartFieldEncoder(config)
    features, normalization = encoder.encode(arrays["xyz"])
    output = Path(config["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **arrays, features=features)
    normalization["original_ids_sha256"] = hashlib.sha256(arrays["original_ids"].tobytes()).hexdigest()
    write_json(output.with_suffix(".normalization.json"), normalization)


def extract_file(config):
    """Run a fresh worker; return only after output identity and order are checked.

    Required: input NPZ/bundle, output NPZ, source_root, checkpoint. Optional:
    python (dedicated environment), context_points=100000, chunk_size=8192,
    feature_index (JSON path), timeout_seconds, checkpoint_sha256.
    """
    if Path(config["output"]).suffix.lower() != ".npz":
        raise ValueError("PartField output must be a .npz point-aligned archive")
    original = read_input(config["input"])
    for name in ("checkpoint", "source_root"):
        if not Path(config[name]).exists():
            raise FileNotFoundError(f"PartField {name} is missing: {config[name]}")
    output = Path(config["output"]).resolve()
    if output == Path(config["input"]).resolve():
        raise ValueError("feature extraction output must be separate from its input")
    output.parent.mkdir(parents=True, exist_ok=True)
    worker_config = dict(config)
    for key in ("input", "output", "source_root", "checkpoint", "model_config"):
        if key in worker_config:
            worker_config[key] = str(Path(worker_config[key]).resolve())
    repo = Path(__file__).resolve().parents[2]
    with tempfile.TemporaryDirectory(prefix="partfield-worker-", dir=output.parent) as directory:
        request = Path(directory) / "request.json"
        write_json(request, worker_config)
        command = [str(config.get("python", sys.executable)), "-m", "category_priors.category_knowledge.partfield",
                   "--worker", str(request)]
        result = subprocess.run(command, cwd=repo, check=False, text=True, capture_output=True,
                                timeout=config.get("timeout_seconds"))
        log = output.with_suffix(".worker.log")
        log.write_text(result.stdout + "\n" + result.stderr, encoding="utf-8")
        if result.returncode:
            raise RuntimeError(f"official PartField worker failed (see {log}): {result.stderr[-2000:]}")
    extracted = read_input(output)
    if any(not np.array_equal(original[k], extracted[k]) for k in original):
        raise ValueError("PartField worker changed original point coordinates, IDs or ownership")
    with np.load(output, allow_pickle=False) as archive:
        features = archive["features"].copy()
    if features.shape != (len(original["xyz"]), PART_DIM) or not np.isfinite(features).all():
        raise ValueError("invalid point-aligned PartField output")
    point_path = output.with_suffix(".npy")
    np.save(point_path, features)
    input_path = Path(config["input"])
    if input_path.is_dir():
        graph = load_bundle(input_path, KnowledgeGraph)
        graph.part_features, graph.feature_valid = pool_annotated_features(graph, features)
        graph.metadata["missing_fields"] = [v for v in graph.metadata.get("missing_fields", []) if v != "partfield_features"]
        graph.metadata["partfield_normalization"] = str(output.with_suffix(".normalization.json"))
        save_bundle(graph, input_path)
        index_file = Path(config.get("feature_index", input_path.parent / "feature_index.json"))
        index = read_json(index_file) if index_file.is_file() else {"schema_version": 1, "features": {}}
        index.setdefault("features", {})[graph.uid] = os.path.relpath(point_path, index_file.parent)
        index["missing"] = [uid for uid in index.get("missing", []) if uid != graph.uid]
        write_json(index_file, index)
    return {"status": "extracted", "output": str(output), "point_features": str(point_path),
            "normalization": str(output.with_suffix(".normalization.json")),
            "points": len(original["xyz"]), "feature_dim": PART_DIM, "frozen": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", required=True)
    _worker(read_json(parser.parse_args().worker))
