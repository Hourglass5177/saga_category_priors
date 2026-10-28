"""Resumable frozen PartField bank extraction with bounded point-feature storage."""
from __future__ import annotations

import argparse
from dataclasses import replace
import gc
import hashlib
import os
from pathlib import Path
import subprocess
import time

import numpy as np

from .io import load_bundle, read_json, save_bundle, write_json
from .partfield import FrozenPartFieldEncoder, _sha256
from .pooling import pool_annotated_features
from .types import KnowledgeGraph, PART_DIM


def part_stratified_indices(labels, maximum=2048, *, seed=0, minimum_per_part=8):
    """Select real rows, preserving every nonempty annotated part and row order."""
    labels = np.asarray(labels)
    if labels.ndim != 1 or labels.dtype.kind not in "iu" or not len(labels) or labels.min() < 0:
        raise ValueError("sampling needs nonempty annotated integer point labels")
    if int(maximum) < 1 or int(minimum_per_part) < 1:
        raise ValueError("sample budget and minimum_per_part must be positive")
    parts = np.unique(labels)
    if len(parts) > maximum:
        raise ValueError("point budget is smaller than the number of annotated parts")
    if len(labels) <= maximum:
        return np.arange(len(labels), dtype=np.int64)
    rng = np.random.default_rng(seed)
    guaranteed = min(int(minimum_per_part), int(maximum) // len(parts))
    selected = np.zeros(len(labels), bool)
    for part in parts:
        rows = np.flatnonzero(labels == part)
        selected[rng.choice(rows, min(len(rows), guaranteed), replace=False)] = True
    remaining = int(maximum) - int(selected.sum())
    if remaining:
        selected[rng.choice(np.flatnonzero(~selected), remaining, replace=False)] = True
    return np.flatnonzero(selected)


def _array_digest(*arrays):
    digest = hashlib.sha256()
    for array in arrays:
        array = np.ascontiguousarray(array)
        digest.update(str((array.dtype.str, array.shape)).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def _atomic_npy(path, values):
    path = Path(path)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    with temporary.open("wb") as stream:
        np.save(stream, values, allow_pickle=False)
    os.replace(temporary, path)


def other_gpu_processes(gpu_index=0):
    result = subprocess.run(
        ["nvidia-smi", "-i", str(gpu_index), "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True, timeout=20)
    own = os.getpid()
    return [int(line.strip()) for line in result.stdout.splitlines()
            if line.strip().isdigit() and int(line.strip()) != own]


def _update_graph(graph, folder, features, rows, sidecar):
    view = replace(graph, points=graph.points[rows], point_parts=graph.point_parts[rows])
    full_counts = np.bincount(graph.point_parts, minlength=len(graph.part_names))
    sample_counts = np.bincount(view.point_parts, minlength=len(graph.part_names))
    weights = full_counts[view.point_parts] / sample_counts[view.point_parts]
    graph.part_features, graph.feature_valid = pool_annotated_features(view, features, point_weights=weights)
    graph.metadata["missing_fields"] = [item for item in graph.metadata.get("missing_fields", [])
                                        if item != "partfield_features"]
    graph.metadata["partfield_normalization"] = str(sidecar)
    graph.metadata["partfield_query_sampling"] = {
        "context": "full_annotated_object", "source_point_count": len(graph.points),
        "queried_point_count": len(rows), "storage_dtype": str(features.dtype),
        "original_points_and_geometry_preserved": True,
    }
    save_bundle(graph, folder)


def extract_bank(config):
    bank, output = Path(config["bank"]).resolve(), Path(config["output"]).resolve()
    output.mkdir(parents=True, exist_ok=True)
    graph_rows = read_json(bank / "index.json")["graphs"]
    selected_uids = set(config.get("uids", []))
    if selected_uids:
        graph_rows = [row for row in graph_rows if row["uid"] in selected_uids]
        if {row["uid"] for row in graph_rows} != selected_uids:
            raise ValueError("requested extraction UID is absent from bank")
    index_path = output / "feature_index.json"
    index = read_json(index_path) if index_path.is_file() else {"schema_version": 2, "features": {}}
    status_path = output / "status.json"
    dtype = np.dtype(config.get("storage_dtype", "float16"))
    if dtype not in (np.dtype("float16"), np.dtype("float32")):
        raise ValueError("storage_dtype must be float16 or float32")
    checkpoint_digest = _sha256(config["checkpoint"])
    if config.get("checkpoint_sha256") != checkpoint_digest:
        raise ValueError("batch extraction requires the exact declared checkpoint_sha256")
    base_seed = int(config.get("seed", 0))
    maximum = int(config.get("max_points", 2048))
    minimum = int(config.get("minimum_per_part", 8))
    flush_interval = int(config.get("index_flush_interval", 25))
    if flush_interval < 1:
        raise ValueError("index_flush_interval must be positive")
    signature = {
        "checkpoint_sha256": checkpoint_digest, "max_points": maximum,
        "minimum_per_part": minimum, "sampling_seed": base_seed,
        "storage_dtype": dtype.name, "context_points": int(config.get("context_points", 100000)),
        "precision": config.get("precision", "float16"),
        "source_revision": config.get("source_revision"),
        "source_model_sha256": _sha256(Path(config["source_root"]) / "partfield/model_trainer_pvcnn_only_demo.py"),
        "model_config_sha256": _sha256(config.get("model_config", Path(config["source_root"]) / "configs/final/demo.yaml")),
    }
    previous_signature = index.get("extraction_signature")
    if previous_signature is not None and previous_signature != signature:
        raise ValueError("existing feature index uses another extraction configuration; choose a new output")
    index.update(schema_version=2, extraction_signature=signature, bank=str(bank))
    encoder = None
    completed, reused = 0, 0
    started = time.monotonic()

    def progress(state, **extra):
        write_json(status_path, {"status": state, "pid": os.getpid(), "completed": completed,
                                "reused": reused, "total": len(graph_rows),
                                "elapsed_seconds": time.monotonic() - started, **extra})

    try:
        for number, row in enumerate(graph_rows):
            folder = bank / row["path"]
            graph = load_bundle(folder, KnowledgeGraph)
            if len(graph.points) > signature["context_points"]:
                raise ValueError("bank extraction requires the entire annotated object as encoder context")
            seed = (base_seed + int(hashlib.sha256(graph.uid.encode()).hexdigest()[:8], 16)) % 2**32
            rows = part_stratified_indices(graph.point_parts, maximum, seed=seed, minimum_per_part=minimum)
            # Stable opaque file names avoid depending on annotation UID syntax.
            stem = hashlib.sha256(graph.uid.encode()).hexdigest()[:24]
            feature_path, rows_path = output / f"{stem}.npy", output / f"{stem}.rows.npy"
            sidecar_path = output / f"{stem}.normalization.json"
            source_digest = _array_digest(graph.points, graph.point_parts)
            cached = False
            if feature_path.is_file() and rows_path.is_file() and sidecar_path.is_file():
                sidecar = read_json(sidecar_path)
                saved_rows = np.load(rows_path, allow_pickle=False)
                if (sidecar.get("extraction_signature") != signature or sidecar.get("uid") != graph.uid
                        or sidecar.get("source_points_labels_sha256") != source_digest
                        or not np.array_equal(rows, saved_rows)):
                    raise ValueError(f"saved features no longer match source or sampling: {graph.uid}")
                features = np.load(feature_path, allow_pickle=False, mmap_mode="r")
                if features.shape != (len(rows), PART_DIM) or features.dtype != dtype or not np.isfinite(features).all():
                    raise ValueError(f"saved feature cache is malformed: {graph.uid}")
                cached = True
            if not cached:
                if config.get("wait_for_idle_gpu", True):
                    while True:
                        busy = other_gpu_processes(int(config.get("physical_gpu_index", 0)))
                        if not busy:
                            break
                        if encoder is not None:
                            torch = encoder.torch
                            del encoder
                            encoder = None
                            gc.collect()
                            torch.cuda.empty_cache()
                        progress("waiting_for_gpu", current_uid=graph.uid, other_process_ids=busy)
                        time.sleep(min(60, max(5, float(config.get("idle_poll_seconds", 30)))))
                if encoder is None:
                    progress("loading_encoder", current_uid=graph.uid)
                    encoder = FrozenPartFieldEncoder(config)
                progress("extracting", current_uid=graph.uid)
                values, normalization = encoder.encode(graph.points, query_indices=rows)
                features = values.astype(dtype)
                if not np.isfinite(features).all():
                    raise ValueError("feature storage conversion produced nonfinite values")
                _atomic_npy(feature_path, features)
                _atomic_npy(rows_path, rows)
                normalization.update({"uid": graph.uid, "extraction_signature": signature,
                                      "source_points_labels_sha256": source_digest,
                                      "query_rows_sha256": _array_digest(rows),
                                      "sampling": "annotated_part_coverage_then_uniform_without_replacement",
                                      "labels_used_by_neural_encoder": False,
                                      "query_part_count": int(len(np.unique(graph.point_parts[rows])))})
                write_json(sidecar_path, normalization)
            _update_graph(graph, folder, features, rows, sidecar_path)
            index["features"][graph.uid] = {"path": feature_path.name, "point_indices": rows_path.name,
                                            "dtype": dtype.name, "context": "full_annotated_object",
                                            "normalization": sidecar_path.name}
            completed += 1
            reused += int(cached)
            if completed % flush_interval == 0:
                write_json(index_path, index)
                progress("extracting", current_uid=graph.uid)
            if completed % 25 == 0 or number == len(graph_rows) - 1:
                print(f"PartField {completed}/{len(graph_rows)} objects; {reused} reused", flush=True)
        index["missing"] = [row["uid"] for row in read_json(bank / "index.json")["graphs"]
                            if row["uid"] not in index["features"]]
        write_json(index_path, index)
        progress("complete", feature_index=str(index_path), missing=len(index["missing"]))
        return read_json(status_path)
    except BaseException as error:
        write_json(index_path, index)
        progress("interrupted" if isinstance(error, KeyboardInterrupt) else "failed", error=str(error))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    extract_bank(read_json(parser.parse_args().config))
