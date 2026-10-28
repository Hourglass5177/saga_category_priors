"""Resume full official CAD validation with paired train-only top-k retrieval."""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import multiprocessing
import os
from pathlib import Path
import time


def _digest(path):
    digest = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 ** 2), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_rows(path):
    """Recover only a truncated final append; reject other corrupt output."""
    if not path.exists():
        return []
    rows, valid_end = [], 0
    with path.open("rb") as stream:
        lines = stream.readlines()
    for index, line in enumerate(lines):
        try:
            row = json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError):
            if index != len(lines) - 1 or line.endswith(b"\n"):
                raise ValueError("validation JSONL contains a corrupt completed record")
            with path.open("r+b") as stream:
                stream.truncate(valid_end)
            break
        if not line.endswith(b"\n"):
            # Complete JSON without its newline is also an incomplete append.
            with path.open("r+b") as stream:
                stream.truncate(valid_end)
            break
        rows.append(row)
        valid_end += len(line)
    if len({row["physical_object_uid"] for row in rows}) != len(rows):
        raise ValueError("validation JSONL contains duplicate physical objects")
    return rows


def _validation_assets(cfg, config_path, threads):
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = str(threads)
    import torch
    from category_priors.category_knowledge.io import read_json
    from category_priors.category_knowledge.samples import AugmentationConfig
    from category_priors.category_knowledge.streaming import IndexedKnowledgeStore, ObjectSampleSource
    from category_priors.category_knowledge.training import load_checkpoint
    torch.set_num_threads(threads)

    def path(value, base=config_path.parent):
        value = Path(value)
        return value if value.is_absolute() else base / value

    training_path = path(cfg["training_config"])
    training = read_json(training_path)
    feature_path = path(training["feature_index"], training_path.parent)
    store = IndexedKnowledgeStore(path(training["bank"], training_path.parent), feature_path,
                                  expected_objects=training.get("expected_objects"), concepts=training.get("concepts"),
                                  required_text_dim=training.get("required_text_dim"), **training.get("cache", {}))
    source = ObjectSampleSource(store, "validation", augmentations=int(cfg.get("augmentations", 1)),
                                seed=int(cfg.get("seed", 0)), config=AugmentationConfig(**training.get("augmentation", {})))
    if len(source.graph_uids) != int(cfg["expected_validation_graphs"]):
        raise ValueError("validation graph count differs from the required full official split")
    checkpoint = path(cfg["checkpoint"])
    model, information = load_checkpoint(checkpoint, device="cpu")
    trained = information.get("training") or {}
    if trained.get("validation_object_uids") != source.object_uids:
        raise ValueError("checkpoint does not declare the same complete validation physical-object split")
    if set(trained.get("train_object_uids", [])) & set(source.object_uids):
        raise ValueError("checkpoint trained on a validation query object")
    return store, source, model, feature_path, checkpoint


def _evaluate_object(uid, cfg, store, source, model, retrieval):
    from category_priors.category_knowledge.streaming_validation import evaluate_sample, sample_target
    if uid not in source.by_physical:
        raise KeyError(f"unknown validation physical object: {uid}")
    samples = []
    for sample in source.iter_object_samples(uid, 0):
        query, _ = store.get(sample.metadata["query_graph_uid"])
        target = sample_target(sample, query.concept)
        references = retrieval.retrieve(target, sample.regions, top_k=int(cfg.get("top_k", 3)))
        samples.append(evaluate_sample(model, sample, query, references, top_k=int(cfg.get("top_k", 3)),
                                       time_limit=float(cfg.get("time_limit", 10)),
                                       change_weight=float(cfg.get("change_weight", .1))))
    if not samples or len(samples) != source.sample_count(uid):
        raise ValueError("incomplete validation object")
    return {"physical_object_uid": uid, "samples": samples}


def _initialize_worker(cfg, config_path, index_path, data_fingerprint, model_digest):
    """Spawned workers own their inputs and only read the prebuilt index."""
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    import torch
    torch.set_num_interop_threads(1)
    store, source, model, _, checkpoint = _validation_assets(cfg, Path(config_path), 1)
    if store.fingerprint != data_fingerprint or _digest(checkpoint) != model_digest:
        raise ValueError("validation worker inputs changed after coordinator initialization")
    import numpy as np
    from category_priors.category_knowledge.streaming_retrieval import StreamingReferenceIndex
    # Its public constructor may rebuild stale indexes. Workers must never do
    # that; restore only the validated cached fields used by retrieve().
    retrieval = StreamingReferenceIndex.__new__(StreamingReferenceIndex)
    retrieval.store = store
    retrieval.uids = sorted(uid for uid, record in store.records.items() if record.split == "train")
    with np.load(index_path, allow_pickle=False) as arrays:
        metadata = json.loads(str(arrays["metadata"].item()))
        if metadata.get("store_fingerprint") != store.fingerprint or metadata.get("uids") != retrieval.uids:
            raise ValueError("validation worker requires the coordinator's complete retrieval cache")
        retrieval.rows = metadata["rows"]
        retrieval.means = np.asarray(arrays["means"], np.float32)
    if retrieval.means.shape != (len(retrieval.uids), 448) or not np.isfinite(retrieval.means).all():
        raise ValueError("invalid frozen retrieval mean index")
    global _WORKER_STATE
    _WORKER_STATE = (cfg, store, source, model, retrieval)


def _worker_object(uid):
    return _evaluate_object(uid, *_WORKER_STATE)


def _parallel_objects(uids, cfg, config_path, index_path, fingerprints, workers):
    """Keep at most one in-flight object per worker and yield input order."""
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=_initialize_worker,
                             initargs=(cfg, str(config_path), str(index_path), fingerprints["data"], fingerprints["model"])) as pool:
        remaining, pending = iter(uids), deque()
        for uid in remaining:
            pending.append((uid, pool.submit(_worker_object, uid)))
            if len(pending) == workers:
                break
        try:
            while pending:
                uid, future = pending.popleft()
                row = future.result()
                if row["physical_object_uid"] != uid:
                    raise ValueError("validation worker returned a different physical object")
                yield row
                next_uid = next(remaining, None)
                if next_uid is not None:
                    pending.append((next_uid, pool.submit(_worker_object, next_uid)))
        finally:
            for _, future in pending:
                future.cancel()


def run_validation(cfg, *, config_path=None, resume=False):
    config_path = Path(config_path).resolve() if config_path is not None else Path.cwd() / "config.json"
    threads, workers = int(cfg.get("cpu_threads", 4)), int(cfg.get("workers", 1))
    if threads < 1 or workers not in (1, 2):
        raise ValueError("cpu_threads must be positive and workers must be 1 or 2")
    store, source, model, feature_path, checkpoint = _validation_assets(cfg, config_path, threads)
    from category_priors.category_knowledge.io import read_json, write_json
    from category_priors.category_knowledge.streaming_retrieval import StreamingReferenceIndex
    from category_priors.category_knowledge.streaming_validation import aggregate_rows
    output = Path(cfg["output"])
    output = output if output.is_absolute() else config_path.parent / output
    output.mkdir(parents=True, exist_ok=True)
    fingerprints = {"config": sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest(),
                    "data": store.fingerprint, "model": _digest(checkpoint)}
    from category_priors import category_knowledge
    source_root = Path(category_knowledge.__file__).parent
    code = sha256()
    for filename in ("model.py", "samples.py", "streaming.py", "streaming_retrieval.py", "streaming_validation.py",
                     "geometry.py", "hierarchy.py", "pooling.py", "retrieval.py", "solver.py", "integration.py", "types.py"):
        code.update((source_root / filename).read_bytes())
    fingerprints["implementation"] = code.hexdigest()
    manifest_path, rows_path = output / "run.json", output / "objects.jsonl"
    if manifest_path.exists():
        previous = read_json(manifest_path)
        if not resume:
            raise ValueError("validation output exists; use --resume or choose another output")
        if previous.get("fingerprints") != fingerprints:
            raise ValueError("validation inputs, settings or selected model changed since the saved run")
    elif rows_path.exists():
        raise ValueError("validation JSONL has no input manifest")
    else:
        write_json(manifest_path, {"config": cfg, "fingerprints": fingerprints,
                                  "execution": {"workers": workers, "worker_cpu_threads": 1 if workers > 1 else threads},
                                  "domain": "same official CAD validation objects used for model selection; augmented mechanism diagnostic",
                                  "independent_test": False, "real_scene_generalization": False,
                                  "full_context_features_before_augmentation": True, "partial_input_reencoded": False,
                                  "expected_physical_objects": len(source.object_uids), "expected_graphs": len(source.graph_uids),
                                  "train_reference_graphs": len(source.reference_uids), "paired_modes": ["generic", "node", "structure"]})
    rows = _read_rows(rows_path)
    by_uid = {row["physical_object_uid"]: row for row in rows}
    for uid, row in by_uid.items():
        if uid not in source.by_physical:
            raise ValueError("saved validation row does not belong to the required split")
        keys = [(sample["query_graph_uid"], sample["augmentation"]) for sample in row["samples"]]
        expected = {(graph, index) for graph in source.by_physical[uid] for index in range(source.augmentations)}
        if len(keys) != len(set(keys)) or set(keys) != expected:
            raise ValueError("saved physical object lacks the complete required graph/augmentation coverage")
    started, last_print = time.time(), 0.

    def progress(value):
        nonlocal last_print
        value = {**value, "updated_at_unix": time.time(), "cache": store.stats()}
        write_json(output / "progress.json", value)
        if time.time() - last_print >= 60 or value.get("objects_done", 0) % 100 == 0 or value["phase"] == "complete":
            print(json.dumps(value, sort_keys=True), flush=True)
            last_print = time.time()

    index_path = feature_path.parent / "retrieval_index.npz"
    retrieval = StreamingReferenceIndex(store, index_path, progress_callback=progress)
    remaining = [uid for uid in source.object_uids if uid not in by_uid]
    if workers > 1 and remaining:
        # Set inherited limits before spawn imports numerical libraries.
        for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            os.environ[key] = "1"
        completed = _parallel_objects(remaining, cfg, config_path, index_path, fingerprints, workers)
    else:
        completed = (_evaluate_object(uid, cfg, store, source, model, retrieval) for uid in remaining)
    for row in completed:
        uid = row["physical_object_uid"]
        with rows_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        rows.append(row)
        by_uid[uid] = row
        progress({"phase": "validation", "objects_done": len(rows), "objects_total": len(source.object_uids),
                  "elapsed_seconds": time.time() - started})
    report = aggregate_rows(rows, expected_object_uids=source.object_uids, expected_graph_uids=source.graph_uids,
                            augmentations=source.augmentations)
    if not report["coverage"]["complete"]:
        raise ValueError("full official validation coverage was not achieved")
    write_json(output / "report.json", {**report, "fingerprints": fingerprints})
    progress({"phase": "complete", "objects_done": len(rows), "objects_total": len(source.object_uids),
              "elapsed_seconds": time.time() - started, "report": str(output / "report.json")})
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    path = Path(args.config).resolve()
    run_validation(json.loads(path.read_text(encoding="utf-8-sig")), config_path=path, resume=args.resume)


if __name__ == "__main__":
    main()
