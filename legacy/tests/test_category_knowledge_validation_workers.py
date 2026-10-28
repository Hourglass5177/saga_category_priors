"""Spawned validation must preserve serial results and resumable object order."""
import json
import os

import pytest
import torch

from category_priors.category_knowledge.io import write_json
from category_priors.category_knowledge.model import CategoryKnowledgeModel
from category_priors.category_knowledge.training import TrainingResult, save_checkpoint
from experiments.category_knowledge import validate_streaming as validation_runner
from test_category_knowledge_streaming import _bank


def _without_runtime(value):
    if isinstance(value, dict):
        return {key: _without_runtime(item) for key, item in value.items()
                if key not in {"seconds", "scoring_seconds"}}
    if isinstance(value, list):
        return [_without_runtime(item) for item in value]
    return value


def _read_objects(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@pytest.fixture()
def validation_inputs(tmp_path, monkeypatch):
    # run_validation sets these process-wide; restore the caller after the test.
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        monkeypatch.setenv(key, os.environ.get(key, "1"))
    original_threads = torch.get_num_threads()
    bank, features = _bank(tmp_path, sparse=False)
    write_json(tmp_path / "training.json", {
        "bank": str(bank), "feature_index": str(features), "expected_objects": 4,
        "cache": {"max_cached_objects": 2},
        "augmentation": {"max_points": 40, "max_fragments": 1,
                         "merge_probability": .25, "distractor_probability": 1.0},
    })
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2026)
        model = CategoryKnowledgeModel(text_dim=8)
    identity = TrainingResult(
        history=[], best_epoch=0, best_validation_loss=0.0,
        train_object_uids=["cad:shape0", "cad:shape1"],
        validation_object_uids=["cad:shape2", "cad:shape3"], config={},
    )
    save_checkpoint(model, tmp_path / "model.pt", result=identity,
                    metadata={"purpose": "validation worker equivalence fixture"})
    cfg = {"training_config": "training.json", "checkpoint": "model.pt",
           "expected_validation_graphs": 2, "augmentations": 2, "seed": 13,
           "cpu_threads": 1, "top_k": 3, "time_limit": 10.0}
    try:
        yield cfg
    finally:
        torch.set_num_threads(original_threads)


def test_spawned_validation_matches_serial_and_resumes_truncated_tail(tmp_path, validation_inputs, monkeypatch):
    pool_calls = []
    original_executor = validation_runner.ProcessPoolExecutor

    def recorded_executor(*args, **kwargs):
        pool_calls.append((kwargs["max_workers"], kwargs["mp_context"].get_start_method()))
        return original_executor(*args, **kwargs)

    monkeypatch.setattr(validation_runner, "ProcessPoolExecutor", recorded_executor)
    serial_cfg = {**validation_inputs, "output": "serial", "workers": 1}
    parallel_cfg = {**validation_inputs, "output": "parallel", "workers": 2}
    serial_path, parallel_path = tmp_path / "serial.json", tmp_path / "parallel.json"
    write_json(serial_path, serial_cfg)
    write_json(parallel_path, parallel_cfg)

    serial_report = validation_runner.run_validation(serial_cfg, config_path=serial_path)
    assert pool_calls == []
    retrieval_path = tmp_path / "features" / "retrieval_index.npz"
    retrieval_mtime, retrieval_bytes = retrieval_path.stat().st_mtime_ns, retrieval_path.read_bytes()
    parallel_report = validation_runner.run_validation(parallel_cfg, config_path=parallel_path)
    assert pool_calls == [(2, "spawn")]
    assert retrieval_path.stat().st_mtime_ns == retrieval_mtime
    assert retrieval_path.read_bytes() == retrieval_bytes
    serial_rows = _read_objects(tmp_path / "serial" / "objects.jsonl")
    parallel_rows_path = tmp_path / "parallel" / "objects.jsonl"
    parallel_rows = _read_objects(parallel_rows_path)

    assert _without_runtime(parallel_rows) == _without_runtime(serial_rows)
    assert _without_runtime(parallel_report) == _without_runtime(serial_report)
    assert [row["physical_object_uid"] for row in parallel_rows] == ["cad:shape2", "cad:shape3"]
    assert [(sample["query_graph_uid"], sample["augmentation"])
            for row in parallel_rows for sample in row["samples"]] == [
                ("shape2", 0), ("shape2", 1), ("shape3", 0), ("shape3", 1)]
    assert parallel_report["coverage"]["complete"]
    assert parallel_report["coverage"]["processed_samples"] == 4
    for row in parallel_rows:
        for sample in row["samples"]:
            assert set(sample["retrieved_reference_uids"]) == {"shape0", "shape1"}
            assert set(sample["modes"]) == {"generic", "node", "structure"}
            assert all(mode["solver_limit_calls"] == 0 for mode in sample["modes"].values())

    complete_bytes = parallel_rows_path.read_bytes()
    resumed_report = validation_runner.run_validation(parallel_cfg, config_path=parallel_path, resume=True)
    assert pool_calls == [(2, "spawn")]
    assert retrieval_path.stat().st_mtime_ns == retrieval_mtime
    assert retrieval_path.read_bytes() == retrieval_bytes
    assert parallel_rows_path.read_bytes() == complete_bytes
    assert _without_runtime(resumed_report) == _without_runtime(parallel_report)

    # Keep the first complete object and an interrupted append of the last one.
    lines = complete_bytes.splitlines(keepends=True)
    assert len(lines) == 2 and all(line.endswith(b"\n") for line in lines)
    complete_prefix = b"".join(lines[:-1])
    parallel_rows_path.write_bytes(complete_prefix + lines[-1][:len(lines[-1]) // 2])
    recovered_report = validation_runner.run_validation(parallel_cfg, config_path=parallel_path, resume=True)
    assert pool_calls == [(2, "spawn"), (2, "spawn")]
    assert retrieval_path.stat().st_mtime_ns == retrieval_mtime
    assert retrieval_path.read_bytes() == retrieval_bytes
    recovered_bytes = parallel_rows_path.read_bytes()
    assert recovered_bytes.startswith(complete_prefix)
    assert recovered_bytes.endswith(b"\n")
    assert _without_runtime(_read_objects(parallel_rows_path)) == _without_runtime(parallel_rows)
    assert _without_runtime(recovered_report) == _without_runtime(parallel_report)


def test_worker_failure_keeps_only_complete_objects_and_resume_finishes(tmp_path, validation_inputs, monkeypatch):
    cfg = {**validation_inputs, "output": "worker_failure", "workers": 2}
    config_path = tmp_path / "worker_failure.json"
    write_json(config_path, cfg)
    original_parallel = validation_runner._parallel_objects

    def with_missing_object(uids, *args, **kwargs):
        # The real spawned worker raises after the first ordered result succeeds.
        return original_parallel([uids[0], "missing"], *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(validation_runner, "_parallel_objects", with_missing_object)
        with pytest.raises(KeyError, match="missing"):
            validation_runner.run_validation(cfg, config_path=config_path)

    rows_path = tmp_path / "worker_failure" / "objects.jsonl"
    completed_prefix = rows_path.read_bytes()
    assert completed_prefix.endswith(b"\n")
    assert len(completed_prefix.splitlines()) == 1
    rows = _read_objects(rows_path)
    assert [row["physical_object_uid"] for row in rows] == ["cad:shape2"]
    assert [(sample["query_graph_uid"], sample["augmentation"]) for sample in rows[0]["samples"]] == [
        ("shape2", 0), ("shape2", 1)]
    assert not (rows_path.parent / "report.json").exists()

    report = validation_runner.run_validation(cfg, config_path=config_path, resume=True)
    assert rows_path.read_bytes().startswith(completed_prefix)
    rows = _read_objects(rows_path)
    assert [row["physical_object_uid"] for row in rows] == ["cad:shape2", "cad:shape3"]
    assert [(sample["query_graph_uid"], sample["augmentation"])
            for row in rows for sample in row["samples"]] == [
                ("shape2", 0), ("shape2", 1), ("shape3", 0), ("shape3", 1)]
    assert report["coverage"]["complete"]
    assert report["coverage"]["processed_samples"] == 4
