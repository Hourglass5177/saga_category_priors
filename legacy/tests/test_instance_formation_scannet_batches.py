import importlib.util
import json
from pathlib import Path
import sys

import pytest


_ROOT = Path(__file__).resolve().parents[1] / "experiments/instance_formation"
sys.path.insert(0, str(_ROOT))
_SPEC = importlib.util.spec_from_file_location("scannet_batches_test", _ROOT / "prepare_scannet_batches.py")
batches = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(batches)


def test_batch_plan_covers_every_scan_and_preserves_development(tmp_path):
    train = ["scene0001_01", "scene0001_00", "scene0002_00"]
    development = ["scene0003_00"]
    assert batches.physical_first(train) == ["scene0001_00", "scene0002_00", "scene0001_01"]
    plans = [dict(split=role, scenes=[dict(scene_id=s) for s in scenes])
             for role, scenes in (("train", train), ("development", development))]
    sizes = dict(files=[dict(scene_id=s, suffix=suffix, bytes=1000)
                        for s in train + development for suffix in (".sens", batches.pipeline.INSTANCE_SUFFIX)])
    queue = batches.make_batches(*plans, sizes, tmp_path / "archive", tmp_path / "active",
                                  archive_budget=2 * 1024 ** 2, batch_budget=3500)
    flattened = [s for row in queue["batches"] for s in row["scene_ids"]]
    assert len(flattened) == len(set(flattened)) == 4
    assert set(flattened) == set(train + development)
    assert queue["archive_allocated_bytes"] == 2 * 1024 ** 2
    assert all(row["download_bytes"] <= 3500 for row in queue["batches"])
    assert [s for row in queue["batches"] if row["split"] == "development" for s in row["scene_ids"]] == development
    assert any(row["sens_root"] == str(tmp_path / "active") for row in queue["batches"])


def test_unmeasured_files_cannot_start_a_download_plan(tmp_path):
    plan = dict(split="train", scenes=[dict(scene_id="scene0001_00")])
    dev = dict(split="development", scenes=[])
    sizes = dict(files=[dict(scene_id="scene0001_00", suffix=suffix, bytes=0)
                        for suffix in (".sens", batches.pipeline.INSTANCE_SUFFIX)])
    with pytest.raises(ValueError, match="Unmeasured"):
        batches.make_batches(plan, dev, sizes, tmp_path / "archive", tmp_path / "active")


def test_resume_requires_source_split_and_actual_exported_files(tmp_path):
    path = tmp_path / "scene.json"
    frame = dict(image="rgb.jpg", depth="depth.png")
    meta = dict(splits_sha256="split-hash", split="train", source_sens="sensor.sens",
                frame_stride=20, max_frames=None, frames=[frame])
    path.write_text(json.dumps(meta))
    plan = dict(splits_sha256="split-hash", split="train")
    row = dict(sens="sensor.sens")
    assert not batches._ready(path, plan, row, 20)
    for value in frame.values():
        (tmp_path / value).write_bytes(b"exported")
    assert batches._ready(path, plan, row, 20)
    assert not batches._ready(path, {**plan, "split": "development"}, row, 20)
    assert not batches._ready(path, plan, row, 10)


def test_evaluation_budget_reuses_existing_raw_before_allocating_archive(tmp_path):
    rows = [dict(scene_id="scene0001_00", sens="existing.sens", instance_archive=None, gaussian_ready=True),
            dict(scene_id="scene0002_00", sens=None, instance_archive=None, gaussian_ready=False)]
    sizes = dict(files=[dict(scene_id=r["scene_id"], suffix=suffix, bytes=1000)
                        for r in rows for suffix in (".sens", batches.pipeline.INSTANCE_SUFFIX)])
    queue = batches.make_evaluation_batches(dict(split="evaluation", scenes=rows), sizes,
                                             tmp_path / "archive", tmp_path / "active",
                                             archive_budget=1024 ** 2)
    assert queue["required_scans"] == 2
    assert queue["archive_allocated_bytes"] == 1024 ** 2
    assert queue["batches"][0]["scene_ids"] == ["scene0001_00"]
    assert queue["batches"][0]["download_bytes"] == 1000
    assert queue["batches"][1]["sens_root"] == str(tmp_path / "archive")
    assert list(queue["plans"]) == ["evaluation"]
