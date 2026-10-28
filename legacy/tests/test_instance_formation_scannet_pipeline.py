import importlib.util
import json
from pathlib import Path
import struct
import zipfile

import pytest


_SCRIPT = Path(__file__).resolve().parents[1] / "experiments/instance_formation/scannet_pipeline.py"
_SPEC = importlib.util.spec_from_file_location("scannet_pipeline_test", _SCRIPT)
pipeline = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(pipeline)


def _splits():
    return dict(train=["scene0191_00", "scene0191_01"], development=["scene0119_00"],
                evaluation=["scene0100_00"], final_train=["scene0191_00", "scene0191_01", "scene0119_00"])


def test_physical_split_leakage_is_rejected():
    splits = _splits()
    splits["development"].append("scene0191_02")
    with pytest.raises(ValueError, match="Physical-scene leakage"):
        pipeline.validate_splits(splits)


def test_existing_roots_and_split_roles_are_preserved(tmp_path):
    scene = "scene0191_00"
    scan = tmp_path / "mesh" / scene
    scan.mkdir(parents=True)
    for suffix in pipeline.MESH_SUFFIXES:
        (scan / (scene + suffix)).write_text("source")
    raw = tmp_path / "legacy-raw"
    raw.mkdir()
    (raw / (scene + ".sens")).write_bytes(b"existing-sens")
    annotations = tmp_path / "labels" / scene
    annotations.mkdir(parents=True)
    (annotations / (scene + pipeline.INSTANCE_SUFFIX)).write_bytes(b"existing-zip")
    splits = tmp_path / "splits.json"
    splits.write_text(json.dumps(_splits()))
    paths = dict(scans_root=str(scan.parent), sens_roots=[str(raw)],
                 annotation_roots=[str(annotations.parent)], reconstruction_roots=[],
                 download_root=str(tmp_path / "download"), label_map=str(tmp_path / "labels.tsv"))
    plan = pipeline.make_plan(splits, "final_train", paths)
    assert plan["summary"]["physical_scenes"] == 2
    assert plan["summary"]["rgbd_ready"] == 1
    assert plan["scenes"][0]["sens"] == str(raw / (scene + ".sens"))
    assert plan["scenes"][2]["development_role"] == "development"
    assert not (tmp_path / "download").exists()
    with pytest.raises(ValueError, match="selected split"):
        pipeline.make_plan(splits, "train", paths, ["scene0119_00"])


def test_changed_split_is_rejected_before_execution(tmp_path):
    splits = tmp_path / "splits.json"
    splits.write_text(json.dumps(_splits()))
    plan = dict(splits_file=str(splits), splits_sha256="wrong", scenes=[])
    with pytest.raises(ValueError, match="Split file changed"):
        pipeline._selected_rows(plan, None)


def test_sensor_header_uses_actual_rgbd_dimensions(tmp_path):
    sensor = b"StructureSensor"
    path = tmp_path / "sample.sens"
    path.write_bytes(struct.pack("<IQ", 4, len(sensor)) + sensor + bytes(4 * 16 * 4) +
                     struct.pack("<2i4IfQ", 2, 1, 1296, 968, 640, 480, 1000., 1090))
    header = pipeline.check_sens(path)
    assert header["frames"] == 1090
    assert header["depth_size"] == [640, 480]
    assert header["depth_shift"] == 1000
    with zipfile.ZipFile(tmp_path / "labels.zip", "w") as archive:
        archive.writestr("instance-filt/200.png", b"frame-payload")
        archive.writestr("instance-filt/20.png", b"frame-payload")
    assert pipeline.check_annotations(tmp_path / "labels.zip") == {20, 200}
