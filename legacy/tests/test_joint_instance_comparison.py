"""Fixed-denominator, annotation-barrier and physical-scene comparison checks."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from category_priors.joint_instance import comparison
from category_priors.joint_instance.evaluation import FrozenPredictions, save_frozen_predictions


def _comparison_inputs(tmp_path):
    directories = {name: tmp_path / name for name in ("baseline", "generic", "category")}
    rows = []
    scenes = ("scene0001_00", "scene0001_01", "scene0002_00")
    for scene in scenes:
        target, mapping = tmp_path / f"{scene}-target.npz", tmp_path / f"{scene}-mapping.npy"
        # The last GT object has no source Gaussian, so it must stay a false
        # negative after geometry transfer rather than disappear from recall.
        np.savez(target, instance_ids=np.array([1, 1, 2, 2, 0, 0, 0, -1, 3]),
                 instance_classes=np.array([0, -1, 1]))
        np.save(mapping, np.r_[np.arange(8), -1])
        rows.append(dict(scene_id=scene, mesh_target=target.name, mesh_mapping=mapping.name))
        for name, directory in directories.items():
            if name == "category":
                ids = [1, 1, 2, 2, 0, 0, 3, 0] if scene.startswith("scene0001") else [0] * 8
                classes = [0, -1, -1]
            else:
                ids, classes = [1, 1, 0, 0, 2, 2, 0, 3], [0, -1, 1]
            frozen = FrozenPredictions(torch.tensor(ids), torch.tensor(classes), torch.ones(3),
                                       scene, scene.rsplit("_", 1)[0])
            save_frozen_predictions(frozen, directory / f"{scene}.npz")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(dict(protocol="diagnostic", label_ids=[1, 2], evaluation=rows)))
    return manifest, directories


def test_comparison_loads_complete_grid_before_gt_and_preserves_unknown_and_unrepresented(tmp_path, monkeypatch):
    manifest, directories = _comparison_inputs(tmp_path)
    loaded, target_reads = [], []
    load_predictions, load_targets = comparison.load_frozen_predictions, comparison.load_targets

    def tracked_prediction(path):
        result = load_predictions(path)
        loaded.append(Path(path))
        return result

    def tracked_target(path):
        assert len(loaded) == 9
        target_reads.append(Path(path))
        return load_targets(path)

    monkeypatch.setattr(comparison, "load_frozen_predictions", tracked_prediction)
    monkeypatch.setattr(comparison, "load_targets", tracked_target)
    original_bytes = {path: path.read_bytes() for directory in directories.values() for path in directory.glob("*.npz")}
    result = comparison.compare_frozen(manifest, directories, "baseline", tmp_path / "comparison.json")
    assert len(target_reads) == 3
    assert result["all_predictions_loaded_before_targets"]
    assert result["fixed_denominators"]["scene0001_00"]["gt_instances"] == 3
    assert result["fixed_denominators"]["scene0001_00"]["unknown_class_gt_instances"] == 1
    assert result["geometry_transfer"]["scene0001_00"]["unrepresented_vertices"] == 1
    category = result["conditions"]["category"]
    assert category["scenes"]["scene0001_00"]["unknown_class_prediction_instances"] == 2
    assert category["scenes"]["scene0001_00"]["thresholds"]["0.5"]["recall"] == pytest.approx(2 / 3)
    assert category["physical_scenes"]["scene0001"]["gt_instance_observations"] == 6
    # Two repeated reconstructions of physical scene 1 cannot give that physical
    # scene twice the dataset-level weight of physical scene 2.
    assert category["summary"]["physical_scenes"] == 2
    assert category["summary"]["physical_scene_macro_mean_iou"] == pytest.approx(1 / 3)
    assert category["summary"]["physical_scene_macro_recall"]["0.5"] == pytest.approx(1 / 3)
    pair = result["comparisons"]["category_vs_generic"]
    scene_pair = pair["scenes"]["scene0001_00"]
    assert scene_pair["rescued"] == 1
    assert scene_pair["delta_false_positive"] == 0
    assert scene_pair["new_false_positive_count"] == 1
    assert scene_pair["removed_false_positive_count"] == 1
    assert pair["summary"]["rescued"] == 2
    assert pair["summary"]["lost"] == 1
    assert pair["summary"]["new_false_positive_count"] == 2
    assert pair["summary"]["delta_false_positive"] == -1
    assert pair["summary"]["physical_scene_macro_delta_mean_iou"] == pytest.approx(0)
    assert all(path.read_bytes() == content for path, content in original_bytes.items())


def test_missing_prediction_or_invalid_geometry_does_not_open_any_gt(tmp_path, monkeypatch):
    manifest, directories = _comparison_inputs(tmp_path)
    target_calls = []
    monkeypatch.setattr(comparison, "load_targets", lambda path: target_calls.append(path))
    missing = directories["category"] / "scene0002_00.npz"
    content = missing.read_bytes()
    missing.unlink()
    with pytest.raises(FileNotFoundError, match="All condition/scene predictions"):
        comparison.compare_frozen(manifest, directories, "baseline", tmp_path / "missing.json")
    assert target_calls == []
    missing.write_bytes(content)
    np.save(tmp_path / "scene0002_00-mapping.npy", np.array([0.0, 1.0]))
    with pytest.raises(ValueError, match="integer mesh"):
        comparison.compare_frozen(manifest, directories, "baseline", tmp_path / "invalid.json")
    assert target_calls == []
    assert not (tmp_path / "missing.json").exists()
    assert not (tmp_path / "invalid.json").exists()


def test_comparison_refuses_to_replace_existing_results(tmp_path, monkeypatch):
    output = tmp_path / "existing.json"
    output.write_text('{"previous": "result"}')
    monkeypatch.setattr(comparison, "load_targets", lambda path: pytest.fail("No targets should be read"))
    with pytest.raises(FileExistsError, match="Keep existing"):
        comparison.compare_frozen(tmp_path / "unused-manifest.json", {"category": tmp_path}, "category", output)
    assert output.read_text() == '{"previous": "result"}'
