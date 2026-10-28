"""Tiny synthetic end-to-end exercise; never a real-data training result."""
from __future__ import annotations

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from category_priors.joint_instance import training
from category_priors.joint_instance.data import read_manifest, save_scene
from category_priors.joint_instance.types import ObservationGroup, RayBundle, SceneInput


def _write_scene(directory, scene_id, offset):
    xyz = torch.tensor([[0., 0., 0.], [.03, 0., .01], [.06, .01, 0.], [.09, 0., .02], [.12, .02, 0.],
                        [.5, 0., 0.], [.53, .02, .01], [.56, 0., .02], [.59, .01, 0.], [.62, 0., .01],
                        [1., 0., 0.], [1.3, .1, 0.]]) + offset
    features = torch.stack((xyz[:, 0], torch.sin(xyz[:, 0] * 3), xyz[:, 1]), -1)
    ids = torch.tensor([1] * 5 + [2] * 5 + [0] * 2)
    first = (ids == 1).float()
    part = first.clone(); part[3:5] = 0
    merged = (ids > 0).float()
    rays = RayBundle(torch.arange(len(xyz)), torch.arange(len(xyz)), torch.full((len(xyz),), .85),
                     torch.full((len(xyz),), .15), torch.zeros(len(xyz), dtype=torch.long))
    groups = [
        ObservationGroup("prompt-a", "view-0", torch.arange(len(xyz)),
                         torch.stack((first, part, merged)),
                         torch.tensor([[.4, .1, .2, .3], [.2, .1, .4, .3], [.8, .2, .1, .1]])),
        ObservationGroup("prompt-b", "view-0", torch.arange(len(xyz)),
                         (ids == 2).float()[None], torch.tensor([[.4, .2, .2, .3]])),
    ]
    scene = SceneInput(scene_id, scene_id.rsplit("_", 1)[0], xyz, features, rays, groups,
                       metadata={"feature_source": "synthetic_fixture_only"})
    input_path = directory / f"{scene_id}.npz"
    target_path = directory / f"{scene_id}-target.npz"
    save_scene(scene, input_path)
    np.savez_compressed(target_path, instance_ids=ids.numpy(), instance_classes=np.asarray([0, 1]))
    return {"scene_id": scene_id, "input": str(input_path), "target": str(target_path)}


def test_synthetic_train_resume_freeze_evaluate_preserves_physical_scene_isolation(tmp_path, monkeypatch):
    train_row = _write_scene(tmp_path, "scene9000_00", 0.)
    second_train_row = _write_scene(tmp_path, "scene9010_00", .05)
    evaluation_rows = [_write_scene(tmp_path, "scene9001_00", .1),
                       _write_scene(tmp_path, "scene9002_00", .2)]
    manifest = {"protocol": "synthetic_integration_only", "label_ids": [3, 5],
                "train": [train_row, second_train_row], "evaluation": evaluation_rows}
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    output = tmp_path / "training"
    original_load_targets = training.load_targets
    training_target_paths = {row["target"] for row in manifest["train"]}
    def training_labels_only(path):
        assert str(path) in training_target_paths
        return original_load_targets(path)
    monkeypatch.setattr(training, "load_targets", training_labels_only)
    original_augment = training.augment_evidence
    dropout_calls = []
    def tracked_augment(scene, view_dropout, ray_dropout):
        dropout_calls.append((view_dropout, ray_dropout))
        return original_augment(scene, view_dropout, ray_dropout)
    monkeypatch.setattr(training, "augment_evidence", tracked_augment)
    original_diagnostics = training._training_diagnostics
    def diagnostics_after_checkpoint(model, rows, device):
        checkpoint = torch.load(output / "checkpoint.pt", map_location="cpu", weights_only=False)
        assert checkpoint["step"] == len(dropout_calls)
        assert set(checkpoint["training_scenes"]) == {row["scene_id"] for row in rows}
        random_state = torch.get_rng_state().clone()
        result = original_diagnostics(model, rows, device)
        assert model.training and torch.equal(torch.get_rng_state(), random_state)
        return result
    monkeypatch.setattr(training, "_training_diagnostics", diagnostics_after_checkpoint)
    common = dict(epochs=2, seed=11, device="cpu", hidden_dim=8, objects=4,
                  regions=2, iterations=1, calibration_steps=1,
                  view_dropout=.35, ray_dropout=.15, diagnostic_every=1)
    checkpoint_path = training.train(manifest_path, output, max_steps=1, **common)
    first = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    assert first["step"] == 1
    assert first["protocol"] == "synthetic_integration_only"
    assert first["label_ids"] == [3, 5]
    assert first["training_physical_scenes"] == ["scene9000", "scene9010"]
    assert first["evidence_dropout"] == [.35, .15]
    assert first["diagnostic_every"] == 1
    assert first["observation_dim"] == 4  # Alternative rows must not inflate feature dimension.
    resumed_path = training.train(manifest_path, output, resume=checkpoint_path, max_steps=2, **common)
    resumed = torch.load(resumed_path, map_location="cpu", weights_only=False)
    assert resumed["step"] == 2
    assert any(not torch.equal(first["model"][name], value)
               for name, value in resumed["model"].items() if value.is_floating_point())
    history = [json.loads(line) for line in (output / "training.jsonl").read_text().splitlines()]
    assert [item["step"] for item in history if item["event"] == "optimizer_step"] == [1, 2]
    diagnostics = [item for item in history if item["event"] == "train_diagnostic"]
    assert len(diagnostics) == 4
    for step in (1, 2):
        assert {item["scene_id"] for item in diagnostics if item["step"] == step} == {
            train_row["scene_id"], second_train_row["scene_id"]}
    assert all(not item["augmented"] and item["gt_instances"] == 2 for item in diagnostics)
    assert all(0 <= item["hard_miou"] <= 1 and 0 <= item["recall_0_5"] <= 1 for item in diagnostics)
    assert all(item["known_class_instances"] == 2 and 0 <= item["known_class_accuracy"] <= 1
               for item in diagnostics)
    assert all(0 <= item["predicted_foreground_fraction"] <= 1 for item in diagnostics)
    assert dropout_calls == [(.35, .15), (.35, .15)]  # Diagnostics never augment.
    saved_checkpoint = checkpoint_path.read_bytes()
    saved_history = (output / "training.jsonl").read_bytes()
    # A larger epoch allowance cannot add a step once the global target is met.
    unchanged = training.train(manifest_path, output, resume=checkpoint_path, max_steps=2,
                               **dict(common, epochs=3))
    assert unchanged == checkpoint_path and checkpoint_path.read_bytes() == saved_checkpoint
    assert (output / "training.jsonl").read_bytes() == saved_history
    assert len(dropout_calls) == 2

    def labels_forbidden(*args, **kwargs):
        raise AssertionError("predict opened an annotation file")
    monkeypatch.setattr(training, "load_targets", labels_forbidden)
    prediction_dir = tmp_path / "frozen"
    prediction_paths = training.predict(resumed_path, manifest_path, prediction_dir, device="cpu")
    assert len(prediction_paths) == 2
    before_evaluation = {path: path.read_bytes() for path in prediction_paths}
    opened = []
    def annotations_after_all_predictions(path):
        assert all(prediction.exists() for prediction in prediction_paths)
        opened.append(str(path))
        return original_load_targets(path)
    monkeypatch.setattr(training, "load_targets", annotations_after_all_predictions)
    report = training.evaluate(manifest_path, prediction_dir)
    assert set(report["scenes"]) == {row["scene_id"] for row in evaluation_rows}
    assert all(item["gt_instances"] == 2 for item in report["scenes"].values())
    assert set(opened) == {row["target"] for row in evaluation_rows}
    assert "not_official_AP" in report["metric_scope"]
    assert all(path.read_bytes() == snapshot for path, snapshot in before_evaluation.items())

    # Different scans of one physical room cannot be assigned to different splits.
    leaking_manifest = dict(manifest, evaluation=[dict(evaluation_rows[0], scene_id="scene9000_01")])
    leaking_path = tmp_path / "leaking.json"
    leaking_path.write_text(json.dumps(leaking_manifest))
    with pytest.raises(ValueError, match="Physical scene leakage"):
        read_manifest(leaking_path)
    # An evaluation-only manifest also cannot hide a room used by the checkpoint.
    hidden_training_room = tmp_path / "checkpoint-leak.json"
    hidden_training_room.write_text(json.dumps(dict(manifest, train=[], evaluation=[train_row])))
    with pytest.raises(ValueError, match="physical training scene"):
        training.predict(resumed_path, hidden_training_room, tmp_path / "rejected", device="cpu")


def test_training_cli_passes_evidence_and_diagnostic_settings(tmp_path, monkeypatch):
    import sys
    from category_priors.joint_instance import __main__ as entrypoint
    calls = []
    def record_train(*args, **kwargs):
        calls.append(kwargs)
        return tmp_path / "checkpoint.pt"
    monkeypatch.setattr(training, "train", record_train)
    monkeypatch.setattr(sys, "argv", ["joint_instance", "train", "--manifest", "unused.json",
        "--output", str(tmp_path), "--view-dropout", ".35", "--ray-dropout", ".15",
        "--diagnostic-every", "7"])
    entrypoint.main()
    assert len(calls) == 1
    assert calls[0]["epochs"] == 500 and calls[0]["max_steps"] == 1000
    assert calls[0]["view_dropout"] == .35 and calls[0]["ray_dropout"] == .15
    assert calls[0]["diagnostic_every"] == 7
