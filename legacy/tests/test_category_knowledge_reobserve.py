import sys
from pathlib import Path

import numpy as np
import pytest

from category_priors.category_knowledge import reobserve
from category_priors.category_knowledge.io import load_bundle, read_json, save_bundle, write_json
from category_priors.category_knowledge.types import RegionGraph, TargetState


def fixture():
    target = TargetState("scene:object", "scene", "shade", np.array([0]), np.array([0]),
                         scope_kind="part", excluded_camera_ids=["heldout"])
    graph = RegionGraph(target.target_uid, np.array([0, 2]), np.array([[0., 0, 0], [2., 0, 0]]),
        np.ones((2, 448)), np.arange(2), np.ones((2, 448)), np.zeros((2, 12)), np.zeros((2, 8)),
        evidence_refs=[{"camera_uid": "old"}], current_owner=np.array([3, 4]))
    request = {"camera_uid": "new", "max_new_views": 1, "max_local_refinements": 1,
               "refinement": {"point_coords": [[0, 0], [1, 1]], "point_labels": [1, 0]}}
    return target, graph, request


def projection():
    return {"original_ids": np.array([[0, 1], [2, -1]]), "maximum": np.ones((2, 2)), "opacity": np.ones((2, 2))}


def test_incomplete_config_persists_pending_job_without_models(tmp_path):
    target, graph, request = fixture()
    assert reobserve.execute_reobservation(request, target, graph, {}, tmp_path) is None
    job = read_json(tmp_path / "job.json")
    assert job["status"] == "pending_configuration" and not job["observation_added"]
    assert job["stages"] == [] and "runtime.native.python" in job["missing"]
    assert load_bundle(tmp_path / "original-regions").original_ids.tolist() == [0, 2]


@pytest.mark.parametrize("camera", ["old", "heldout"])
def test_existing_and_heldout_views_are_not_reobserved(tmp_path, camera):
    target, graph, request = fixture()
    request["camera_uid"] = camera
    with pytest.raises(ValueError, match="new.*heldout"):
        reobserve.execute_reobservation(request, target, graph, {}, tmp_path)


def test_positive_zero_id_anchor_requires_real_visibility():
    target, _, request = fixture()
    projected = projection()
    assert reobserve.anchored_refinement(target, request, projected)["point_labels"] == [1, 0]
    projected["maximum"][0, 0] = 0
    assert reobserve.anchored_refinement(target, request, projected) is None
    projected = projection()
    projected["original_ids"][0, 0] = 1
    assert reobserve.anchored_refinement(target, request, projected) is None


def test_selection_compares_only_refinement_scores_and_abstains_on_ties():
    _, _, request = fixture()
    mask = np.array([[True, False], [False, False]])
    other = np.array([[True, True], [False, False]])
    index = {"proposals": [
        {"key": "text", "source": "sam3_text", "score": 100., "metadata": {"score_kind": "concept_presence_times_detection"}},
        {"key": "a", "source": "sam3_refine", "score": .5, "metadata": {"score_kind": "predicted_mask_iou"}}]}
    selected = reobserve.select_refined_mask(index, {"text": other, "a": mask}, request["refinement"], mask.shape)
    assert selected[0]["key"] == "a"
    index["proposals"].append({**index["proposals"][-1], "key": "b"})
    assert reobserve.select_refined_mask(index, {"text": other, "a": mask, "b": other}, request["refinement"], mask.shape) is None


def test_stage_uses_explicit_argv_and_runs_to_exit(tmp_path):
    script = tmp_path / "entry.py"
    script.write_text("import sys\nprint(sys.argv[1:])\n", encoding="utf-8")
    job = {"stages": []}
    reobserve._run_stage("cpu", {"python": sys.executable, "entry_script": str(script)}, {"kind": "fixture"}, tmp_path, job)
    assert job["stages"][0]["returncode"] == 0
    assert "--config" in (tmp_path / "cpu.log").read_text()
    with pytest.raises(ValueError, match="argument list"):
        reobserve._command({"python": sys.executable, "entry_script": str(script), "launcher_argv": "echo bad"}, "config")


def test_executable_chain_adds_one_camera_and_retains_domain(tmp_path, monkeypatch):
    target, graph, request = fixture()
    old = tmp_path / "old"
    old.mkdir()
    np.savez_compressed(old / "camera.npz", original_ids=np.array([0, 2]), visible_mass=np.ones(2), target_mass=np.array([1., 0.]))
    write_json(old / "observations.json", {"observations": [{"camera_uid": "old", "arrays": "camera.npz"}]})
    runtime = {name: {"python": sys.executable, "entry_script": "explicit.py"} for name in ("native", "sam", "cpu", "partfield")}
    config = {"runtime": runtime, "scene_spec": "spec.json", "scene_assets": "assets.json", "scene_xyz": "scene.npz",
              "observations": str(old / "observations.json"), "partfield": {"source_root": "source", "checkpoint": "weights.pt"}}
    xyz = np.array([[0., 0, 0], [1., 0, 0], [2., 0, 0]], np.float32)
    called = []
    def stage(name, runtime, config, root, job):
        called.append(name)
        destination = Path(config["output"])
        destination.parent.mkdir(parents=True, exist_ok=True)
        if name == "project":
            destination.mkdir()
            np.savez_compressed(destination / "camera.npz", camera_uid=np.asarray("new"), **projection())
            write_json(destination / "projection.json", {"scene_xyz_sha256": reobserve.xyz_digest(xyz)})
        elif name == "sam":
            assert config["phrases"] == [] and config["refinement"]["point_labels"] == [1, 0]
            destination.mkdir()
            np.savez_compressed(destination / "masks.npz", mask=np.array([[True, True], [False, False]]))
            write_json(destination / "proposals.json", {"camera_uid": "new", "proposals": [
                {"key": "mask", "source": "sam3_refine", "score": .8, "metadata": {"score_kind": "predicted_mask_iou"}}]})
        elif name == "measure":
            assert config["external_masks"] == []
            destination.mkdir()
            np.savez_compressed(destination / "camera.npz", original_ids=np.arange(3), visible_mass=np.ones(3), target_mass=np.array([1., 1., 0.]))
            write_json(destination / "observations.json", {"observations": [{"camera_uid": "new", "arrays": "camera.npz"}]})
        elif name == "candidates":
            assert reobserve.arrays(config["source"])["original_ids"].tolist() == [0, 2]
            assert config["expected_scene_xyz_sha256"] == reobserve.xyz_digest(xyz)
            np.savez_compressed(destination, original_ids=np.arange(3), xyz=xyz)
        elif name == "partfield":
            values = reobserve.arrays(config["input"])
            np.savez_compressed(destination, **values, features=np.ones((3, 448)))
        elif name == "regions":
            from category_priors.category_knowledge.regions import build_region_graph
            from category_priors.category_knowledge.historical import load_camera_evidence
            values = reobserve.arrays(config["features"])
            rebuilt = build_region_graph(target, values["original_ids"], values["xyz"], values["features"],
                camera_evidence=load_camera_evidence(config["observations"]), current_owner=values["current_owner"],
                boundary_labels=values["boundary_labels"], n_clusters=1)
            save_bundle(rebuilt, destination)
    monkeypatch.setattr(reobserve, "_run_stage", stage)
    result = reobserve.execute_reobservation(request, target, graph, config, tmp_path / "job")
    assert called == ["project", "sam", "measure", "candidates", "partfield", "regions"]
    assert {row["camera_uid"] for row in result.evidence_refs} == {"old", "new"}
    assert result.original_ids.tolist() == [0, 1, 2]
    assert result.current_owner.tolist() == [3, -1, 4]
    assert result.metadata["local_refinement_count"] == 1
    assert not result.observations[:, 7].any()  # Mask exterior was never external evidence.
    assert read_json(tmp_path / "job/job.json")["observation_added"]


def test_replay_is_camera_indexed_and_preserves_coordinates(tmp_path):
    target, graph, request = fixture()
    updated = load_bundle(save_bundle(graph, tmp_path / "updated"))
    updated.evidence_refs.append({"camera_uid": "new"})
    save_bundle(updated, tmp_path / "updated")
    assert reobserve.precomputed_reobservation(request, target, graph,
        {"regions_by_camera": {"other": str(tmp_path / "updated")}}, tmp_path / "missing") is None
    result = reobserve.precomputed_reobservation(request, target, graph,
        {"regions_by_camera": {"new": str(tmp_path / "updated")}}, tmp_path / "replay")
    assert result.metadata["reobservation_kind"] == "precomputed_replay"
    result.xyz[0, 0] = 99.
    with pytest.raises(ValueError, match="coordinates"):
        reobserve.validate_update(request, target, graph, result)


def test_prepare_calibration_cli_calls_actual_adapter(tmp_path, monkeypatch):
    from experiments.category_knowledge.run import prepare
    from category_priors.category_knowledge import calibration
    calls = []
    def adapter(source, destination, **kwargs):
        calls.append((source, destination, kwargs))
        return Path(destination) / "manifest.json"
    monkeypatch.setattr(calibration, "prepare_calibration", adapter)
    result = prepare({"kind": "calibration", "source_root": "frozen", "output": str(tmp_path), "options": {"max_rows": 64}})
    assert calls == [("frozen", str(tmp_path), {"max_rows": 64})]
    assert result["manifest"] == str(tmp_path / "manifest.json")


def test_cli_replay_uses_one_camera_and_one_shared_graph(tmp_path):
    from experiments.category_knowledge.run import infer
    from category_priors.category_knowledge.model import CategoryKnowledgeModel
    from category_priors.category_knowledge.training import save_checkpoint
    target, graph, _ = fixture()
    # No owner observation -> unknown -> exactly one unused candidate camera.
    save_bundle(target, tmp_path / "target")
    save_bundle(graph, tmp_path / "regions")
    updated = load_bundle(tmp_path / "regions")
    updated.evidence_refs.append({"camera_uid": "new"})
    updated.metadata["local_refinement_count"] = 1
    save_bundle(updated, tmp_path / "updated")
    save_checkpoint(CategoryKnowledgeModel(text_dim=768), tmp_path / "model.pt")
    infer({"target": str(tmp_path / "target"), "regions": str(tmp_path / "regions"),
        "checkpoint": str(tmp_path / "model.pt"), "output": str(tmp_path / "result"),
        "reobserve": {"kind": "precomputed_replay", "regions_by_camera": {"new": str(tmp_path / "updated")},
                      "cameras": [{"camera_uid": "heldout", "visible_regions": [0, 1]},
                                  {"camera_uid": "new", "visible_regions": [0, 1]}]}})
    original = read_json(tmp_path / "result/comparison.json")
    repeated = read_json(tmp_path / "result/reobserved/comparison.json")
    assert original["setting"] == "fixed_observations"
    assert repeated["setting"] == "precomputed_replay" and repeated["new_camera_uid"] == "new"
    assert repeated["acquisition_shared_across_modes"]
    assert set(repeated["modes"]) == {"generic", "node", "structure"}
    assert len(load_bundle(tmp_path / "result/reobserved/regions").evidence_refs) == 2
    # A regions option dictionary is an execution setting, never a replay path.
    infer({"target": str(tmp_path / "target"), "regions": str(tmp_path / "regions"),
        "checkpoint": str(tmp_path / "model.pt"), "output": str(tmp_path / "pending"),
        "reobserve": {"regions": {"n_clusters": 4},
                      "cameras": [{"camera_uid": "new", "visible_regions": [0, 1]}]}})
    assert read_json(tmp_path / "pending/reobserved/job.json")["status"] == "pending_configuration"
    assert not (tmp_path / "pending/reobserved/comparison.json").exists()
    graph.text_features = np.ones((2, 512), np.float32)
    save_bundle(graph, tmp_path / "wrong-text")
    with pytest.raises(ValueError, match="checkpoint text_dim=768"):
        infer({"target": str(tmp_path / "target"), "regions": str(tmp_path / "wrong-text"),
            "checkpoint": str(tmp_path / "model.pt"), "output": str(tmp_path / "wrong")})
    assert not (tmp_path / "wrong").exists()


def test_train_resolves_feature_paths_and_rejects_semantic_only(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from experiments.category_knowledge import run
    from category_priors.category_knowledge import samples
    bank = [SimpleNamespace(uid=name, concept=concept, provenance={"dataset": "PartNet"},
        metadata={"split": split, "training_role": "main_structure_supervision"})
        for name, concept, split in (("a", "chair", "train"), ("b", "table", "train"), ("c", "chair", "val"))]
    monkeypatch.setattr(run, "load_knowledge_bank", lambda path: bank)
    write_json(tmp_path / "features/index.json", {"features": {"a": "relative.npy"}})
    class Captured(Exception):
        pass
    def capture(query, reference, features, **kwargs):
        assert features["a"] == str((tmp_path / "features/relative.npy").resolve())
        raise Captured
    monkeypatch.setattr(samples, "make_training_samples", capture)
    config = {"bank": "bank", "feature_index": str(tmp_path / "features/index.json")}
    with pytest.raises(Captured):
        run.train(config)
    bank[0].metadata["training_role"] = "semantic_adapter_only"
    with pytest.raises(ValueError, match="semantic_adapter_only"):
        run.train(config)
