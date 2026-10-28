import numpy as np
import pytest

from category_priors.category_knowledge.evaluation import evaluate_mapped_membership
from category_priors.category_knowledge.io import write_json, read_json, load_bundle, save_bundle
from category_priors.category_knowledge.scene_study import prepare_scene, run_scene
from category_priors.category_knowledge.types import TargetState, RegionGraph


def test_unmapped_truth_is_false_negative_and_duplicate_vertices_are_retained():
    result = evaluate_mapped_membership([0], [0, 1], [1, 1, 1, 1, 0], [1, 1, 1, 1, 0], [0, 0, 1, -1, 2])
    assert result["before"]["tp"] == 2
    assert result["before"]["fn"] == 2
    assert result["after"]["tp"] == 3
    assert result["after"]["fn"] == 1
    assert result["unmapped_target_count"] == 1
    assert result["after"]["iou"] == .75


def test_prepare_reconstructs_from_two_saved_views_and_replaces_legacy_owner(tmp_path, monkeypatch):
    source = tmp_path / "source"
    scene = source / "场景" / "scene-test"
    scene.mkdir(parents=True)
    np.savez(scene / "geometry.npz", xyz=np.random.default_rng(0).normal(size=(12, 3)).astype(np.float32))
    np.savez(scene / "members.npz", members=np.array([0, 3, 4, 5]))
    write_json(scene / "baseline.json", {"point_labels": [0]*6 + [1]*6,
        "instances": {"0": {"object_uid": "targetA", "class": "chair", "score": .6},
                      "1": {"object_uid": "other", "class": "table", "score": .6}}})
    views = []
    for frame in ("frame-0", "frame-1"):
        folder = scene / "观察" / "targetA" / frame
        folder.mkdir(parents=True)
        mass = np.zeros(12, np.float32)
        mass[:3] = .3
        np.savez(folder / "mass.npz", positive=mass, visible=np.full(12, .5), negative=np.full(12, .5)-mass)
        np.savez(folder / "prediction.npz", sam=np.ones((2, 2), bool))
        write_json(folder / "observation.json", {"status": "complete", "camera_uid": frame,
                                                  "point": {"gaussian_id": 0}})
        views.append({"camera_uid": frame, "image_name": frame, "role": "construction"})
    views.append({"camera_uid": "heldout", "image_name": "heldout", "role": "heldout"})
    write_json(scene / "目标.json", {"scene_id": "scene-test", "gaussian_count": 12,
        "baseline_file": str(scene / "baseline.json"), "evaluation_3d": {"must_not_be_opened": "missing"},
        "objects": [{"uid": "targetA", "category": "chair", "seed_point": [0, 0], "seed_view": "frame-0",
                     "members_file": str(scene / "members.npz"), "views": views}]})
    output = tmp_path / "prepared"
    result = prepare_scene({"source_root": str(source), "scene_id": "scene-test", "output": str(output),
                            "selected_uids": ["targetA"], "k_neighbors": 1})
    target = load_bundle(output / "targetA/target", TargetState)
    assert target.initial_g2_ids.tolist() == [0, 1, 2]
    assert target.identity_anchor_ids.tolist() == [0]
    payload = read_json(output / "g2-scene.json")["payload"]
    assert payload["point_labels"] == [0, 0, 0, -1, -1, -1] + [1]*6
    assert result["targets"][0]["local_scene_g2_symmetric_difference"] == 0
    with np.load(output / "targetA/evidence-frame-0.npz") as evidence:
        assert not evidence["external_mass"].any()
    with pytest.raises(FileExistsError):
        prepare_scene({"source_root": str(source), "scene_id": "scene-test", "output": str(output),
                       "selected_uids": ["targetA"]})
    # Exercise the actual paired runner with an intentionally over-expanding
    # generic head: original other-owner members still cannot be taken over.
    import category_priors.category_knowledge.model as learned
    import category_priors.category_knowledge.training as training
    from category_priors.category_knowledge.solver import MatchCosts
    from types import SimpleNamespace
    graph = load_bundle(output / "targetA/baseline-regions", RegionGraph)
    bank = tmp_path / "bank"
    write_json(bank / "index.json", {"graphs": []})
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"test checkpoint supplied by monkeypatch")
    arguments = {"root": str(output), "bank": str(bank), "checkpoint": str(checkpoint), "output": str(tmp_path / "result")}
    save_bundle(graph, output / "targetA/regions")
    with pytest.raises(ValueError, match="baseline preview"):
        run_scene(arguments)
    graph.metadata.pop("preview_only")
    graph.region_features[:] = 1
    graph.features[:] = 1
    graph.feature_valid[:] = True
    save_bundle(graph, output / "targetA/regions")
    costs = MatchCosts(np.tile([0., 10., 20.], (graph.region_count, 1)), np.empty((graph.region_count, 0)), np.zeros(graph.region_count))
    monkeypatch.setattr(learned, "build_costs", lambda *args, **kwargs: costs)
    monkeypatch.setattr(training, "load_checkpoint", lambda *args, **kwargs: (SimpleNamespace(text_dim=768), {}))
    run_scene(arguments)
    for mode in ("generic", "node", "structure"):
        scene_payload = read_json(tmp_path / "result/scene" / f"{mode}-scene.json")["payload"]
        other = next(int(key) for key, value in scene_payload["instances"].items() if value["object_uid"] == "other")
        assert np.flatnonzero(np.asarray(scene_payload["point_labels"]) == other).tolist() == list(range(6, 12))
        with np.load(tmp_path / "result/objects/targetA" / mode / "members.npz") as saved:
            if mode != "generic":
                assert saved["original_ids"].tolist() == [0, 1, 2]
