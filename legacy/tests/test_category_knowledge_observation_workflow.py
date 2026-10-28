import json
import numpy as np
import pytest

from category_priors.category_knowledge.io import load_bundle, save_bundle, write_json
from category_priors.category_knowledge.observations import (
    QwenKnowledgeAdapter, apply_knowledge_proposal, apply_observation_interpretation,
)
from category_priors.category_knowledge.types import KnowledgeGraph, RegionGraph, TargetState
from experiments.category_knowledge.run import evaluate, extract, _pixel_view_reports


def inputs():
    target = TargetState("object", "scene", "shade", np.array([0]), scope_kind="part",
                         category_hypotheses=["shade"], excluded_camera_ids=["H"])
    graph = RegionGraph("object", np.array([0, 4]), np.array([[0, 0, 0], [1, 0, 0]]),
        np.ones((2, 448)), np.array([0, 1]), np.ones((2, 448)), np.zeros((2, 12)),
        np.array([[.9, 0, 1, 1, 0, .7, 1, 0], [.1, 0, 1, 0, 0, .7, 1, 0]], np.float32),
        text_features=np.ones((2, 3)), evidence_refs=[{"camera_uid": "C", "source_kind": "SAM"}])
    interpretation = {"camera_uids": ["C"], "marked_regions_by_camera": {"C": [0, 1]},
        "region_names": [{"region_id": 0, "name": "shade"}, {"region_id": 1, "name": "stem"}],
        "relations": [{"source_region": 0, "target_region": 1, "kind": "above", "camera_uid": "C"}],
        "category_hypotheses": ["lamp"], "reobserve": [{"region_ids": [1], "reason": "uncertain"}]}
    return target, graph, interpretation


def test_interpretation_changes_semantics_but_never_scope_mass_or_camera_vote():
    target, graph, interpretation = inputs()
    new_target, new_graph = apply_observation_interpretation(target, graph, interpretation)
    assert new_target.scope_node == "shade" and new_target.scope_kind == "part"
    assert new_target.category_hypotheses == ["shade", "lamp"]
    assert new_graph.region_names == ["shade", "stem"]
    assert graph.region_names == ["unknown", "unknown"]
    np.testing.assert_array_equal(new_graph.observations, graph.observations)
    assert new_graph.evidence_refs == graph.evidence_refs
    assert new_graph.edges[0].provenance == "qwen_visible_hypothesis"
    assert new_graph.edges[0].attributes["independent_observation"] is False
    assert not new_graph.text_features.any()  # Stale unknown-name text is invalidated.
    assert new_graph.metadata["text_reencoding_required_region_ids"] == [0, 1]
    repeated = apply_observation_interpretation(new_target, new_graph, interpretation)[1]
    assert len(repeated.edges) == 1


def test_unmarked_names_relations_and_heldout_or_unmeasured_cameras_are_rejected():
    target, graph, interpretation = inputs()
    interpretation["marked_regions_by_camera"] = {"C": [0]}
    _, result = apply_observation_interpretation(target, graph, interpretation)
    assert result.region_names == ["shade", "unknown"] and result.edges == []
    for camera in ("H", "new_camera"):
        interpretation["camera_uids"] = [camera]
        interpretation["marked_regions_by_camera"] = {camera: [0]}
        with pytest.raises(ValueError, match="camera"):
            apply_observation_interpretation(target, graph, interpretation)
    class Runtime:
        def infer_json(self, *args):
            raise AssertionError("unmarked images must not invoke the model")
    with pytest.raises(ValueError, match="marked_region_ids"):
        QwenKnowledgeAdapter(Runtime()).interpret_observation([{"camera_uid": "C", "image": "x.png"}], target, graph)


def proposal():
    return {"knowledge": {"concept": "lamp", "parts": [
        {"name": "shade", "source_ids": ["manual"], "size": 20, "confidence": .99},
        {"name": "stem", "source_ids": []}], "relations": [
        {"source_part": "shade", "target_part": "stem", "kind": "above", "source_ids": []}], "unknowns": []}}


def test_knowledge_proposal_is_retrievable_text_not_a_fabricated_annotated_object():
    graph = apply_knowledge_proposal(proposal())
    assert graph.part_names == ["shade", "stem"] and graph.concept == "lamp"
    assert not graph.feature_valid.any() and not graph.geometry_valid.any()
    assert len(graph.points) == len(graph.point_parts) == 0
    assert not graph.part_features.any() and not graph.part_geometry.any()
    assert graph.metadata["training_allowed"] is False and graph.metadata["split"] == "hypothesis"
    assert graph.provenance["numeric_statistics"] is None
    assert "size" not in graph.provenance["part_sources"][0]
    assert graph.edges[0].provenance == "llm_hypothesis"
    assert apply_knowledge_proposal({"concept": "unknown", "parts": []}) is None


def test_qwen_cli_consumes_outputs_into_inference_bundles_without_gpu(tmp_path, monkeypatch):
    target, graph, interpretation = inputs()
    save_bundle(target, tmp_path / "target")
    save_bundle(graph, tmp_path / "regions")
    write_json(tmp_path / "sources.json", {"sources": []})
    class Adapter:
        def interpret_observation(self, *args):
            return dict(interpretation)
        def propose_knowledge(self, *args):
            return proposal()
        def close(self):
            pass
    monkeypatch.setattr(QwenKnowledgeAdapter, "from_local", lambda **kwargs: Adapter())
    extract({"kind": "qwen_observation", "target": str(tmp_path / "target"),
             "regions": str(tmp_path / "regions"), "images": [], "output": str(tmp_path / "visual.json")})
    changed = load_bundle(tmp_path / "visual-interpreted" / "regions", RegionGraph)
    assert changed.region_names == ["shade", "stem"] and len(changed.edges) == 1
    extract({"kind": "qwen_knowledge", "concept": "lamp", "sources": str(tmp_path / "sources.json"),
             "output": str(tmp_path / "knowledge.json")})
    reference = load_bundle(tmp_path / "knowledge-knowledge" / "hypothesis", KnowledgeGraph)
    assert reference.part_names == ["shade", "stem"] and not reference.feature_valid.any()
    assert json.loads((tmp_path / "knowledge.json").read_text())["training_allowed"] is False


def test_pixel_cli_requires_same_physical_camera_and_compares_against_g2(tmp_path):
    target, _, _ = inputs()
    paths = {name: tmp_path / (name + ".npz") for name in ("truth", "g2", "structure")}
    np.savez(paths["truth"], camera_uid=np.array("H"), mask=[[1, 0], [1, 0]], known=[[1, 1], [0, 1]])
    np.savez(paths["g2"], camera_uid=np.array("H"), mask=[[1, 1], [1, 0]])
    np.savez(paths["structure"], camera_uid=np.array("H"), mask=[[1, 0], [0, 0]])
    config = {"pixel_views": [{"camera_uid": "H", "truth": str(paths["truth"]),
                               "predictions": {name: str(paths[name]) for name in ("g2", "structure")}}]}
    row = _pixel_view_reports(config, target, "structure")[0]
    assert row["before"]["iou"] == .5 and row["after"]["iou"] == 1
    assert row["role"] == "heldout"
    np.savez(paths["structure"], camera_uid=np.array("wrong"), mask=[[1, 0], [0, 0]])
    with pytest.raises(ValueError, match="same camera_uid"):
        _pixel_view_reports(config, target, "structure")


def test_scene_cli_unwraps_actual_scene_exports_and_reuses_one_to_one_protocol(tmp_path):
    before = {"point_labels": [0, 0, 0, 0], "instances": {"0": {"class": "unknown", "score": .5}}}
    after = {"point_labels": [0, 0, 1, 1], "instances": {str(i): {"class": "unknown", "score": .5} for i in range(2)}}
    write_json(tmp_path / "g2-scene.json", {"payload": before, "summary": {}})
    write_json(tmp_path / "structure-scene.json", {"payload": after, "summary": {}})
    np.savez(tmp_path / "truth.npz", instance_ids=[1, 1, 2, 2])
    result = evaluate({"kind": "scene", "comparison": str(tmp_path), "truth": str(tmp_path / "truth.npz"), "scene_id": "scene"})
    assert result["structure"]["updated"]["mean_matched_iou"] == 1
    assert result["structure"]["baseline"]["mean_matched_iou"] == .25
    assert result["structure"]["updated"]["evaluation_scope"] == "full_scene_instances"
    assert (tmp_path / "scene-evaluation.json").is_file()
