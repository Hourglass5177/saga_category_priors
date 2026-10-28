from dataclasses import replace
import importlib
import sys
from types import SimpleNamespace

import numpy as np

from category_priors.category_knowledge.geometry import geometry_descriptors
from category_priors.category_knowledge.observations import apply_knowledge_proposal
from category_priors.category_knowledge.retrieval import retrieve_references, scoped_reference
from category_priors.category_knowledge.types import KnowledgeGraph, RegionGraph, TargetState


def target(**metadata):
    return TargetState("query", "scene", "lamp", np.array([0]), category_hypotheses=["lamp"], metadata=metadata)


def regions():
    return RegionGraph("query", np.array([0]), np.zeros((1, 3)), np.ones((1, 448)), np.zeros(1, np.int64),
                       np.ones((1, 448)), np.zeros((1, 12)), np.zeros((1, 8)))


def reference(uid, split="train", physical=None):
    return KnowledgeGraph(uid, "lamp", "lamp", ["shade"], np.ones((1, 448)), np.zeros((1, 12)),
                          points=np.array([[0, 0, 0]]), point_parts=np.array([0]),
                          metadata={"split": split, "physical_object_uid": physical or uid})


def test_retrieval_excludes_same_uid_and_physical_object_without_opt_in():
    bank = [reference("query"), reference("query-other-scan", physical="same-object"), reference("independent")]
    result = retrieve_references(target(physical_object_uid="same-object"), regions(), bank, top_k=10)
    assert [graph.uid for graph in result] == ["independent"]


def test_validation_uses_train_references_but_allows_explicit_unobserved_text_hypotheses():
    text = apply_knowledge_proposal({"concept": "lamp", "parts": [{"name": "shade", "source_ids": []}]})
    bank = [reference("train"), reference("validation", "val"), reference("test", "test"),
            reference("unknown", ""), text]
    result = retrieve_references(target(split="val"), regions(), bank, top_k=10)
    assert {graph.uid for graph in result} == {"train", text.uid}
    # An annotation cannot bypass the split by merely calling itself a text hypothesis.
    forged = reference("still-annotated", "hypothesis")
    forged.metadata.update(knowledge_kind="text_hypothesis", training_allowed=False)
    assert retrieve_references(target(split="test"), regions(), [forged]) == []


def test_unmarked_diagnostic_target_does_not_retrieve_early_stop_or_test_objects():
    bank = [reference("train"), reference("validation", "val"), reference("test", "test")]
    assert [graph.uid for graph in retrieve_references(target(), regions(), bank)] == ["train"]


def hierarchy():
    # Full lamp root has shade and stem; shade has two annotated leaf surfaces.
    return KnowledgeGraph("lamp-reference", "lamp", "lamp",
        ["lamp", "shade", "fabric", "rim", "stem", "missing trim"],
        np.ones((6, 448)), np.ones((6, 12)) * 99,
        part_ids=["root", "shade", "fabric", "rim", "stem", "missing"],
        parent_ids=[None, "root", "shade", "shade", "root", "shade"],
        points=np.array([[0, 0, 0], [2, 0, 0], [0, 1, 0], [20, 0, 0]], np.float32),
        point_parts=np.array([2, 2, 3, 4]))


def test_part_scope_recomputes_geometry_including_parent_descendants_and_missingness():
    original = hierarchy()
    scoped_target = replace(target(), scope_kind="part", scope_node="shade")
    scoped = scoped_reference(original, scoped_target)
    assert scoped.part_names == ["shade", "fabric", "rim", "missing trim"]
    assert scoped.point_parts.tolist() == [1, 1, 2]
    assert scoped.metadata["normalization"]["scale"] == 2
    expected = geometry_descriptors(original.points[:3], np.zeros(3, np.int64))[0]
    np.testing.assert_allclose(scoped.part_geometry[0], expected)
    assert scoped.part_geometry[1, 9] == np.float32(2 / 3)
    assert scoped.geometry_valid[0].all() and not scoped.geometry_valid[3].any()
    assert not scoped.feature_valid[0] and not scoped.part_features[0].any()
    assert scoped.feature_valid[1] and scoped.part_features[1].any()
    assert scoped.metadata["suppressed_parent_feature_ids"] == ["shade"]
    assert original.part_geometry[0, 0] == 99 and original.feature_valid[0]


def test_whole_scope_exclusion_rebuilds_retained_root_without_excluded_surface_features():
    original = hierarchy()
    scoped = scoped_reference(original, target(excluded_part_ids=["stem"]))
    assert "stem" not in scoped.part_names
    assert len(scoped.points) == 3
    assert scoped.part_geometry[0, 9] == 1
    assert not scoped.feature_valid[0] and not scoped.feature_valid[1]
    assert scoped.metadata["normalization"]["scale"] == 2


def test_sparse_part_scope_filters_original_rows_and_keeps_surface_mass():
    original = hierarchy()
    original.metadata.update(point_sample_weights=[9, 1, 1, 10], source_point_indices=[0, 5, 9, 13],
                             feature_sampling="stratified_annotation_rows")
    scoped = scoped_reference(original, replace(target(), scope_kind="part", scope_node="shade"))
    assert scoped.metadata["point_sample_weights"] == [9, 1, 1]
    assert scoped.metadata["source_point_indices"] == [0, 5, 9]
    assert scoped.metadata["scope_geometry_uses_sampled_points"]
    expected = geometry_descriptors(original.points[:3], np.zeros(3, np.int64), point_weights=[9, 1, 1])[0]
    np.testing.assert_allclose(scoped.part_geometry[0], expected)
    np.testing.assert_allclose(scoped.part_geometry[1, 9], 10 / 11)
    assert original.metadata["source_point_indices"] == [0, 5, 9, 13]


def test_overlay_marks_only_ids_actually_drawn_and_keeps_zero(tmp_path):
    from category_priors.category_knowledge.scene import make_region_overlay
    graph = RegionGraph("query", np.array([0, 7]), np.zeros((2, 3)), np.ones((2, 448)), np.array([0, 1]),
                       np.ones((2, 448)), np.zeros((2, 12)), np.zeros((2, 8)))
    rgb = np.zeros((6, 6, 3), np.uint8)
    contributors = np.full((6, 6), -1, np.int64)
    contributors[:2] = 0
    contributors[5, 5] = 7  # Colored, but below the four-pixel ID label threshold.
    result = make_region_overlay(rgb, contributors, graph, tmp_path / "overlay.png")
    assert result["region_ids"] == [0, 1] and result["marked_region_ids"] == [0]


def test_renderer_compat_is_lazy_and_installed_before_renderer_construction(monkeypatch):
    import category_priors.category_knowledge.scene as scene
    events = []
    assets = SimpleNamespace(cameras=[SimpleNamespace(uid="camera")])
    fake_native = SimpleNamespace(
        FrozenSceneAssets=SimpleNamespace(load=lambda *args: events.append("assets") or assets),
        NativeMeasurementRenderer=lambda value: events.append("renderer") or SimpleNamespace(assets=value))
    fake_compat = SimpleNamespace(install=lambda: events.append("compat") or {"installed": True})
    monkeypatch.setitem(sys.modules, "category_priors.object_verification.frozen_scene", fake_native)
    monkeypatch.setitem(sys.modules, "experiments.observation_correction.renderer_compat", fake_compat)
    importlib.reload(scene)
    assert events == []
    observer = scene.FrozenSceneObserver("spec", "assets")
    assert events == ["assets", "compat", "renderer"]
    assert observer.renderer_compat == {"installed": True}
