from copy import deepcopy

import numpy as np
import pytest
import torch

from category_priors.category_knowledge.geometry import geometry_descriptors
from category_priors.category_knowledge.io import load_bundle, save_bundle, write_json
from category_priors.category_knowledge.model import CategoryKnowledgeModel
from category_priors.category_knowledge.samples import AugmentationConfig, make_training_samples
from category_priors.category_knowledge.streaming import IndexedKnowledgeStore, ObjectSampleSource
from category_priors.category_knowledge.training import TrainingConfig, fit_model, fit_model_streaming
from category_priors.category_knowledge.types import KnowledgeGraph, RelationEdge
from category_priors.category_knowledge.retrieval import retrieve_references
from category_priors.category_knowledge.streaming_retrieval import StreamingReferenceIndex
from category_priors.category_knowledge.streaming_validation import aggregate_rows, evaluate_sample, sample_target


def _bank(tmp_path, sparse=True):
    bank, features = tmp_path / "bank", tmp_path / "features"
    features.mkdir(parents=True)
    rows, lookup = [], {}
    for number in range(4):
        uid = f"shape{number}"
        rng = np.random.default_rng(number)
        labels = np.r_[np.ones(30, np.int64), np.full(10, 2, np.int64)]
        xyz = rng.normal(size=(40, 3))
        values = np.zeros((40, 448), np.float32)
        values[labels == 1, 0], values[labels == 2, 1] = 1, 1
        graph = KnowledgeGraph(uid, "chair", "whole", ["chair", "leg", "seat"], np.zeros((3, 448)),
                               np.arange(36).reshape(3, 12).astype(np.float32),
                               part_ids=["root", "leg", "seat"], parent_ids=[None, "root", "root"],
                               edges=[RelationEdge(0, 1, "parent"), RelationEdge(0, 2, "parent")],
                               points=xyz, point_parts=labels,
                               provenance={"physical_object_uid": f"cad:{uid}", "annotation_source": "manual fixture annotation"},
                               metadata={"split": "train" if number < 2 else "val",
                                         "part_semantic_paths": ["chair", "chair/leg", "chair/seat"]})
        save_bundle(graph, bank / uid)
        indices = np.array([2, 31]) if sparse else np.arange(40)
        np.save(features / f"{uid}.npy", values[indices].astype(np.float16))
        if sparse:
            np.save(features / f"{uid}.rows.npy", indices)
            lookup[uid] = {"path": f"{uid}.npy", "point_indices": f"{uid}.rows.npy", "dtype": "float16"}
        else:
            lookup[uid] = f"{uid}.npy"
        rows.append({"uid": uid, "path": uid})
    write_json(bank / "index.json", {"graphs": rows})
    write_json(features / "index.json", {"features": lookup})
    return bank, features / "index.json"


def test_sparse_join_keeps_original_indices_geometry_and_unbiased_parent_pooling(tmp_path):
    bank, index = _bank(tmp_path)
    store = IndexedKnowledgeStore(bank, index, max_cached_objects=1, expected_objects=4)
    graph, features = store.get("shape0")
    assert graph.metadata["source_point_indices"] == [2, 31]
    assert graph.metadata["point_sample_weights"] == [30, 10]
    np.testing.assert_array_equal(graph.part_geometry, np.arange(36).reshape(3, 12))
    np.testing.assert_allclose(graph.part_features[0, :2], np.array([3, 1]) / np.sqrt(10), rtol=1e-6)
    assert features.shape == (2, 448)
    store.get("shape1")
    assert list(store.cache) == ["shape1"] and store.peak_cached_objects == 1
    assert store.cache_bytes <= store.max_cache_bytes
    config = AugmentationConfig(visible_fraction=(1, 1), dropout=0, max_fragments=1,
                                merge_probability=0, distractor_probability=0)
    source = ObjectSampleSource(store, "train", augmentations=1, config=config)
    sample = next(source.iter_object_samples("cad:shape0", 1))
    assert sample.regions.metadata["source_point_indices"] == [2, 31]
    assert sample.regions.metadata["point_sample_weights"] == [30, 10]
    np.testing.assert_allclose(sample.regions.region_geometry[:, 9], [.75, .25])
    assert sample.metadata["reference_mode"] == "same_object_exact"


def test_validation_is_fixed_full_split_and_uses_only_training_references(tmp_path):
    bank, index = _bank(tmp_path, sparse=False)
    store = IndexedKnowledgeStore(bank, index, max_cached_objects=2)
    source = ObjectSampleSource(store, "validation", augmentations=2, seed=13)
    assert source.object_uids == ["cad:shape2", "cad:shape3"]
    for uid in source.object_uids:
        first, later = list(source.iter_object_samples(uid, 1)), list(source.iter_object_samples(uid, 9))
        for left, right in zip(first, later):
            np.testing.assert_array_equal(left.regions.xyz, right.regions.xyz)
            np.testing.assert_array_equal(left.regions.region_features, right.regions.region_features)
            assert left.reference.metadata["split"] == "train"
            assert left.metadata["reference_mode"] == "cross_object_semantic"
            assert left.metadata["distractor_uid"] in {"cad:shape2", "cad:shape3"} - {uid}
    assert store.peak_cached_objects <= 2


def test_sparse_missing_annotation_part_and_split_leakage_rejected(tmp_path):
    bank, index = _bank(tmp_path)
    np.save(index.parent / "shape0.rows.npy", np.array([0, 1]))
    with pytest.raises(ValueError, match="omitted an annotated"):
        IndexedKnowledgeStore(bank, index).get("shape0")
    import json
    path = bank / "shape2" / "object.json"
    value = json.loads(path.read_text())
    value["fields"]["provenance"]["physical_object_uid"] = "cad:shape0"
    write_json(path, value)
    with pytest.raises(ValueError, match="leakage"):
        IndexedKnowledgeStore(bank, index)


class _FixedSource:
    def __init__(self, samples):
        self.rows = {}
        for sample in samples:
            self.rows.setdefault(sample.physical_object_uid, []).append(sample)
        self.object_uids = sorted(self.rows)

    def sample_count(self, uid):
        return len(self.rows[uid])

    def iter_object_samples(self, uid, epoch):
        yield from self.rows[uid]


def test_streaming_matches_materialized_training_and_epoch_resume(tmp_path):
    torch.set_num_threads(1)
    bank, index = _bank(tmp_path, sparse=False)
    store = IndexedKnowledgeStore(bank, index)
    train_source = ObjectSampleSource(store, "train", augmentations=2, seed=0)
    val_source = ObjectSampleSource(store, "validation", augmentations=1, seed=0)
    train = [sample for uid in train_source.object_uids for sample in train_source.iter_object_samples(uid, 0)]
    validation = [sample for uid in val_source.object_uids for sample in val_source.iter_object_samples(uid, 0)]
    fixed_train, fixed_val = _FixedSource(train), _FixedSource(validation)
    torch.manual_seed(17)
    initial = CategoryKnowledgeModel(text_dim=8)
    dense, streaming, resumed = deepcopy(initial), deepcopy(initial), deepcopy(initial)
    config = TrainingConfig(max_epochs=2, patience=5)
    dense_result = fit_model(dense, train, validation, config)
    states = []
    streamed = fit_model_streaming(streaming, fixed_train, fixed_val, config,
                                   checkpoint_callback=lambda value: states.append(deepcopy(value)))
    assert streamed.history == dense_result.history
    for key, value in dense.state_dict().items():
        torch.testing.assert_close(value, streaming.state_dict()[key], rtol=0, atol=0)
    resumed_result = fit_model_streaming(resumed, fixed_train, fixed_val, config, resume_state=states[0])
    assert resumed_result.history == streamed.history
    for key, value in streaming.state_dict().items():
        torch.testing.assert_close(value, resumed.state_dict()[key], rtol=0, atol=0)
    assert streamed.input_summary == dense_result.input_summary


def test_streamed_retrieval_matches_dense_whole_and_scoped_ranking_and_reuses_index(tmp_path):
    bank, index = _bank(tmp_path, sparse=False)
    store = IndexedKnowledgeStore(bank, index, max_cached_objects=1)
    source = ObjectSampleSource(store, "validation", augmentations=1)
    sample = next(source.iter_object_samples("cad:shape2", 0))
    target = sample_target(sample, "chair")
    cached = tmp_path / "retrieval.npz"
    retrieval = StreamingReferenceIndex(store, cached)
    graphs = [store.get(uid)[0] for uid in store.records]
    for scope in ("whole", "part"):
        target.scope_kind = scope
        target.scope_node = "whole" if scope == "whole" else "leg"
        dense = retrieve_references(target, sample.regions, graphs, top_k=2)
        streamed = retrieval.retrieve(target, sample.regions, top_k=2)
        assert [value.uid for value in streamed] == [value.uid for value in dense]
        assert all("shape2" not in value.uid and "shape3" not in value.uid for value in streamed)
    before = store.loads
    restored = StreamingReferenceIndex(store, cached)
    assert store.loads == before
    np.testing.assert_array_equal(restored.means, retrieval.means)


def test_batch_pooled_retrieval_index_does_not_load_point_feature_files(tmp_path, monkeypatch):
    bank, index = _bank(tmp_path, sparse=True)
    original = IndexedKnowledgeStore(bank, index)
    expected = []
    for uid in ("shape0", "shape1"):
        view, _ = original.get(uid)
        graph = load_bundle(bank / uid, KnowledgeGraph)
        graph.part_features, graph.feature_valid = view.part_features.copy(), view.feature_valid.copy()
        graph.metadata["partfield_query_sampling"] = {"original_points_and_geometry_preserved": True}
        save_bundle(graph, bank / uid)
        expected.append(graph.part_features[graph.feature_valid].mean(0))
    store = IndexedKnowledgeStore(bank, index)
    def forbidden(_):
        raise AssertionError("batch-pooled index should not reload per-point features")
    monkeypatch.setattr(store, "get", forbidden)
    retrieval = StreamingReferenceIndex(store)
    np.testing.assert_array_equal(retrieval.means, expected)


def test_paired_validation_uses_saved_initial_and_reports_complete_coverage(tmp_path):
    torch.set_num_threads(1)
    bank, index = _bank(tmp_path, sparse=False)
    store = IndexedKnowledgeStore(bank, index)
    source = ObjectSampleSource(store, "validation", augmentations=1)
    retrieval = StreamingReferenceIndex(store)
    model = CategoryKnowledgeModel(text_dim=8)
    rows = []
    for uid in source.object_uids:
        sample = next(source.iter_object_samples(uid, 0))
        query, _ = store.get(sample.metadata["query_graph_uid"])
        target = sample_target(sample, query.concept)
        initial = np.isin(sample.regions.original_ids, target.initial_g2_ids)
        for region in range(sample.regions.region_count):
            take = sample.regions.point_regions == region
            assert initial[take].mean() == pytest.approx(sample.regions.observations[region, 3])
        references = retrieval.retrieve(target, sample.regions, top_k=2)
        result = evaluate_sample(model, sample, query, references, top_k=2, time_limit=1)
        assert result["initial_member_count"] == len(target.initial_g2_ids)
        assert result["modes"]["generic"]["correspondence_total"] == 0
        assert result["modes"]["node"]["solver_calls"] == result["modes"]["structure"]["solver_calls"] == 2
        rows.append({"physical_object_uid": uid, "samples": [result]})
    report = aggregate_rows(rows, expected_object_uids=source.object_uids, expected_graph_uids=source.graph_uids, augmentations=1)
    assert report["coverage"]["complete"] and not report["independent_test"] and not report["real_scene_generalization"]
    partial = aggregate_rows(rows[:1], expected_object_uids=source.object_uids, expected_graph_uids=source.graph_uids, augmentations=1)
    assert not partial["coverage"]["complete"]
    duplicate = aggregate_rows([rows[0], rows[0]], expected_object_uids=source.object_uids,
                               expected_graph_uids=source.graph_uids, augmentations=1)
    assert not duplicate["coverage"]["complete"]


def test_validation_jsonl_recovers_only_unfinished_tail(tmp_path):
    from experiments.category_knowledge.validate_streaming import _read_rows
    path = tmp_path / "objects.jsonl"
    path.write_bytes(b'{"physical_object_uid":"a","samples":[]}\n{"physical_')
    assert [row["physical_object_uid"] for row in _read_rows(path)] == ["a"]
    assert path.read_bytes().endswith(b"\n")
    path.write_bytes(b'bad completed row\n')
    with pytest.raises(ValueError, match="corrupt completed"):
        _read_rows(path)
