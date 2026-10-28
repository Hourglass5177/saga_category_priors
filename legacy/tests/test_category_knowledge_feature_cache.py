import numpy as np
import pytest

from category_priors.category_knowledge.geometry import geometry_descriptors
from category_priors.category_knowledge.partfield_batch import part_stratified_indices


def test_storage_sampling_keeps_rare_parts_and_true_source_rows():
    labels = np.r_[np.zeros(900, np.int64), np.ones(99, np.int64), [2]]
    rows = part_stratified_indices(labels, 64, seed=17)
    assert len(rows) == 64
    assert np.all(np.diff(rows) > 0)
    assert 999 in rows
    assert set(labels[rows]) == {0, 1, 2}
    assert np.count_nonzero(labels[rows] == 1) >= 8
    np.testing.assert_array_equal(rows, part_stratified_indices(labels, 64, seed=17))
    np.testing.assert_array_equal(part_stratified_indices(labels, 1001), np.arange(1000))
    with pytest.raises(ValueError, match="number of annotated parts"):
        part_stratified_indices(labels, 2)


def test_weighted_geometry_recovers_original_surface_mass():
    xyz = np.array([[0., 0., 0.], [2., 1., 1.], [4., 2., 0.]])
    labels, counts = np.array([0, 0, 1]), np.array([3, 2, 1])
    weighted = geometry_descriptors(xyz, labels, point_weights=counts)
    repeated = geometry_descriptors(np.repeat(xyz, counts, axis=0), np.repeat(labels, counts))
    np.testing.assert_allclose(weighted, repeated, atol=1e-6)
    np.testing.assert_allclose(weighted[:, 9], [5/6, 1/6])
    with pytest.raises(ValueError, match="positive sampling weights"):
        geometry_descriptors(xyz, labels, point_weights=[3, 0, 1])


def test_bank_cache_preserves_full_context_and_rejects_changed_source(tmp_path, monkeypatch):
    import hashlib
    from category_priors.category_knowledge import partfield_batch as batch
    from category_priors.category_knowledge.data import _graph
    from category_priors.category_knowledge.io import save_bundle, load_bundle, write_json, read_json
    from category_priors.category_knowledge.types import KnowledgeGraph

    points = np.arange(60, dtype=np.float32).reshape(20, 3)
    graph = _graph(dataset="PartNet", uid="PartNet:example", concept="Chair",
                   nodes=[{"id": "root"}, {"id": "large"}, {"id": "rare"}],
                   parents=[None, 0, 0], paths=["chair", "chair/seat", "chair/leg"], edges=[],
                   xyz=points, labels=np.r_[np.ones(19, np.int64), 2], split="train",
                   physical_uid="ShapeNet:example", source="annotated_fixture")
    geometry = graph.part_geometry.copy()
    bank = tmp_path / "bank"
    save_bundle(graph, bank / "object")
    write_json(bank / "index.json", {"graphs": [{"uid": graph.uid, "path": "object"}]})
    source = tmp_path / "source"
    (source / "partfield").mkdir(parents=True)
    (source / "configs/final").mkdir(parents=True)
    (source / "partfield/model_trainer_pvcnn_only_demo.py").write_text("test source")
    (source / "configs/final/demo.yaml").write_text("test config")
    checkpoint = tmp_path / "checkpoint"
    checkpoint.write_bytes(b"fixture")
    calls = []

    class Encoder:
        def __init__(self, config):
            pass

        def encode(self, xyz, query_indices):
            np.testing.assert_array_equal(xyz, points)
            calls.append(query_indices.copy())
            features = np.zeros((len(query_indices), 448), np.float32)
            features[:, 0] = 1
            features[:, 1] = xyz[query_indices, 0]
            return features, {"point_count": len(xyz)}

    monkeypatch.setattr(batch, "FrozenPartFieldEncoder", Encoder)
    config = {"bank": str(bank), "output": str(tmp_path / "features"),
              "source_root": str(source), "checkpoint": str(checkpoint),
              "checkpoint_sha256": hashlib.sha256(b"fixture").hexdigest(),
              "max_points": 8, "minimum_per_part": 1, "wait_for_idle_gpu": False}
    assert batch.extract_bank(config)["completed"] == 1
    updated = load_bundle(bank / "object", KnowledgeGraph)
    np.testing.assert_array_equal(updated.points, points)
    np.testing.assert_array_equal(updated.part_geometry, geometry)
    assert updated.feature_valid.all() and len(calls) == 1
    record = read_json(tmp_path / "features/feature_index.json")["features"][graph.uid]
    np.testing.assert_array_equal(np.load(tmp_path / "features" / record["point_indices"]), calls[0])
    assert batch.extract_bank(config)["reused"] == 1 and len(calls) == 1
    updated.points[0, 0] += 1
    save_bundle(updated, bank / "object")
    with pytest.raises(ValueError, match="no longer match source"):
        batch.extract_bank(config)
