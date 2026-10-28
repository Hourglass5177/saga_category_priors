import json

import numpy as np
import pytest

from category_priors.category_knowledge.data import prepare_dataset, load_partnet_raw, load_structurenet, load_tiny
from category_priors.category_knowledge.io import load_knowledge_bank, read_json


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def raw_object(root, anno="42", count=3):
    directory = root / "data" / anno
    children = [{"id": 100 + i * 7, "name": f"semantic_part_{i}", "objs": []} for i in range(count)]
    write_json(directory / "result.json", [{"id": 0, "name": "chair", "children": children}])
    point_path = directory / "point_sample"
    point_path.mkdir()
    points = np.arange(count * 6, dtype=np.float32).reshape(-1, 3)
    labels = np.repeat([node["id"] for node in children], 2)
    np.savetxt(point_path / "sample-points-all-pts-nor-rgba-10000.txt", points)
    np.savetxt(point_path / "sample-points-all-label-10000.txt", labels, fmt="%d")
    return directory, points


def test_official_partnet_tree_gt_dynamic_names_and_missing_features(tmp_path):
    directory, points = raw_object(tmp_path, count=35)
    graph = load_partnet_raw(directory, {"anno_id": "42", "model_id": "physical-a"}, "Chair", "train")
    assert len(graph.part_names) == 36
    assert graph.parent_ids[1:] == ["0"] * 35
    np.testing.assert_array_equal(graph.points, points)
    np.testing.assert_array_equal(graph.point_parts, np.repeat(np.arange(1, 36), 2))
    assert graph.metadata["physical_object_uid"] == "ShapeNet:physical-a"
    assert graph.provenance["dataset"] == "PartNet"
    assert not graph.feature_valid.any()
    assert "partfield_features" in graph.metadata["missing_fields"]
    assert graph.geometry_valid.all()
    assert graph.part_geometry[0, 9] == 1
    assert all(edge.provenance == "annotation" for edge in graph.edges)


def test_prepare_bank_feature_index_and_physical_split_safety(tmp_path):
    _, points = raw_object(tmp_path, "1")
    raw_object(tmp_path, "2")
    write_json(tmp_path / "splits/Chair.train.json", [{"anno_id": "1", "model_id": "a"}])
    write_json(tmp_path / "splits/Chair.val.json", [{"anno_id": "2", "model_id": "b"}])
    features = np.ones((len(points), 448), np.float32)
    np.save(tmp_path / "features.npy", features)
    config = {"kind": "partnet", "root": str(tmp_path), "output": str(tmp_path / "bank"),
              "split_root": str(tmp_path / "splits"), "categories": ["Chair"],
              "point_features": {"PartNet:1": str(tmp_path / "features.npy")}}
    result = prepare_dataset(config)
    assert result["graphs"] == 2 and result["feature_ready"] == 1
    bank = load_knowledge_bank(tmp_path / "bank")
    assert bank[0].feature_valid.all()
    np.testing.assert_allclose(bank[0].part_features[0], features.mean(0) / np.linalg.norm(features.mean(0)))
    assert not bank[1].feature_valid.any()
    index = read_json(tmp_path / "bank/feature_index.json")
    np.testing.assert_array_equal(np.load(tmp_path / "bank" / index["features"]["PartNet:1"]), features)
    write_json(tmp_path / "splits/Chair.val.json", [{"anno_id": "2", "model_id": "a"}])
    with pytest.raises(ValueError, match="leaks across splits"):
        prepare_dataset(config)


def test_missing_identity_is_explicit_and_unknown_gt_is_rejected(tmp_path):
    directory, _ = raw_object(tmp_path)
    graph = load_partnet_raw(directory, {"anno_id": "42"}, "Chair", "train")
    assert not graph.metadata["physical_object_uid"]
    assert "physical_object_uid" in graph.metadata["missing_fields"]
    np.savetxt(directory / "point_sample/sample-points-all-label-10000.txt", [999] * 6, fmt="%d")
    with pytest.raises(ValueError, match="absent annotation IDs"):
        load_partnet_raw(directory, {"anno_id": "42"}, "Chair", "train")


def test_structurenet_local_child_relations_and_leaf_geometry(tmp_path):
    annotation = {"id": 10, "label": "chair", "children": [
        {"id": 2, "label": "leg", "geo": [0, 0, 0, 0, 1, 0]},
        {"id": 7, "label": "leg", "geo": [1, 0, 0, 1, 1, 0]}],
        "edges": [{"part_a": 0, "part_b": 1, "type": "REF_SYM", "params": [1, 0, 0, 1, 0, 0], "dist": .001}]}
    write_json(tmp_path / "s.json", annotation)
    graph = load_structurenet(tmp_path / "s.json", {"anno_id": "s", "model_id": "a"}, "Chair", "val")
    np.testing.assert_array_equal(graph.point_parts, [1, 1, 2, 2])
    relation = [edge for edge in graph.edges if edge.kind == "reflection_symmetry"][0]
    assert (relation.source, relation.target) == (1, 2)
    assert relation.attributes["dist"] == .001
    assert graph.metadata["physical_object_uid"] == "ShapeNet:a"


def test_tiny_uses_face_semantic_and_instance_gt(tmp_path):
    trimesh = pytest.importorskip("trimesh")
    mesh = trimesh.Trimesh(vertices=[[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
                           faces=[[0, 1, 2], [0, 2, 3], [0, 3, 1]], process=False)
    for folder in ("PartObjaverse-Tiny_mesh", "PartObjaverse-Tiny_semantic_gt", "PartObjaverse-Tiny_instance_gt"):
        (tmp_path / folder).mkdir()
    mesh.export(tmp_path / "PartObjaverse-Tiny_mesh/x.glb")
    np.save(tmp_path / "PartObjaverse-Tiny_semantic_gt/x.npy", [0, 1, -1])
    np.save(tmp_path / "PartObjaverse-Tiny_instance_gt/x.npy", [5, 22, -1])
    graph = load_tiny(tmp_path, "x", "Daily-Used", ["Body", "Handle"], "val")
    assert graph.part_names == ["Daily-Used", "Body", "Handle"]
    np.testing.assert_array_equal(graph.point_parts, [1, 2])
    np.testing.assert_allclose(graph.points, mesh.triangles_center[:2])
    assert graph.metadata["source_face_ids"] == [0, 1]
    assert graph.metadata["ignored_unannotated_faces"] == 1
    assert graph.metadata["training_role"] == "adaptation_stress_only"
    assert graph.metadata["physical_object_uid"] == "Objaverse:x"


def test_tiny_does_not_invent_official_split(tmp_path):
    with pytest.raises(ValueError, match="no official train/val"):
        prepare_dataset({"kind": "tiny", "root": str(tmp_path), "output": str(tmp_path / "out")})


def test_official_h5_labels_are_semantic_adapter_only(tmp_path):
    h5py = pytest.importorskip("h5py")
    folder = tmp_path / "sem_seg_h5/Chair-3"
    folder.mkdir(parents=True)
    with h5py.File(folder / "train-00.h5", "w") as data:
        data["data"] = np.arange(12, dtype=np.float32).reshape(1, 4, 3)
        data["label_seg"] = np.array([[0, 2, 7, 7]])
    write_json(folder / "train-00.json", [{"anno_id": "42", "model_id": "a"}])
    write_json(tmp_path / "stats/train_val_test_split/Chair.train.json", [{"anno_id": "42", "model_id": "a"}])
    semantics = tmp_path / "stats/after_merging_label_ids/Chair-level-3.txt"
    semantics.parent.mkdir()
    semantics.write_text("2 chair/seat leaf\n7 chair/leg leaf\n", encoding="utf-8")
    prepare_dataset({"kind": "partnet", "root": str(tmp_path), "output": str(tmp_path / "bank"),
                     "format": "sem_seg_h5", "categories": ["Chair"], "splits": ["train"]})
    graph = load_knowledge_bank(tmp_path / "bank")[0]
    assert graph.metadata["training_role"] == "semantic_adapter_only"
    assert graph.metadata["hierarchy_status"] == "missing_from_sem_seg_h5"
    assert graph.metadata["ignored_unannotated_points"] == 1
    np.testing.assert_array_equal(graph.point_parts, [1, 2, 2])
