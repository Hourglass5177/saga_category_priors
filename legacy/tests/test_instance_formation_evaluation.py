"""Geometry-only mappings and an end-to-end wrapper around actual upstream AP."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from plyfile import PlyData, PlyElement

from category_priors.joint_instance.evaluation import FrozenPredictions, save_frozen_predictions
from experiments.instance_formation.evaluate import create_mapping, run_evaluation, _gt_labels


ROOT = Path(__file__).resolve().parents[3]
EVALUATOR = ROOT / ".agents/reference-code/20261027/ScanNet-evaluator/3830fce7f8b2e48ef047ef7fd76ea5f62903f51c/BenchmarkScripts/3d_evaluation/evaluate_semantic_instance.py"


def write_ply(path, xyz):
    values = np.empty(len(xyz), dtype=[("x", "f4"), ("y", "f4"), ("z", "f4")])
    for index, key in enumerate(("x", "y", "z")):
        values[key] = xyz[:, index]
    PlyData([PlyElement.describe(values, "vertex")]).write(str(path))


def test_geometry_mapping_threshold_and_explicit_coordinate_transform(tmp_path):
    prediction = tmp_path / "gaussians.ply"
    mesh = tmp_path / "mesh.ply"
    write_ply(prediction, np.array([[1, 0, 0], [2, 0, 0]], np.float32))
    write_ply(mesh, np.array([[0, 0, 0], [1, 0, 0], [9, 0, 0]], np.float32))
    transform = np.eye(4); transform[0, 3] = -1
    path = tmp_path / "transform.npy"
    np.save(path, transform)
    output = tmp_path / "mapping.npy"
    result = create_mapping(prediction, mesh, output, max_distance=.02, prediction_transform=path)
    assert np.array_equal(np.load(output), [0, 1, -1])
    assert result["geometry_only"] and result["unrepresented_vertices"] == 1
    assert result["max_distance_m"] == .02
    with pytest.raises(FileExistsError):
        create_mapping(prediction, mesh, output, max_distance=.02)


def test_encoded_gt_rejects_raw_semantics_and_incomplete_vertex_domain(tmp_path):
    path = tmp_path / "gt.txt"
    np.savetxt(path, [2, 2], fmt="%d")
    row = {"gt_encoded": str(path), "gt_source": "fixture_raw_semantics_invalid"}
    with pytest.raises(ValueError, match="raw_semantic_id"):
        _gt_labels(row, tmp_path, 2)
    np.savetxt(path, [2001, 2001], fmt="%d")
    with pytest.raises(ValueError, match="every original mesh vertex"):
        _gt_labels(row, tmp_path, 3)


def test_real_upstream_ap_wrapper_full_mesh_and_coverage_groups(tmp_path):
    if not EVALUATOR.is_file():
        pytest.skip("Requires the explicitly cached upstream ScanNet evaluator")
    xyz = np.zeros((150, 3), np.float32)
    xyz[:, 0] = np.arange(150) * .001
    xyz[-1, 0] = 9  # no reconstruction support; retained in the GT denominator
    mesh = tmp_path / "mesh.ply"; prediction_geometry = tmp_path / "gaussians.ply"
    write_ply(mesh, xyz); write_ply(prediction_geometry, xyz[:-1])
    mapping = tmp_path / "mesh-to-gaussian.npy"
    create_mapping(prediction_geometry, mesh, mapping, max_distance=.02)
    frozen = FrozenPredictions(torch.ones(149, dtype=torch.long), torch.tensor([1]),
                               torch.tensor([.9]), "scene0000_00", "scene0000")
    prediction = tmp_path / "scene0000_00.npz"
    save_frozen_predictions(frozen, prediction)
    aggregation = tmp_path / "scene0000_00.aggregation.json"
    aggregation.write_text(json.dumps({"segGroups": [{"id": 0, "objectId": 0, "label": "chair", "segments": [7]}]}))
    segments = tmp_path / "segments.json"
    segments.write_text(json.dumps({"segIndices": [7] * 150}))
    labels = tmp_path / "labels.tsv"
    labels.write_text("raw_category\tid\tnyu40id\nchair\t2\t5\n", encoding="utf-8")
    coverage = tmp_path / "covered.json"
    coverage.write_text(json.dumps(["chair"]))
    manifest = tmp_path / "evaluation.json"
    manifest.write_text(json.dumps({"scenes": [{"scene_id": "scene0000_00", "prediction": prediction.name,
        "mesh_ply": mesh.name, "mesh_mapping": mapping.name,
        "gt_scannet": {"aggregation": aggregation.name, "segments": segments.name, "label_map": labels.name}}]}))
    report = run_evaluation(manifest, EVALUATOR, tmp_path / "result", coverage_classes=coverage)
    assert report["protocol"] == "scannet200_protocol_adapter" and not report["official_server_result"]
    assert report["groups"]["all_object_classes"]["defined_class_count"] == 198
    assert report["groups"]["all_object_classes"]["classes_with_GT"] == 1
    assert report["groups"]["covered_classes"]["AP_50_90"] == 1
    assert report["groups"]["head"]["AP50"] == 1
    assert report["groups"]["tail"]["AP50"] is None
    assert report["scene_inputs"]["scene0000_00"]["unmapped_GT_vertices_retained"] == 1
    assert len(np.loadtxt(tmp_path / "result/gt/scene0000_00.txt")) == 150
    assert np.unique(np.loadtxt(tmp_path / "result/gt/scene0000_00.txt")).tolist() == [2001]
