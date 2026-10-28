"""Training-only metric geometry and equal-capacity category ablations."""
import json

import numpy as np
import pytest
import torch
from plyfile import PlyData, PlyElement

from category_priors.instance_formation.shape_bank import ShapeBank
from category_priors.instance_formation.shape_priors import ShapePriorConditioner
from experiments.instance_formation.prepare_metric_priors import (
    canonical_training_scans, compute_metric_statistics,
)


def test_training_split_rejects_physical_scene_leakage():
    with pytest.raises(ValueError, match="evaluation physical"):
        canonical_training_scans({"train": ["scene0000_00"], "evaluation": ["scene0000_01"]}, "train")
    with pytest.raises(ValueError, match="development physical"):
        canonical_training_scans({"train": ["scene0000_00"], "development": ["scene0000_01"]}, "train")
    selected, omitted = canonical_training_scans(
        {"final_train": ["scene0000_01", "scene0000_00"], "development": ["scene0000_01"]}, "final_train")
    assert selected == ["scene0000_00"] and omitted == ["scene0000_01"]


def test_raw_metric_pca_statistics_use_one_scan_per_physical_scene(tmp_path):
    scene = tmp_path / "scans/scene0000_00"
    scene.mkdir(parents=True)
    prefix = scene / "scene0000_00"
    xyz = np.array([[x, y, z] for x in (-2, 2) for y in (-1, 1) for z in (-.5, .5)], np.float32)
    vertices = np.empty(8, dtype=[("x", "f4"), ("y", "f4"), ("z", "f4")])
    for index, key in enumerate(("x", "y", "z")):
        vertices[key] = xyz[:, index]
    faces = np.empty(2, dtype=[("vertex_indices", "i4", (3,))])
    faces["vertex_indices"] = [[0, 1, 2], [5, 6, 7]]
    PlyData([PlyElement.describe(vertices, "vertex"), PlyElement.describe(faces, "face")]).write(str(prefix) + "_vh_clean_2.ply")
    (scene / "scene0000_00.txt").write_text("axisAlignment = " + " ".join(map(str, np.eye(4).reshape(-1))))
    (scene / "scene0000_00_vh_clean_2.0.010000.segs.json").write_text(json.dumps({"segIndices": [7] * 8}))
    (scene / "scene0000_00.aggregation.json").write_text(json.dumps({"segGroups": [
        {"id": 0, "objectId": 0, "label": "chair", "segments": [7]}]}))
    label_map = tmp_path / "labels.tsv"
    label_map.write_text("raw_category\tid\tnyu40id\nchair\t2\t5\n")
    split_path = tmp_path / "splits.json"
    split_path.write_text(json.dumps({"train": ["scene0000_00", "scene0000_01"], "evaluation": ["scene0001_00"]}))
    output = tmp_path / "metrics.json"
    result = compute_metric_statistics(split_path, tmp_path / "scans", label_map, output)
    chair = result["class_names"].index("chair")
    assert result["counts"][chair] == 1 and sum(result["counts"]) == 1
    assert result["omitted_repeat_scans"] == ["scene0000_01"]
    np.testing.assert_allclose(np.exp(result["log_dimensions_mean"][chair]), [4, 2, 1], atol=1e-6)
    assert not result["variance_valid"][chair] and not result["normalized_CAD_dimensions_used"]
    assert result["samples"][0]["physical_object_id"] == "scene0000:object-0"
    module = ShapePriorConditioner(class_names=result["class_names"], query_dim=8, hidden_dim=8,
                                    class_metric_statistics=output)
    assert module.class_metric_valid[chair] and not module.class_metric_log_mean.requires_grad


def test_knowledge_modes_recompute_category_shape_and_metric_conditioning():
    torch.manual_seed(3)
    names = ["wall", "chair", "table"]
    bank = ShapeBank(torch.randn(4, 4096, 8), torch.tensor([1, 1, 2, 2]), list("abcd"), names)
    metrics = {"schema": "instance_formation_class_metric_statistics_v1", "class_names": names,
               "dimension_order": "descending_pca_obb_extent_metres", "split": "train",
               "counts": [0, 10, 20], "valid": [False, True, True],
               "log_dimensions_mean": [[0, 0, 0], [2, 1, 0], [1, .5, -.5]],
               "log_dimensions_std": [[0, 0, 0], [.2, .1, .3], [.3, .4, .2]]}
    seed = next(value for value in range(20) if not torch.equal(torch.randperm(3, generator=torch.Generator().manual_seed(value)), torch.arange(3)))
    modules = {mode: ShapePriorConditioner(bank, query_dim=8, hidden_dim=8,
                                          class_metric_statistics=metrics, knowledge_mode=mode,
                                          knowledge_seed=seed) for mode in ("correct", "agnostic", "shuffled")}
    for module in modules.values():
        module.load_state_dict(modules["correct"].state_dict())
    queries = torch.randn(1, 2, 8)
    logits = torch.tensor([[[-2., 3., 1.], [-3., 1., 4.]]])
    outputs = {name: module(queries, logits) for name, module in modules.items()}
    assert len({sum(p.numel() for p in module.parameters()) for module in modules.values()}) == 1
    assert torch.allclose(outputs["agnostic"]["class_posterior"], torch.full((1, 2, 3), 1 / 3))
    assert outputs["agnostic"]["candidate_valid"].all()  # visual CAD retrieval remains available
    assert torch.allclose(outputs["agnostic"]["query_delta"], modules["agnostic"](queries, -logits)["query_delta"])
    permutation = modules["shuffled"].knowledge_permutation
    assert torch.allclose(outputs["shuffled"]["class_posterior"],
                          outputs["correct"]["class_posterior"].index_select(-1, permutation))
    assert not torch.allclose(outputs["shuffled"]["query_delta"], outputs["correct"]["query_delta"])
    for name, output in outputs.items():
        weights = output["class_posterior"] * torch.tensor([0., 1., 1.])
        weights = weights / weights.sum(-1, keepdim=True)
        expected = weights @ torch.tensor(metrics["log_dimensions_mean"])
        assert torch.allclose(output["metric_log_mean"], expected)
    outputs["correct"]["query_delta"].square().mean().backward()
    assert modules["correct"].class_metric_embedding[0].weight.grad.abs().sum() > 0
    assert modules["shuffled"].knowledge_metadata()["permutation_applied"]


def test_unknown_observed_dimensions_do_not_create_nan_priors():
    module = ShapePriorConditioner(class_names=["chair", "table"], query_dim=8, hidden_dim=8)
    result = module(torch.randn(1, 1, 8), observed_dimensions=torch.full((1, 1, 3), float("nan")),
                     dimensions_valid=torch.zeros(1, 1, 3, dtype=torch.bool))
    assert torch.isfinite(result["query_delta"]).all()
    assert result["metric_coverage"].eq(0).all()
