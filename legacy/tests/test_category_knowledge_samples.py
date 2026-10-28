from copy import deepcopy

import numpy as np
import pytest
import torch

from category_priors.category_knowledge.geometry import geometry_descriptors
from category_priors.category_knowledge.model import CategoryKnowledgeModel
from category_priors.category_knowledge.pooling import pool_annotated_features
from category_priors.category_knowledge.samples import (
    AugmentationConfig, load_calibration_samples, make_training_samples, physical_uid, split_objects,
)
from category_priors.category_knowledge.training import TrainingConfig, sample_loss
from category_priors.category_knowledge.types import KnowledgeGraph, RelationEdge


def graph(uid, split="train"):
    rng = np.random.default_rng(int(uid[-1]))
    points = np.concatenate([rng.normal(scale=.04, size=(12, 3)) + center
                             for center in ([0, 0, 0], [.5, 0, 0], [.25, 0, .6])])
    labels = np.repeat(np.arange(3), 12)
    features = np.zeros((36, 448), np.float32)
    features[labels < 2, 0] = 1
    features[labels == 2, 1] = 1
    value = KnowledgeGraph(uid, "chair", "whole", ["leg", "leg", "seat"],
                           np.zeros((3, 448)), geometry_descriptors(points, labels),
                           edges=[RelationEdge(0, 2, "physical_contact", provenance="annotation"),
                                  RelationEdge(1, 2, "physical_contact", provenance="annotation")],
                           points=points, point_parts=labels,
                           provenance={"physical_object_uid": "cad:" + uid, "annotation_source": "manual fixture part annotation"},
                           metadata={"split": split, "part_semantic_paths": ["chair/base/leg", "chair/base/leg", "chair/seat"]})
    return value, features


def test_sample_labels_trace_to_objects_parts_and_repeated_semantics():
    first, f1 = graph("shape1")
    second, f2 = graph("shape2")
    reference, f3 = graph("shape3")
    config = AugmentationConfig(visible_fraction=(1., 1.), dropout=0, merge_probability=0)
    samples = make_training_samples([first, second], [reference], {first.uid: f1, second.uid: f2, reference.uid: f3},
                                    augmentations=2, seed=3, config=config)
    assert len(samples) == 4
    assert any({0, 1} in row.correspondence_sets for row in samples)
    for row in samples:
        assert row.metadata["same_class_distractor"]
        assert row.physical_object_uid != physical_uid(row.reference)
        assert set(row.regions.region_names) == {"unknown"}
        assert row.regions.text_features.shape[1] == 0  # No frozen semantic vectors were supplied.
        source = np.asarray(row.regions.metadata["source_object_uids"])
        for i, label in enumerate(row.owner_labels):
            unique = set(source[row.regions.point_regions == i])
            assert label == (0 if unique == {row.physical_object_uid} else 1)
        for i, k, j, l, label in row.relation_labels:
            if row.owner_labels[i] == 1 or row.owner_labels[k] == 1:
                assert label == 0
        assert row.regions.features.shape[1] == 448
        assert row.metadata["visibility"] == "random_halfspace_and_dropout"


def test_grouping_errors_preserve_annotation_and_do_not_become_part_gt():
    first, f1 = graph("shape1")
    second, f2 = graph("shape2")
    reference, f3 = graph("shape3")
    config = AugmentationConfig(visible_fraction=(1., 1.), dropout=0, merge_probability=1)
    original = first.point_parts.copy()
    rows = make_training_samples([first, second], [reference], {first.uid: f1, second.uid: f2, reference.uid: f3},
                                 augmentations=1, seed=4, config=config)
    assert all(row.metadata["grouping_error"] for row in rows)
    np.testing.assert_array_equal(original, first.point_parts)
    for row in rows:
        parts = np.asarray(row.regions.metadata["source_annotated_parts"])
        uids = np.asarray(row.regions.metadata["source_object_uids"])
        for i, allowed in enumerate(row.correspondence_sets):
            take = row.regions.point_regions == i
            if len(set(zip(uids[take], parts[take]))) > 1:
                assert allowed is None


def test_physical_split_and_validation_reference_leakage_are_enforced(tmp_path):
    first, f1 = graph("shape1")
    alias = deepcopy(first)
    alias.uid = "shape1:subscope"
    second, f2 = graph("shape2")
    third, _ = graph("shape3")
    train, val = split_objects([first, alias, second, third], seed=7)
    assert not {physical_uid(x) for x in train} & {physical_uid(x) for x in val}
    second.metadata["split"] = "val"
    with pytest.raises(ValueError, match="reference bank"):
        make_training_samples([second], [first, second], {first.uid: f1, second.uid: f2})
    path = tmp_path / "features.npy"
    np.save(path, f1)
    rows = make_training_samples([second], [first], {first.uid: path, second.uid: f2}, augmentations=1)
    assert rows[0].metadata["split"] == "validation"
    assert rows[0].metadata["distractor_uid"] is None
    assert rows[0].metadata["reference_mode"] == "cross_object_semantic"


def test_calibration_known_mask_supervises_only_owner_head(tmp_path):
    reference, _ = graph("shape1")
    observations = np.tile([.4, .2, 1, .5, 0, 1, 1, 1], (4, 1)).astype(np.float32)
    path = tmp_path / "known.npz"
    np.savez(path, observations=observations, known_owner=np.array([0, 1, -1, 1]), known=np.array([1, 1, 1, 0], bool))
    manifest = {"samples": [{"scene_id": "scene0191_00", "physical_object_uid": "scene0191:object3",
                              "camera_uid": "frame120", "npz": str(path),
                              "annotation_source": "official ScanNet instance labels, source.json#object3"}]}
    row = load_calibration_samples(manifest, reference)[0]
    assert row.owner_labels.tolist() == [0, 1, -1, -1]
    assert row.correspondence_sets == [None] * 4 and not row.relation_labels
    model = CategoryKnowledgeModel(text_dim=8)
    loss, metrics = sample_loss(model, row, TrainingConfig())
    loss.backward()
    assert model.owner_head[-1].weight.grad is not None
    assert model.part_projection[0].weight.grad is None
    before = metrics["loss"]
    row.regions.observations[2:] = 100
    after = sample_loss(model, row, TrainingConfig())[1]["loss"]
    assert before == pytest.approx(after)
    manifest["samples"][0]["scene_id"] = "scene0378_01"
    with pytest.raises(ValueError, match="calibration"):
        load_calibration_samples(manifest, reference)


def test_missing_identity_or_point_features_cannot_silently_become_training_data():
    first, f1 = graph("shape1")
    second, f2 = graph("shape2")
    with pytest.raises(ValueError, match="point features"):
        make_training_samples([first], [second], {first.uid: f1})
    second.provenance.pop("physical_object_uid")
    with pytest.raises(ValueError, match="physical_object_uid"):
        make_training_samples([first], [second], {first.uid: f1, second.uid: f2})


def test_simulated_visible_names_train_text_and_keep_mixed_regions_unknown():
    first, f1 = graph("shape1")
    second, f2 = graph("shape2")
    reference, f3 = graph("shape3")
    vectors = np.random.default_rng(8).normal(size=(2, 8)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    for source in (first, second, reference):
        source.text_features = vectors[[0, 0, 1]].copy()
    config = AugmentationConfig(visible_fraction=(1., 1.), dropout=0, merge_probability=1,
                                simulated_name_probability=1.)
    rows = make_training_samples([first, second], [reference], {first.uid: f1, second.uid: f2, reference.uid: f3},
                                 augmentations=1, seed=4, config=config)
    graphs = {source.uid: source for source in (first, second)}
    named_count = mixed_count = 0
    for row in rows:
        parts = np.asarray(row.regions.metadata["source_annotated_parts"])
        uids = np.asarray(row.regions.metadata["source_graph_uids"])
        assert row.metadata["query_text_input"] == "simulated_known_visible_semantics"
        for region in range(row.regions.region_count):
            selected = row.regions.point_regions == region
            annotations = set(zip(uids[selected], parts[selected]))
            if len(annotations) == 1:
                source_uid, part = next(iter(annotations))
                np.testing.assert_array_equal(row.regions.text_features[region], graphs[source_uid].text_features[part])
                assert row.regions.region_names[region] == graphs[source_uid].part_names[part]
                named_count += 1
            else:
                assert row.regions.region_names[region] == "unknown"
                assert not row.regions.text_features[region].any()
                mixed_count += 1
    assert named_count and mixed_count
    model = CategoryKnowledgeModel(text_dim=8)
    sum(sample_loss(model, row, TrainingConfig())[0] for row in rows).backward()
    assert model.text_projection.weight.grad.abs().max() > 0
    config.simulated_name_probability = 0
    unnamed = make_training_samples([first], [reference], {first.uid: f1, reference.uid: f3},
                                    augmentations=1, seed=4, config=config)[0]
    assert not unnamed.regions.text_features.any()
    assert set(unnamed.regions.region_names) == {"unknown"}


def test_annotated_feature_pooling_includes_descendants_without_duplicate_points():
    points = np.zeros((3, 3), np.float32)
    values = np.zeros((3, 448), np.float32)
    values[0, 0], values[1:, 1] = 1, 1
    source = KnowledgeGraph("tree", "chair", "root", ["chair", "base", "leg", "seat", "empty"],
        np.zeros((5, 448)), np.zeros((5, 12)), part_ids=["root", "base", "leg", "seat", "empty"],
        parent_ids=[None, "root", "base", "root", "root"], points=points, point_parts=[2, 3, 3])
    features, valid = pool_annotated_features(source, values)
    assert valid.tolist() == [True, True, True, True, False]
    np.testing.assert_allclose(features[0, :2], np.array([1, 2]) / np.sqrt(5))
    np.testing.assert_array_equal(features[1], features[2])
    assert features[3, 1] == 1
    assert not source.part_features.any()
    source.parent_ids[0] = "leg"
    with pytest.raises(ValueError, match="cycle"):
        pool_annotated_features(source, values)


def test_training_alternates_exact_partial_self_and_semantic_other_objects():
    first, f1 = graph("shape1")
    second, f2 = graph("shape2")
    originals = {source.uid: source.point_parts.copy() for source in (first, second)}
    rows = make_training_samples([first, second], [first, second], {first.uid: f1, second.uid: f2},
        augmentations=4, seed=77, config=AugmentationConfig(merge_probability=0, visible_fraction=(.8, .8)))
    assert len(rows) == 8
    assert sum(row.metadata["reference_mode"] == "same_object_exact" for row in rows) == 4
    repeated_cross = False
    for row in rows:
        exact = row.metadata["augmentation"] % 2 == 0
        assert (row.physical_object_uid == physical_uid(row.reference)) == exact
        assert not row.metadata["reference_is_augmented"]
        source_parts = np.asarray(row.regions.metadata["source_annotated_parts"])
        source_objects = np.asarray(row.regions.metadata["source_object_uids"])
        assert (source_objects == row.physical_object_uid).sum() < len(first.points)
        assert row.regions.metadata["hierarchy"]["annotation_input"] is False
        assert row.regions.metadata["hierarchy"]["source"] == "frozen_region_features"
        assert set(row.regions.region_names) == {"unknown"}  # IDs did not become query semantic input.
        for region, allowed in enumerate(row.correspondence_sets):
            if row.owner_labels[region] != 0:
                assert allowed is None
                continue
            part = int(np.unique(source_parts[row.regions.point_regions == region])[0])
            if exact:
                assert allowed == {part}
            elif part in (0, 1):
                assert allowed == {0, 1}
                repeated_cross = True
    assert repeated_cross
    for source in (first, second):
        np.testing.assert_array_equal(source.point_parts, originals[source.uid])


def test_exact_same_object_mapping_uses_annotation_ids_not_array_positions():
    query, fq = graph("shape1")
    alias = deepcopy(query)
    alias.uid += ":complete-alias"
    order = np.array([2, 0, 1])
    inverse = np.argsort(order)
    for field in ("part_names", "part_ids", "parent_ids"):
        setattr(alias, field, [getattr(alias, field)[i] for i in order])
    alias.part_features = alias.part_features[order]
    alias.part_geometry = alias.part_geometry[order]
    alias.point_parts = inverse[alias.point_parts]
    alias.metadata["part_semantic_paths"] = [alias.metadata["part_semantic_paths"][i] for i in order]
    rows = make_training_samples([query], [alias], {query.uid: fq, alias.uid: fq}, augmentations=2,
        config=AugmentationConfig(merge_probability=0, distractor_probability=0))
    assert all(row.metadata["reference_mode"] == "same_object_exact" for row in rows)
    for row in rows:
        parts = np.asarray(row.regions.metadata["source_annotated_parts"])
        for region, allowed in enumerate(row.correspondence_sets):
            part = int(np.unique(parts[row.regions.point_regions == region])[0])
            assert allowed == {int(inverse[part])}
    alias.provenance["annotation_source"] = "independent annotation ID namespace"
    with pytest.raises(ValueError, match="verified complete same-object"):
        make_training_samples([query], [alias], {query.uid: fq, alias.uid: fq}, augmentations=1)
    query.metadata["split"] = "val"
    with pytest.raises(ValueError, match="validation query object"):
        make_training_samples([query], [alias], {query.uid: fq, alias.uid: fq}, augmentations=1)
