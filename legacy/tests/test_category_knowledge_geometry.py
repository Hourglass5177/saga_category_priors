import numpy as np
import pytest

from category_priors.category_knowledge.geometry import geometry_descriptors, select_candidate_ids
from category_priors.category_knowledge.regions import build_region_graph
from category_priors.category_knowledge.types import TargetState


def target(g2=(0, 1), excluded=()):
    return TargetState("target", "scene", "body", np.asarray(g2, np.int64),
                       excluded_camera_ids=list(excluded))


def test_geometry_normalizes_scale_translation_and_preserves_input():
    xyz = np.array([[0., 0., 0.], [2., 0., 0.], [0., 1., 0.], [0., 0., .3]])
    old = xyz.copy()
    labels = np.array([0, 0, 1, 1])
    descriptor = geometry_descriptors(xyz, labels)
    np.testing.assert_allclose(descriptor, geometry_descriptors(xyz * 7 + [9, -2, 4], labels), atol=1e-6)
    np.testing.assert_array_equal(xyz, old)
    assert descriptor.shape == (2, 12)
    assert np.isfinite(geometry_descriptors([[1, 1, 1]], np.array([0]))).all()
    with pytest.raises(ValueError, match="contiguous"):
        geometry_descriptors(xyz, np.array([0, 0, 2, 2]))


def test_candidates_include_zero_outside_g2_and_other_sources_in_one_hop():
    xyz = np.array([[0., 0, 0], [.1, 0, 0], [.2, 0, 0], [4, 0, 0], [4.1, 0, 0], [9, 0, 0]])
    result = select_candidate_ids(xyz, [0], [3], [5], neighborhood_radius=.11)
    assert result.tolist() == [0, 1, 3, 4, 5]  # point 2 cannot flood through 1
    assert select_candidate_ids(xyz, [0], k_neighbors=1).tolist() == [0, 1]
    assert select_candidate_ids(xyz, [], k_neighbors=2).tolist() == []
    with pytest.raises(ValueError, match="domain"):
        select_candidate_ids(xyz, [6])


def test_regions_split_disconnected_surfaces_and_observed_boundaries_with_original_order():
    original = np.array([7, 0, 4, 9, 2])
    xyz = np.array([[0, 0, 0], [.1, 0, 0], [.2, 0, 0], [5, 0, 0], [5.1, 0, 0]], np.float32)
    features = np.ones((5, 448), np.float32)
    graph = build_region_graph(target(), original, xyz, features, n_clusters=1,
        boundary_labels=np.array([0, 0, 1, 1, 1]), max_connection_distance=.15)
    np.testing.assert_array_equal(graph.original_ids, original)
    np.testing.assert_array_equal(graph.xyz, xyz)
    assert graph.point_regions[0] == graph.point_regions[1]
    assert graph.point_regions[1] != graph.point_regions[2]
    assert graph.point_regions[2] != graph.point_regions[3]
    assert graph.point_regions[3] == graph.point_regions[4]
    assert any(edge.source != edge.target for edge in graph.edges)
    assert sorted(np.concatenate([graph.member_ids(i) for i in range(graph.region_count)]).tolist()) == sorted(original.tolist())


def test_per_camera_dedup_unknown_and_sparse_original_id_mapping():
    xyz = np.array([[0., 0, 0], [.01, 0, 0]], np.float32)
    row = {"camera_uid": "c1", "observation_uid": "sam", "original_ids": [0, 9],
           "visible_mass": [2., 4.], "target_mass": [1., 0.]}
    graph = build_region_graph(target((0,)), [9, 0], xyz, np.ones((2, 448)),
                               camera_evidence=[row, dict(row, observation_uid="repeated_qwen")], n_clusters=1)
    assert graph.region_count == 1
    np.testing.assert_allclose(graph.observations[0], [1 / 6, 0, np.log1p(3), .5, 0, np.log1p(1), 1, 0])
    assert len(graph.evidence_refs) == 1
    no_observation = build_region_graph(target((0,)), [9, 0], xyz, n_clusters=1)
    assert no_observation.observations[0, 1] == 0
    assert no_observation.observations[0, 7] == 0
    assert not no_observation.feature_valid.any()
    np.testing.assert_array_equal(no_observation.xyz, xyz)
    with pytest.raises(ValueError, match="consolidated"):
        build_region_graph(target(), [9, 0], xyz, camera_evidence=[row, dict(row, target_mass=[0., 0.])])
    with pytest.raises(ValueError, match="evaluation camera"):
        build_region_graph(target(excluded=["c1"]), [9, 0], xyz, camera_evidence=[row])


def test_external_requires_explicit_mass_and_invalid_mass_is_rejected():
    row = {"camera_uid": "c", "original_ids": [0], "visible_mass": [2.],
           "target_mass": [0.], "external_mass": [1.], "conflict_mass": [.25]}
    graph = build_region_graph(target(), [0], [[0, 0, 0]], camera_evidence=[row])
    np.testing.assert_allclose(graph.observations[0, [0, 1, 4, 6, 7]], [0, .5, .125, 0, 1])
    with pytest.raises(ValueError, match="exceed visible"):
        build_region_graph(target(), [0], [[0, 0, 0]], camera_evidence=[dict(row, target_mass=[3.])])
