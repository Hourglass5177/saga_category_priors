import numpy as np
import pytest

from category_priors.category_knowledge.types import KnowledgeGraph, RegionGraph, TargetState
from category_priors.category_knowledge.retrieval import scoped_reference
from category_priors.category_knowledge.scene import export_candidates, make_region_overlay
from category_priors.category_knowledge.io import save_bundle, load_bundle


def target(**kwargs):
    return TargetState("s:target", "s", "shade", np.array([0]), scope_kind="part",
                       category_hypotheses=["lamp"], **kwargs)


def graph():
    return RegionGraph("s:target", np.array([0, 2]), np.array([[0, 0, 0], [1, 0, 0]]),
                       np.zeros((2, 448)), np.arange(2), np.zeros((2, 448)),
                       np.zeros((2, 12)), np.array([[0, 0, 0, 1, 0, 0, 0, 0],
                                                   [0, 0, 0, 0, 0, 0, 0, 0]]),
                       feature_valid=np.zeros(2, bool))


def test_category_label_cannot_expand_part_scope():
    reference = KnowledgeGraph("lamp1", "lamp", "whole lamp", ["lamp", "shade", "stem"],
        np.zeros((3, 448)), np.zeros((3, 12)), part_ids=["a", "b", "c"], parent_ids=[None, "a", "a"],
        points=np.array([[0, 0, 0], [0, 1, 0]]), point_parts=np.array([1, 2]))
    scoped = scoped_reference(reference, target())
    assert scoped.part_names == ["shade"]
    assert scoped.point_parts.tolist() == [0]
    unknown = TargetState("s:t", "s", "cloth", np.array([0]), scope_kind="part", category_hypotheses=["lamp"])
    assert scoped_reference(reference, unknown) is None


def test_holdout_cannot_enter_earlier_candidate_stage(tmp_path):
    state = target(excluded_camera_ids=["heldout"])
    row = {"camera_uid": "heldout", "original_ids": np.array([1]), "visible_mass": np.ones(1), "target_mass": np.ones(1)}
    with pytest.raises(ValueError, match="evaluation camera"):
        export_candidates(np.zeros((3, 3)), state, tmp_path / "candidate.npz", camera_evidence=[row])


def test_missing_prototype_and_observations_preserve_exact_g2(tmp_path):
    from category_priors.category_knowledge.pipeline import run_comparison
    from category_priors.category_knowledge.model import CategoryKnowledgeModel
    result = run_comparison(target(), graph(), [], CategoryKnowledgeModel(text_dim=768), tmp_path)
    for mode in ("generic", "node", "structure"):
        assert result[mode]["members"].tolist() == [0]
        assert result[mode]["match"].owners == ["unknown", "unknown"]
        assert result[mode]["match"].diagnostics["prototype_missing"]


def test_missing_category_prototype_cannot_inherit_generic_expansion(monkeypatch, tmp_path):
    from category_priors.category_knowledge.pipeline import run_comparison
    from category_priors.category_knowledge.solver import MatchCosts
    import category_priors.category_knowledge.model as learned
    regions = graph()
    regions.feature_valid[:] = True
    regions.region_features[:] = 1
    costs = MatchCosts(np.array([[0., 10., 20.], [0., 10., 20.]]), np.empty((2, 0)), np.zeros(2))
    monkeypatch.setattr(learned, "build_costs", lambda *args, **kwargs: costs)
    results = run_comparison(target(), regions, [], object(), tmp_path)
    assert results["generic"]["members"].tolist() == [0, 2]
    for mode in ("node", "structure"):
        assert results[mode]["members"].tolist() == [0]
        assert results[mode]["match"].diagnostics["reason"] == "no_compatible_reference"


def test_bundle_and_overlay_keep_original_zero_id(tmp_path):
    regions = graph()
    save_bundle(regions, tmp_path / "regions")
    reloaded = load_bundle(tmp_path / "regions", RegionGraph)
    assert reloaded.original_ids.tolist() == [0, 2]
    image = np.zeros((4, 4, 3), np.uint8)
    contributions = np.full((4, 4), -1, np.int64)
    contributions[:2] = 0
    overlay = make_region_overlay(image, contributions, reloaded, tmp_path / "view.png")
    assert overlay["region_ids"] == [0]


def test_camera_mask_union_does_not_duplicate_evidence():
    from category_priors.category_knowledge.observations import measure_camera_masks
    # Two pixel positions, one independent contribution per original Gaussian.
    def measure(mask):
        return {"original_ids": np.array([0, 1]), "inside": mask.ravel().astype(float), "visible": np.ones(2)}
    mask = np.array([[True, False]])
    row = measure_camera_masks("camera", [mask, mask], [np.array([[True, True]])], measure)
    assert row["target_mass"].tolist() == [0., 0.]
    assert row["external_mass"].tolist() == [0., 1.]
    assert row["conflict_mass"].tolist() == [1., 0.]


def test_native_alpha_roundoff_keeps_original_mass_but_bounds_fraction():
    from category_priors.category_knowledge.regions import aggregate_observations
    row = {"camera_uid": "I1", "original_ids": np.array([0]),
           "visible_mass": np.array([100.]), "target_mass": np.array([100.001])}
    result, _ = aggregate_observations(target(), np.array([0]), np.array([0]), [row])
    assert result[0, 0] == 1.
    assert row["target_mass"][0] == 100.001
    row["target_mass"][0] = 101.
    with pytest.raises(ValueError, match="cannot exceed"):
        aggregate_observations(target(), np.array([0]), np.array([0]), [row])
