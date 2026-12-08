import json

import numpy as np

from category_priors.gvote import (GvoteParams, build_candidates, candidate_score, full_seen,
                                   load_candidates, save_candidates, small_channel_classes,
                                   spread_votes)
from category_priors.size_prior import PriorTable


def _scene():
    """A 'cup' blob of 200 Gaussians (10 cm) on a 'table' slab, 2 m away a second blob."""
    rng = np.random.default_rng(0)
    cup = rng.uniform(-0.05, 0.05, size=(200, 3))
    table = np.c_[rng.uniform(-1, 1, 4000), rng.uniform(-0.5, 0.5, 4000), rng.uniform(-0.12, -0.1, 4000)]
    far = rng.uniform(-0.05, 0.05, size=(150, 3)) + [2.0, 0, 0]
    return np.vstack([cup, table, far]).astype(np.float32)


def _votes(xyz, observed_every=3):
    """Every 3rd Gaussian observed; cup and far blob vote class 1, table class 0."""
    count = len(xyz)
    ids = np.arange(0, count, observed_every)
    seen = np.full(len(ids), 10)
    hits = np.zeros((len(ids), 2), dtype=np.int64)
    is_cup = (ids < 200) | (ids >= 4200)
    hits[is_cup, 1] = 9
    hits[~is_cup, 0] = 8
    return ids, seen, hits


def test_spread_votes_fills_unobserved_neighbours():
    xyz = _scene()
    ids, seen, hits = _votes(xyz)
    ratio = spread_votes(xyz, ids, seen, hits, len(xyz), 3, "knn", 8, 0.05)
    assert np.isfinite(ratio[:200]).all()
    assert (ratio[:200, 1] > 0.5).mean() > 0.9
    none = spread_votes(xyz, ids, seen, hits, len(xyz), 3, "none", 8, 0.05)
    assert np.isnan(none[1]).all()


def test_candidates_are_components_and_gate_uses_prior(tmp_path):
    xyz = _scene()
    ids, seen, hits = _votes(xyz)
    ratio = spread_votes(xyz, ids, seen, hits, len(xyz), 3, "knn", 8, 0.05)
    prior_path = tmp_path / "p.json"
    prior_path.write_text(json.dumps({"dimensions_m": {"cup": [0.1, 0.1, 0.1], "table": [1.5, 0.8, 0.7]}}))
    priors = PriorTable(prior_path, ("cup", "table"), "prior", 0, gate="range", tau=3.0)
    saga = ["table", "cup"]
    cands = build_candidates(xyz, ratio, full_seen(ids, seen, len(xyz)), ["cup"], saga,
                             GvoteParams(cc_radius=0.03, min_component=10), priors)
    assert len(cands) == 2  # two separated blobs
    sizes = sorted(len(c["members"]) for c in cands)
    assert sizes[0] >= 140 and sizes[1] >= 190
    assert all(c["prior_keep"] for c in cands)
    assert 0 < candidate_score(cands[0], "s3") <= candidate_score(cands[0], "s1") <= 1


def test_channel_is_defined_by_prior_size(tmp_path):
    prior_path = tmp_path / "p.json"
    prior_path.write_text(json.dumps({"dimensions_m": {"cup": [0.1, 0.1, 0.1], "bed": [2, 1.6, 0.5]}}))
    priors = PriorTable(prior_path, ("cup", "bed"), "prior", 0, gate="range", tau=3.0)
    assert small_channel_classes(priors, ["cup", "bed", "remote"], 0.886) == ["cup"]


def test_candidate_file_round_trip(tmp_path):
    cands = [{"class": "cup", "members": np.array([3, 1, 2]), "mean_vote": 0.8,
              "observed_frac": 0.5, "prior_keep": True, "prior_excess": 0.2},
             {"class": "book", "members": np.array([9]), "mean_vote": 0.6,
              "observed_frac": 1.0, "prior_keep": False, "prior_excess": None}]
    save_candidates(tmp_path / "s.npz", cands)
    back = load_candidates(tmp_path / "s.npz")
    assert [c["class"] for c in back] == ["cup", "book"]
    assert back[0]["members"].tolist() == [3, 1, 2] and back[1]["prior_excess"] is None
    assert back[1]["prior_keep"] is False


def test_accumulator_unions_masks_per_class_and_counts_pixels():
    import torch

    from category_priors.gvote import GaussianVoteAccumulator, label_to_saga20

    saga = ["plant", "cup"]
    mapping = label_to_saga20(("flower", "cup", "wall"), saga)
    assert mapping == [0, 1, -1]
    acc = GaussianVoteAccumulator(4, mapping, 2)
    contributor = torch.tensor([[0, 0, 1], [2, 3, 3]])
    valid = torch.tensor([[True, True, True], [True, True, False]])
    cup_a = torch.tensor([[True, True, False], [False, False, False]])
    cup_b = torch.tensor([[True, False, False], [False, True, False]])  # overlaps cup_a
    wall = torch.ones(2, 3, dtype=torch.bool)
    acc.add(contributor, valid, torch.stack([cup_a, cup_b, wall]), torch.tensor([1, 1, 2]))
    ids, seen, hits = acc.arrays()
    assert ids.tolist() == [0, 1, 2, 3] and seen.tolist() == [2, 1, 1, 1]
    assert hits[:, 1].tolist() == [2, 0, 0, 1] and hits[:, 0].sum() == 0
