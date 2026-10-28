"""Exercise the cached upstream AP code without changing predictions or GT."""
import os
from pathlib import Path

import numpy as np
import pytest

from category_priors.joint_instance.official_evaluation import _load_upstream


@pytest.fixture
def upstream():
    source = os.environ.get("SCANNET_EVALUATOR")
    if not source:
        pytest.skip("Set SCANNET_EVALUATOR to the cached public source")
    return _load_upstream(Path(source))[0]


@pytest.mark.parametrize("kind, expected", [("ignored", 0.), ("perfect", 1.), ("none", 0.)])
def test_present_gt_empty_ranking_and_perfect_match(upstream, kind, expected):
    label = upstream["CLASS_LABELS"][0]
    gt = dict(instance_id=2001, vert_count=1000, med_dist=0., dist_conf=1., matched_pred=[])
    predictions = []
    if kind == "ignored":
        predictions = [dict(filename="ignored", vert_count=100, void_intersection=100,
                            confidence=.9, matched_gt=[])]
    elif kind == "perfect":
        prediction = dict(filename="perfect", vert_count=1000, void_intersection=0,
                          confidence=.9, matched_gt=[dict(gt, intersection=1000)])
        gt["matched_pred"] = [dict(prediction, intersection=1000)]
        predictions = [prediction]
    matches = {"scene": {"gt": {name: [gt] if name == label else [] for name in upstream["CLASS_LABELS"]},
                         "pred": {name: predictions if name == label else [] for name in upstream["CLASS_LABELS"]}}}
    ap = upstream["evaluate_matches"](matches)
    np.testing.assert_array_equal(ap[0, 0], expected)
    assert np.isnan(ap[0, 1:]).all()  # Absent GT classes remain excluded.
