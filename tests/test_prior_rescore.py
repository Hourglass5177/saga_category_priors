import json
import math

import numpy as np
import pytest

from tools.prior_rescore import (CHI2_3_95, LABEL_THRESHOLD, PriorTable, rescore_scene,
                                 robust_extents, weight_from_d2)


def _prior_file(tmp_path):
    """book ~ 0.30 x 0.20 x 0.05 m, chair ~ 0.9 x 0.6 x 0.6 m, cup ~ 0.10^3 m."""
    names = ["book", "chair", "cup"]
    means = [np.log([0.30, 0.20, 0.05]), np.log([0.9, 0.6, 0.6]), np.log([0.10, 0.10, 0.09])]
    cov = (0.1 ** 2) * np.eye(3)
    rng = np.random.default_rng(0)
    samples = [{"class_name": name, "dimensions_m": list(np.exp(mean + rng.normal(0, 0.1, 3)))}
               for name, mean in zip(names, means) for _ in range(20)]
    payload = {"class_names": names,
               "log_dimensions_mean": [m.tolist() for m in means],
               "log_dimensions_cov": [cov.tolist()] * 3,
               "variance_valid": [True, True, True],
               "samples": samples}
    path = tmp_path / "priors.json"
    path.write_text(json.dumps(payload))
    return path


def _box(center, extents, n=400, seed=0):
    rng = np.random.default_rng(seed)
    return np.asarray(center) + rng.uniform(-0.5, 0.5, size=(n, 3)) * np.asarray(extents)


def test_weight_is_one_inside_the_95_region_and_decays_outside():
    assert weight_from_d2(0.0) == 1.0
    assert weight_from_d2(CHI2_3_95) == 1.0
    assert math.isclose(weight_from_d2(CHI2_3_95 + 2.0), math.exp(-1.0))


def test_robust_extents_recover_box_size_and_ignore_a_floater():
    points = _box([0, 0, 0], [0.3, 0.2, 0.05])
    points = np.vstack([points, [[5.0, 5.0, 5.0]]])
    extents = robust_extents(points)
    assert extents[0] == pytest.approx(0.3, rel=0.1)
    assert extents[2] == pytest.approx(0.05, rel=0.2)


def test_rescore_keeps_plausible_book_drops_huge_book_and_ignores_chair(tmp_path):
    priors = PriorTable(_prior_file(tmp_path), ("book",), "prior", 0)
    good = _box([0, 0, 0], [0.3, 0.2, 0.05], seed=1)
    huge = _box([3, 0, 0], [1.5, 1.0, 0.8], seed=2)
    chair = _box([6, 0, 0], [3.0, 3.0, 3.0], seed=3)
    xyz = np.vstack([good, huge, chair])
    labels = np.repeat([0, 1, 2], [len(good), len(huge), len(chair)])
    output = {"point_labels": labels.tolist(),
              "instances": {"0": {"class": "book", "score": 0.6},
                            "1": {"class": "book", "score": 0.6},
                            "2": {"class": "chair", "score": 0.6}}}
    result, records = rescore_scene(output, xyz, priors, ("book",))
    assert set(result["instances"]) == {"0", "2"}
    assert result["instances"]["0"]["score"] == 0.6
    assert result["instances"]["2"] == output["instances"]["2"]
    dropped = [r for r in records if r["dropped"]]
    assert [r["id"] for r in dropped] == [1]
    assert dropped[0]["new_score"] < LABEL_THRESHOLD
    assert result["point_labels"] == output["point_labels"]


def test_shuffle_never_keeps_the_true_pairing(tmp_path):
    for seed in range(5):
        table = PriorTable(_prior_file(tmp_path), ("book", "cup"), "shuffle", seed)
        assert all(key != value for key, value in table.pairing.items())


def test_agnostic_uses_one_pooled_prior(tmp_path):
    table = PriorTable(_prior_file(tmp_path), ("book", "cup"), "agnostic", 0)
    assert table.pooled_samples == 40
    book, cup = table.table["book"], table.table["cup"]
    assert np.allclose(book[0], cup[0]) and np.allclose(book[1], cup[1])
