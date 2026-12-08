import json

import numpy as np

from category_priors.size_prior import (LABEL_THRESHOLD, PriorTable, gate_branch_cluster,
                                        rescore_scene)
from tools import prior_rescore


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


def test_gate_keeps_book_sized_cluster_and_drops_room_sized_one(tmp_path):
    priors = PriorTable(_prior_file(tmp_path), ("book", "cup"), "prior", 0)
    keep = gate_branch_cluster(priors, "book", _box([0, 0, 0], [0.3, 0.2, 0.05]),
                               classes=("book", "cup"))
    drop = gate_branch_cluster(priors, "Book ", _box([0, 0, 0], [2.0, 1.5, 1.0]),
                               classes=("book", "cup"))
    assert keep["weight"] == 1.0 and not keep["dropped"]
    assert drop["dropped"] and drop["weight"] < LABEL_THRESHOLD
    assert drop["class"] == "book" and drop["support"] == 400


def test_gate_ignores_classes_outside_the_prior_set_or_without_prior(tmp_path):
    priors = PriorTable(_prior_file(tmp_path), ("book",), "prior", 0)
    huge = _box([0, 0, 0], [3.0, 3.0, 3.0])
    assert gate_branch_cluster(priors, "cup", huge, classes=("book",)) is None
    assert gate_branch_cluster(priors, "remote", huge, classes=("book", "remote")) is None
    assert gate_branch_cluster(None, "book", huge, classes=("book",)) is None


def test_gate_only_drops_what_export_rescoring_would_drop_for_any_vote(tmp_path):
    """w < threshold  =>  score * w < threshold for every score <= 1."""
    priors = PriorTable(_prior_file(tmp_path), ("book",), "prior", 0)
    for scale in (0.5, 1.0, 1.5, 2.0, 3.0, 5.0):
        xyz = _box([0, 0, 0], np.array([0.3, 0.2, 0.05]) * scale, seed=int(scale * 10))
        record = gate_branch_cluster(priors, "book", xyz, classes=("book",))
        output = {"point_labels": [0] * len(xyz),
                  "instances": {"0": {"class": "book", "score": 1.0}}}
        _, records = rescore_scene(output, xyz, priors, ("book",))
        if record["dropped"]:
            assert records[0]["dropped"]
        assert records[0]["weight"] == record["weight"]


def test_shuffled_prior_changes_the_gate_decision(tmp_path):
    xyz = _box([0, 0, 0], [0.3, 0.2, 0.05])
    right = PriorTable(_prior_file(tmp_path), ("book",), "prior", 0)
    wrong = PriorTable(_prior_file(tmp_path), ("book",), "shuffle", 0)
    assert not gate_branch_cluster(right, "book", xyz, classes=("book",))["dropped"]
    assert gate_branch_cluster(wrong, "book", xyz, classes=("book",))["weight"] < 1.0


def test_offline_tool_reexports_the_same_functions():
    assert prior_rescore.rescore_scene is rescore_scene
    assert prior_rescore.PriorTable is PriorTable


def test_label_threshold_is_respected(tmp_path):
    priors = PriorTable(_prior_file(tmp_path), ("book",), "prior", 0)
    xyz = _box([0, 0, 0], [0.6, 0.4, 0.1])
    record = gate_branch_cluster(priors, "book", xyz, classes=("book",))
    strict = gate_branch_cluster(priors, "book", xyz, classes=("book",),
                                 label_threshold=record["weight"] + 1e-6)
    lax = gate_branch_cluster(priors, "book", xyz, classes=("book",),
                              label_threshold=record["weight"] - 1e-6)
    assert strict["dropped"] and not lax["dropped"]


def test_range_gate_reads_handwritten_table_and_canonical_names(tmp_path):
    """dimensions_m tables (no covariance) work with the range gate; names may be canonical."""
    path = tmp_path / "common.json"
    path.write_text(json.dumps({"dimensions_m": {"book": [0.24, 0.17, 0.03],
                                                 "socket": [0.08, 0.08, 0.03]}}))
    priors = PriorTable(path, ("book", "socket"), "prior", 0, gate="range", tau=2.0)
    assert priors.missing == []
    inside = gate_branch_cluster(priors, "socket", _box([0, 0, 0], [0.12, 0.07, 0.04]),
                                 classes=("socket",))
    outside = gate_branch_cluster(priors, "socket", _box([0, 0, 0], [0.5, 0.3, 0.04]),
                                  classes=("socket",))
    assert inside["weight"] == 1.0 and not inside["dropped"]
    assert outside["weight"] == 0.0 and outside["dropped"]
    try:
        PriorTable(path, ("book",), "prior", 0, gate="chi2")
    except ValueError:
        pass
    else:
        raise AssertionError("chi2 gate must refuse a table without covariances")


def test_range_tau_widens_acceptance(tmp_path):
    priors_tight = PriorTable(_prior_file(tmp_path), ("book",), "prior", 0, gate="range", tau=1.5)
    priors_loose = PriorTable(_prior_file(tmp_path), ("book",), "prior", 0, gate="range", tau=3.0)
    xyz = _box([0, 0, 0], np.array([0.3, 0.2, 0.05]) * 2.2)
    assert gate_branch_cluster(priors_tight, "book", xyz, classes=("book",))["dropped"]
    assert not gate_branch_cluster(priors_loose, "book", xyz, classes=("book",))["dropped"]
