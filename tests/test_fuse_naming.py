"""Unit tests for the naming fusion helpers (no PLY, no GPU)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.fuse_naming import fuse_instance, select_scores, softmax_prob  # noqa: E402


def test_softmax_prob_sums_to_one():
    probabilities = softmax_prob(np.asarray([1.0, 2.0, 3.0]))
    assert abs(float(probabilities.sum()) - 1.0) < 1e-9
    assert np.all(probabilities > 0.0)


def test_weight_one_uses_clip_argmax_and_a_real_probability():
    name, score = fuse_instance(
        ["cup", "book", "lamp"],
        np.asarray([0.1, 0.9, 0.2]),
        np.asarray([5.0, 0.0, 0.0]),
        1.0,
    )
    assert name == "book"
    assert 0.0 < score < 1.0


def test_weight_zero_uses_geometry_argmax():
    name, _ = fuse_instance(
        ["cup", "book", "lamp"],
        np.asarray([0.1, 0.9, 0.2]),
        np.asarray([5.0, 0.0, 0.0]),
        0.0,
    )
    assert name == "cup"


def test_fuse_instance_rejects_length_mismatch():
    try:
        fuse_instance(["cup"], np.asarray([0.1, 0.2]), np.asarray([0.3]), 0.5)
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_select_scores_aligns_by_class_name():
    row = {"scene": "s", "instance": 1,
           "classes": ["lamp", "cup", "book"], "scores": [0.2, 0.7, 0.1]}
    names, scores = select_scores(row, {"cup", "book"})
    assert names == ["cup", "book"]
    assert np.allclose(scores, [0.7, 0.1])


def test_select_scores_rejects_length_mismatch():
    try:
        select_scores({"classes": ["cup", "book"], "scores": [0.7]}, {"cup"})
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_select_scores_returns_none_without_scores():
    assert select_scores({"classes": ["cup"], "scores": None}, {"cup"}) is None
    assert select_scores({"classes": [], "scores": []}, {"cup"}) is None


if __name__ == "__main__":
    for function in list(globals().values()):
        if callable(function) and getattr(function, "__name__", "").startswith("test_"):
            function()
    print("test_fuse_naming: OK")
