"""Checks for the long-tail ground-truth filter and the void-aware AP.

The behaviour that matters is negative: excluding an instance must not turn the
predictions that land on it into false positives, and an empty tail must not be
reported as AP 0.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from category_priors.evaluator import (GroundTruthScene, PredictedInstance,
                                       evaluate_instances)  # noqa: E402
from tools.make_tail_gt import instance_support, select_instances  # noqa: E402


def synthetic_scene(keep_vertices: int = 400, void_vertices: int = 400):
    """Two instances in one scene; the second one is the one we later exclude."""
    total = keep_vertices + void_vertices
    semantic = np.zeros(total, dtype=np.int64)
    instance = np.zeros(total, dtype=np.int64)
    instance[keep_vertices:] = 7
    return GroundTruthScene("scene", semantic, instance)


def filtered_scene(keep_vertices: int = 400, void_vertices: int = 400):
    """The same scene after ``make_tail_gt`` voided the excluded instance."""
    scene = synthetic_scene(keep_vertices, void_vertices)
    semantic = scene.semantic.copy()
    instance = scene.instance.copy()
    excluded = instance == 7
    semantic[excluded] = -1
    instance[excluded] = -1
    return GroundTruthScene("scene", semantic, instance)


def prediction(scene_id: str, instance_id: int, class_id: int, score: float, labels):
    mask = np.zeros(len(labels), dtype=bool)
    mask[labels == instance_id] = True
    return PredictedInstance(scene_id, instance_id, class_id, score, mask)


def test_instance_support_counts_mapped_gaussians():
    coords = np.array([[0.0, 0, 0], [1.0, 0, 0]], dtype=np.float64)
    instance = np.array([1, 2], dtype=np.int64)
    xyz = np.array([[0.01, 0, 0], [0.02, 0, 0], [1.01, 0, 0]], dtype=np.float64)
    counts = instance_support(coords, instance, xyz, radius=0.05)
    assert counts[1] == 2
    assert counts[2] == 1


def test_support_mode_keeps_only_small_instances():
    semantic = np.array([0, 0, 1, 1], dtype=np.int64)
    instance = np.array([1, 1, 2, 2], dtype=np.int64)
    counts = {1: 900, 2: 50}
    keep = select_instances("support", counts, semantic, instance, 1500, set())
    assert keep == {1, 2}

    counts = {1: 4000, 2: 50}
    keep = select_instances("support", counts, semantic, instance, 1500, set())
    assert keep == {2}, "large instances must be excluded, zero-support ones too"


def test_instance_without_gaussians_is_not_scored():
    semantic = np.array([0, 0], dtype=np.int64)
    instance = np.array([1, 1], dtype=np.int64)
    keep = select_instances("support", {1: 0}, semantic, instance, 1500, set())
    assert keep == set()


def test_class_mode_uses_semantic_labels():
    semantic = np.array([0, 0, 3, 3], dtype=np.int64)
    instance = np.array([1, 1, 2, 2], dtype=np.int64)
    keep = select_instances("class", {1: 5000, 2: 5000}, semantic, instance, 1500, {3})
    assert keep == {2}


def test_predictions_on_void_are_not_false_positives():
    full_scene = synthetic_scene()
    tail_scene = filtered_scene()
    labels = full_scene.instance
    class_names = ["thing"]
    kept = prediction("scene", 1, 0, 0.9, labels)          # matches the kept instance
    on_void = prediction("scene", 7, 0, 0.8, labels)       # sits entirely on the excluded one

    # the excluded instance still counts in the unfiltered run, so the same prediction
    # cannot score higher there
    untrimmed = evaluate_instances([full_scene], [kept], class_names, min_region_size=100)
    trimmed = evaluate_instances([tail_scene], [kept], class_names, min_region_size=100)
    noisy = evaluate_instances([tail_scene], [kept, on_void], class_names, min_region_size=100)
    assert untrimmed["aggregate"]["map_0.50"] < trimmed["aggregate"]["map_0.50"], \
        (untrimmed["aggregate"]["map_0.50"], trimmed["aggregate"]["map_0.50"])
    # a prediction that lands on the voided region must be ignored, not counted as FP
    assert noisy["aggregate"]["map_0.50"] == trimmed["aggregate"]["map_0.50"], \
        (noisy["aggregate"]["map_0.50"], trimmed["aggregate"]["map_0.50"])


def test_all_void_returns_none():
    scene = GroundTruthScene("scene", np.full(500, -1), np.full(500, -1))
    result = evaluate_instances([scene], [], ["thing"], min_region_size=100)
    assert result["aggregate"]["map_0.50"] is None


def test_bootstrap_is_reproducible():
    from tools.tail_ap import bootstrap

    scene = synthetic_scene()
    labels = scene.instance
    predictions = [prediction("scene", 1, 0, 0.9, labels)]
    first = bootstrap([scene], predictions, ["thing"], (0.5,), 100, rounds=5, seed=3)
    second = bootstrap([scene], predictions, ["thing"], (0.5,), 100, rounds=5, seed=3)
    assert first == second
    assert first["low"] <= first["high"]


def main() -> int:
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"ok {test.__name__}")
    print(f"{len(tests)} checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
