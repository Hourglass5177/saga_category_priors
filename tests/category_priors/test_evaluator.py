from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import category_priors.evaluator as evaluator
from category_priors.evaluator import (
    GroundTruthScene,
    HISTORICAL_10_OVERLAPS,
    PredictedInstance,
    SCANNET_OFFICIAL_OVERLAPS,
    evaluate_instances,
)
from category_priors.taxonomy import load_taxonomy


def prediction(
    instance_id: int, class_id: int, score: float, indices: list[int], size: int = 8
) -> PredictedInstance:
    mask = np.zeros(size, dtype=bool)
    mask[indices] = True
    return PredictedInstance("scene", instance_id, class_id, score, mask)


def ground_truth() -> GroundTruthScene:
    return GroundTruthScene(
        "scene",
        semantic=np.asarray([0, 0, 0, 0, 0, 0, -1, 99]),
        instance=np.asarray([1, 1, 1, 2, 2, 2, -1, -1]),
    )


def test_perfect_predictions_have_unit_ap() -> None:
    result = evaluate_instances(
        [ground_truth()],
        [prediction(10, 0, 0.9, [0, 1, 2]), prediction(11, 0, 0.8, [3, 4, 5])],
        ["chair", "cup"],
        min_region_size=1,
    )
    assert result["aggregate"]["map_0.25"] == 1.0
    assert result["aggregate"]["map_0.50"] == 1.0
    assert result["aggregate"]["map_0.90"] == 1.0
    assert "map_0.95" not in result["aggregate"]
    assert result["aggregate"]["map_50_90"] == 1.0
    assert "map_50_95" not in result["aggregate"]
    assert result["per_class"]["chair"]["ap_0.50"] == 1.0
    assert result["per_class"]["chair"]["ap_0.90"] == 1.0
    assert "ap_0.95" not in result["per_class"]["chair"]
    assert result["per_class"]["chair"]["ap_50_90"] == 1.0
    assert result["evaluation_profile"] == "official_9"
    assert result["primary_metric"] == "map_50_90"


def test_protocol_constants_and_historical_profile_are_unambiguous() -> None:
    assert SCANNET_OFFICIAL_OVERLAPS == (
        0.50,
        0.55,
        0.60,
        0.65,
        0.70,
        0.75,
        0.80,
        0.85,
        0.90,
    )
    assert HISTORICAL_10_OVERLAPS == (*SCANNET_OFFICIAL_OVERLAPS, 0.95)

    result = evaluate_instances(
        [ground_truth()],
        [prediction(10, 0, 0.9, [0, 1, 2]), prediction(11, 0, 0.8, [3, 4, 5])],
        ["chair", "cup"],
        overlaps=HISTORICAL_10_OVERLAPS,
        min_region_size=1,
    )

    assert result["evaluation_profile"] == "historical_10"
    assert result["primary_metric"] == "historical_map_50_95"
    assert result["aggregate"]["historical_map_50_95"] == 1.0
    assert result["per_class"]["chair"]["historical_ap_50_95"] == 1.0


def test_official_matching_uses_strict_iou_comparison() -> None:
    merged = evaluate_instances(
        [ground_truth()],
        [prediction(10, 0, 0.9, [0, 1, 2, 3, 4, 5])],
        ["chair", "cup"],
        min_region_size=1,
    )
    assert merged["per_class"]["chair"]["ap_0.25"] == 0.5
    assert merged["per_class"]["chair"]["ap_0.50"] == 0.0
    assert merged["per_class"]["chair"]["ap_0.55"] == 0.0


def test_wrong_class_is_penalized_and_missing_class_is_undefined() -> None:
    wrong = evaluate_instances(
        [ground_truth()],
        [prediction(10, 1, 0.9, [0, 1, 2])],
        ["chair", "cup"],
        min_region_size=1,
    )
    assert wrong["per_class"]["chair"]["ap_0.50"] == 0.0
    assert wrong["per_class"]["cup"]["ap_0.50"] is None


def test_void_dominated_prediction_is_ignored() -> None:
    result = evaluate_instances(
        [ground_truth()],
        [
            prediction(9, 0, 0.99, [6, 7]),
            prediction(10, 0, 0.9, [0, 1, 2]),
            prediction(11, 0, 0.8, [3, 4, 5]),
        ],
        ["chair"],
        min_region_size=1,
    )
    assert result["per_class"]["chair"]["ap_0.50"] == 1.0


def test_void_fraction_equal_to_threshold_is_a_false_positive() -> None:
    scene = GroundTruthScene(
        "scene",
        semantic=np.asarray([0, 0, -1, -1, 1, 1]),
        instance=np.asarray([1, 1, -1, -1, 2, 2]),
    )
    result = evaluate_instances(
        [scene],
        [
            prediction(9, 0, 0.99, [2, 3, 4, 5], size=6),
            prediction(10, 0, 0.9, [0, 1], size=6),
        ],
        ["chair", "table"],
        min_region_size=1,
    )
    # This is the official ScanNet PR integration result for one high-score FP
    # followed by one TP.  Predictions are ignored only when void_fraction > IoU.
    assert result["per_class"]["chair"]["ap_0.50"] == 0.25


def test_small_ground_truth_overlap_is_ignored() -> None:
    scene = GroundTruthScene(
        "scene",
        semantic=np.asarray([0, 0, 0, 0, 0, 1]),
        instance=np.asarray([1, 1, 2, 2, 2, 3]),
    )
    result = evaluate_instances(
        [scene],
        [
            prediction(9, 0, 0.99, [0, 1, 5], size=6),
            prediction(10, 0, 0.9, [2, 3, 4], size=6),
        ],
        ["chair", "table"],
        min_region_size=3,
    )
    assert result["per_class"]["chair"]["gt_instances"] == 1
    assert result["per_class"]["chair"]["ap_0.50"] == 1.0


def test_duplicate_predictions_follow_official_score_assignment() -> None:
    scene = GroundTruthScene(
        "scene",
        semantic=np.asarray([0, 0, 0]),
        instance=np.asarray([1, 1, 1]),
    )
    result = evaluate_instances(
        [scene],
        [
            prediction(10, 0, 0.8, [0, 1, 2], size=3),
            prediction(11, 0, 0.9, [0, 1, 2], size=3),
        ],
        ["chair"],
        min_region_size=1,
    )
    # ScanNet assigns the larger score to the TP and the smaller to the duplicate
    # FP, so the duplicate is below the TP on the PR curve.
    assert result["per_class"]["chair"]["ap_0.50"] == 1.0


def test_prediction_smaller_than_min_region_size_is_skipped() -> None:
    scene = GroundTruthScene(
        "scene",
        semantic=np.asarray([0, 0, 0, 0]),
        instance=np.asarray([1, 1, 1, 1]),
    )
    result = evaluate_instances(
        [scene],
        [prediction(10, 0, 0.9, [0, 1], size=4)],
        ["chair"],
        min_region_size=3,
    )
    assert result["per_class"]["chair"]["ap_0.50"] == 0.0


def test_scene_adapter_projects_orphans_without_changing_declared_mask(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output_path = tmp_path / "output.json"
    output_path.write_text(
        json.dumps(
            {
                "point_labels": [4, 9, 4],
                "instances": {
                    "-1": {"class": "cabinet"},
                    "4": {"class": "chair"},
                },
            }
        ),
        encoding="utf-8",
    )
    gaussian_xyz = np.asarray(
        [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.2, 0.0, 0.0]],
        dtype=np.float64,
    )
    monkeypatch.setattr(evaluator, "load_ply_xyz", lambda _path: gaussian_xyz)

    predictions, diagnostics = evaluator.saga_scene_predictions(
        scene_id="scene",
        gt_coords=gaussian_xyz,
        output_json=output_path,
        gaussian_ply=tmp_path / "unused.ply",
        taxonomy=load_taxonomy(),
        metadata_json=None,
        transform=np.eye(4),
        require_scores=False,
    )

    assert len(predictions) == 1
    assert predictions[0].instance_id == 4
    assert predictions[0].mask.tolist() == [True, False, True]
    assert diagnostics["mapped_fraction"] == 1.0
    assert diagnostics["gt_nearest_declared_fraction"] == 2 / 3
    assert diagnostics["orphan_instance_count"] == 1.0
    assert diagnostics["orphan_gaussian_count"] == 1.0
    assert diagnostics["ignored_negative_metadata_count"] == 1.0


def test_scene_adapter_uses_output_as_the_score_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output_path = tmp_path / "output.json"
    output_path.write_text(
        json.dumps(
            {
                "point_labels": [0, 0],
                "instances": {"0": {"class": "chair", "score": 0.37}},
            }
        ),
        encoding="utf-8",
    )
    gaussian_xyz = np.asarray([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]])
    monkeypatch.setattr(evaluator, "load_ply_xyz", lambda _path: gaussian_xyz)

    predictions, _ = evaluator.saga_scene_predictions(
        scene_id="scene",
        gt_coords=gaussian_xyz,
        output_json=output_path,
        gaussian_ply=tmp_path / "unused.ply",
        taxonomy=load_taxonomy(),
        metadata_json=None,
        transform=np.eye(4),
        require_scores=True,
    )

    assert len(predictions) == 1
    assert predictions[0].score == 0.37


def test_legacy_metadata_is_only_an_exact_consistency_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output_path = tmp_path / "output.json"
    output_path.write_text(
        json.dumps(
            {
                "point_labels": [0],
                "instances": {"0": {"class": "chair", "score": 0.7}},
            }
        ),
        encoding="utf-8",
    )
    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_text(
        json.dumps({"instances": {"0": {"class": "chair", "score": 0.6}}}),
        encoding="utf-8",
    )
    gaussian_xyz = np.asarray([[0.0, 0.0, 0.0]])
    monkeypatch.setattr(evaluator, "load_ply_xyz", lambda _path: gaussian_xyz)

    with pytest.raises(ValueError, match="score mismatch"):
        evaluator.saga_scene_predictions(
            scene_id="scene",
            gt_coords=gaussian_xyz,
            output_json=output_path,
            gaussian_ply=tmp_path / "unused.ply",
            taxonomy=load_taxonomy(),
            metadata_json=metadata_path,
            transform=np.eye(4),
            require_scores=True,
        )


# --- size-range (COCO AP_small) rules -------------------------------------------------

def _size_scene() -> GroundTruthScene:
    """small book (0-9), large book (10-29, 10-12 clustered), large chair (30-39)."""
    rng = np.random.default_rng(0)
    coords = np.zeros((40, 3))
    coords[0:10] = rng.uniform(0.0, 0.05, size=(10, 3))
    coords[10:13] = np.array([1.0, 0.0, 0.0]) + rng.uniform(0.0, 0.02, size=(3, 3))
    coords[13:30] = np.array([1.0, 0.0, 0.0]) + rng.uniform(0.0, 1.5, size=(17, 3))
    coords[30:40] = np.array([4.0, 0.0, 0.0]) + rng.uniform(0.0, 1.5, size=(10, 3))
    semantic = np.array([0] * 30 + [1] * 10)
    instance = np.array([1] * 10 + [2] * 20 + [3] * 10)
    return GroundTruthScene("scene", semantic, instance, coords=coords)


def _book(instance_id: int, score: float, indices) -> PredictedInstance:
    mask = np.zeros(40, dtype=bool)
    mask[list(indices)] = True
    return PredictedInstance("scene", instance_id, 0, score, mask)


SMALL = (0.0, 0.886095877588466)


def _ap50(predictions, size_range=SMALL) -> float:
    result = evaluate_instances([_size_scene()], predictions, ["book", "chair"],
                                min_region_size=1, size_range=size_range)
    return result["per_class"]["book"]["ap_0.50"]


def test_size_range_counts_small_junk_on_large_object_as_false_positive() -> None:
    exact = _book(1, 0.9, range(0, 10))
    junk = _book(2, 0.95, range(10, 13))  # small cluster inside the large book, IoU 0.15
    assert _ap50([exact]) == 1.0
    assert _ap50([exact, junk]) < 1.0


def test_size_range_ignores_prediction_matching_out_of_range_gt() -> None:
    exact = _book(1, 0.9, range(0, 10))
    large_match = _book(2, 0.99, range(10, 30))
    assert _ap50([exact, large_match]) == 1.0


def test_size_range_ignores_unmatched_out_of_range_prediction() -> None:
    exact = _book(1, 0.9, range(0, 10))
    large_wrong = _book(2, 0.99, range(30, 40))  # big "book" on the chair
    assert _ap50([exact, large_wrong]) == 1.0
    assert _ap50([exact, large_wrong], size_range=None) < 1.0


def test_size_range_counts_only_in_range_gt() -> None:
    result = evaluate_instances([_size_scene()], [_book(1, 0.9, range(0, 10))],
                                ["book", "chair"], min_region_size=1, size_range=SMALL)
    assert result["per_class"]["book"]["gt_instances"] == 1
    assert result["per_class"]["chair"]["gt_instances"] == 0
    assert result["size_range_m"] == list(SMALL)


def test_size_range_requires_coordinates() -> None:
    scene = GroundTruthScene("scene", np.zeros(4, dtype=np.int64), np.ones(4, dtype=np.int64))
    with pytest.raises(ValueError, match="coords"):
        evaluate_instances([scene], [], ["book"], min_region_size=1, size_range=SMALL)


def test_point_metrics_report_leakage_and_instance_precision() -> None:
    from category_priors.evaluator import point_metrics

    # covers the small book plus 2 points of the large book, so it spans > 0.886 m
    leaky = _book(1, 0.9, list(range(0, 10)) + [13, 14])
    junk = _book(2, 0.95, range(10, 13))  # small cluster, IoU 0.15 with the large book
    result = point_metrics([_size_scene()], [leaky, junk], ["book", "chair"], SMALL,
                           min_region_size=1)
    assert result["gt_instances"] == 1
    assert result["point_recall"] == 1.0
    assert abs(result["point_precision"] - 10 / 12) < 1e-9
    assert result["predictions_in_range"] == 1
    assert result["instance_precision"]["0.25"] == 0.0
