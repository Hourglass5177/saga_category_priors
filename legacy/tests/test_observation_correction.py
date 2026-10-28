import numpy as np
import pytest

from category_priors.observation_correction import (
    OBSERVATION_FEATURES,
    ObservationCorrectionModel,
    fuse_corrected_observations,
)


def observation(uid, positive, negative, t=0.8, f=0.2):
    return {
        "camera_uid": uid,
        "positive_mass": np.asarray(positive, dtype=float),
        "negative_mass": np.asarray(negative, dtype=float),
        "t": t,
        "f": f,
    }


def record(object_id, counts=(8, 2, 1, 9), category="bottle", feature=0.0):
    return {
        "object_id": object_id,
        "features": [feature, 1.0, 0.8, 0.0, 0.1, 0.9],
        "category": category,
        **dict(zip(("tp", "fn", "fp", "tn"), counts)),
    }


def test_no_evidence_and_uninformative_rates_preserve_existing_members():
    current = np.array([True, False, True])
    empty = fuse_corrected_observations([], current)
    np.testing.assert_array_equal(empty.members, current)
    assert empty.unknown.all() and not empty.confirmed_target.any()
    result = fuse_corrected_observations([
        observation("a", [0, 0, 0], [0, 0, 0]),
        observation("b", [10, 0, 0], [0, 10, 10], t=0.2, f=0.8),
        observation("c", [10, 0, 0], [0, 10, 10], t=0.5, f=0.5),
    ], current)
    np.testing.assert_array_equal(result.members, current)
    assert result.unknown.all()
    assert not result.valid_contribution.any() and not result.valid_view_count.any()


def test_duplicate_camera_is_rejected_even_if_first_observation_abstains():
    with pytest.raises(ValueError, match="duplicate camera_uid"):
        fuse_corrected_observations([
            observation("camera-1", [1], [0], t=0.2, f=0.8),
            observation("camera-1", [0], [1]),
        ], np.array([True]))


def test_neutral_symmetric_error_rates_recover_g2_contribution_decisions():
    positive = np.array([0.8, 0.9, 0.6, 0.1])
    negative = np.array([0.2, 1.4, 0.3, 0.9])
    result = fuse_corrected_observations([
        observation("a", positive * 0.4, negative * 0.4, t=0.75, f=0.25),
        observation("b", positive * 0.6, negative * 0.6, t=0.75, f=0.25),
    ], np.zeros(4, dtype=bool))
    expected = (positive >= 0.5) & (positive > negative)
    np.testing.assert_array_equal(result.members, expected)
    np.testing.assert_array_equal(result.confirmed_target, expected)
    np.testing.assert_allclose(result.score, (positive - negative) * np.log(3))
    np.testing.assert_allclose(result.valid_inside, positive)
    np.testing.assert_allclose(result.valid_contribution, positive + negative)
    np.testing.assert_array_equal(result.valid_view_count, [2, 2, 2, 2])


def test_ties_conflicts_and_small_positive_support_preserve_membership():
    current = np.array([True, True, True, False, False])
    result = fuse_corrected_observations([
        observation("a", [1, 1, 0.2, 0.8, 0], [1, 0, 0, 0, 1], t=0.8, f=0.2),
    ], current, conflict_mask=np.array([False, True, False, False, False]))
    np.testing.assert_array_equal(result.unknown, [True, True, True, False, False])
    np.testing.assert_array_equal(result.members, [True, True, True, True, False])
    np.testing.assert_array_equal(result.confirmed_target, [False, False, False, True, False])
    np.testing.assert_array_equal(result.negative, [False, False, False, False, True])
    np.testing.assert_array_equal(current, [True, True, True, False, False])


def test_per_gaussian_abstention_and_extreme_probabilities_remain_finite():
    result = fuse_corrected_observations([
        observation("a", [1, 1, 0], [0, 0, 1], t=[1, 0.1, 1], f=[0, 0.9, 0]),
    ], np.array([False, True, True]))
    assert np.isfinite(result.score).all()
    np.testing.assert_array_equal(result.members, [True, True, False])
    np.testing.assert_array_equal(result.unknown, [False, True, False])
    np.testing.assert_array_equal(result.valid_inside, [1, 0, 0])


@pytest.mark.parametrize("bad", [-1, np.nan])
def test_invalid_contributions_are_not_silently_counted(bad):
    with pytest.raises(ValueError, match="positive_mass"):
        fuse_corrected_observations(
            [observation("a", [bad], [1])], np.array([False]),
        )


@pytest.fixture
def sklearn_available():
    pytest.importorskip("sklearn")


def test_object_and_observation_balance_is_invariant_to_pixel_count(sklearn_available):
    data = [
        record("a", (9, 1, 2, 8), feature=0),
        record("a", (4, 6, 3, 7), feature=2),
        record("b", (1, 9, 8, 2), feature=10),
    ]
    model = ObservationCorrectionModel().fit(data)
    expanded = [
        {**row, **{key: row[key] * 1000 for key in ("tp", "fn", "fp", "tn")}}
        for row in data
    ]
    second = ObservationCorrectionModel().fit(expanded)
    # A's two observations jointly weigh one, just like B's single observation.
    np.testing.assert_allclose(model.scaler_.mean_[0], 5.5)
    assert model.training_weight_summary_["t"]["object_total_weights"] == {"a": 1, "b": 1}
    np.testing.assert_allclose(model.training_weight_summary_["t"]["positive_weight"], 0.75)
    np.testing.assert_allclose(model.training_weight_summary_["f"]["positive_weight"], 1.05)
    probe = np.array([data[0]["features"], data[2]["features"]])
    for name in ("t", "f"):
        np.testing.assert_allclose(model.predict(probe)[name], second.predict(probe)[name])
    assert model.training_weight_summary_["t"]["compressed_row_count"] == 6


def test_duplicate_observation_does_not_overweight_a_physical_object(sklearn_available):
    data = [record("a", feature=0), record("b", (1, 9, 8, 2), feature=3)]
    baseline = ObservationCorrectionModel().fit(data)
    repeated = ObservationCorrectionModel().fit([data[0]] * 30 + [data[1]])
    for name in ("t", "f"):
        np.testing.assert_allclose(
            baseline.predict(data[0]["features"])[name],
            repeated.predict(data[0]["features"])[name],
            atol=1e-8,
        )


def test_missing_and_unseen_categories_use_exact_generic_prediction(sklearn_available, tmp_path):
    data = [
        record("bottle-a", (9, 1, 1, 9), "bottle"),
        record("bottle-b", (8, 2, 1, 9), "bottle"),
        record("phone-a", (2, 8, 6, 4), "phone"),
        record("phone-b", (3, 7, 7, 3), "phone"),
    ]
    generic = ObservationCorrectionModel().fit(data)
    conditional = ObservationCorrectionModel(include_category=True).fit(data)
    features = dict(zip(OBSERVATION_FEATURES, data[0]["features"]))
    expected = generic.predict(features)
    assert conditional.predict(features) == expected
    assert conditional.predict(features, category="unseen") == expected
    assert conditional.predict(features, category="bottle")["used_category"]
    assert conditional.predict(features, category="bottle")["t"] > conditional.predict(
        features, category="phone",
    )["t"]
    path = tmp_path / "calibration.joblib"
    conditional.save(path)
    restored = ObservationCorrectionModel.load(path)
    assert restored.predict(features, category="bottle") == conditional.predict(
        features, category="bottle",
    )


def test_single_outcome_and_missing_truth_class_use_smoothed_fallback(sklearn_available):
    model = ObservationCorrectionModel(include_category=True).fit([
        record("a", (10, 0, 0, 0)),
        record("b", (20, 0, 0, 0)),
    ])
    predicted = model.predict([0, 1, 0.8, 0, 0.1, 0.9], category="bottle")
    assert predicted["t"] == pytest.approx(0.75)
    assert predicted["f"] == 0.5
    assert model.training_weight_summary_["f"]["compressed_row_count"] == 0
