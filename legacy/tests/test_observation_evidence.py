from types import SimpleNamespace
import importlib.util
import unittest
from unittest.mock import patch

import numpy as np

from category_priors.observation_evidence import (
    actual_observed_domain, coverage_counts, coverage_foreground,
)
from category_priors.shared_object_explanation import PartEvidence


class ObservationEvidenceTests(unittest.TestCase):
    def test_actual_crop_recovers_domain_from_legacy_full_image(self):
        arrays = dict(sam=np.zeros((8, 10), bool), observed_pixels=np.ones((8, 10), bool))
        actual = dict(crop=dict(image_shape=[8, 10], left=-2, top=3, width=7, height=8))
        domain = actual_observed_domain(arrays, actual)
        expected = np.zeros((8, 10), bool)
        expected[3:, :5] = True
        np.testing.assert_array_equal(domain, expected)
        # A filtered old known domain does not shrink the actual RGB crop.
        arrays["observed_pixels"][:] = False
        np.testing.assert_array_equal(actual_observed_domain(arrays, actual), expected)

    def test_explicit_actual_pixels_take_priority_and_are_not_mutated(self):
        actual = np.eye(7, dtype=bool)
        arrays = dict(sam=np.ones((7, 7), bool), actual_observed_pixels=actual)
        domain = actual_observed_domain(arrays, dict(crop=dict(left=0, top=0, width=7, height=7)))
        np.testing.assert_array_equal(domain, actual)
        domain[:] = False
        self.assertEqual(int(actual.sum()), 7)

    def test_neither_alpha_nor_hard_ids_define_an_observed_image_domain(self):
        with self.assertRaises(ValueError):
            actual_observed_domain(dict(sam=np.ones((7, 7), bool), hard_ids=[1], alpha_ids=[2]))

    def test_coverage_keeps_multiple_contributors_but_excludes_unknown_and_low_opacity(self):
        shape = (11, 11)
        ids = np.arange(np.prod(shape)).reshape(shape)
        maximum, opacity = np.full(shape, .2), np.full(shape, .8)
        mask = np.ones(shape, bool)
        opacity[4, 4] = .4
        hidden_id = ids[5, 5]
        coverage = coverage_foreground(mask, mask, ids, maximum, opacity, [hidden_id])
        expected = np.zeros(shape, bool)
        expected[2:-2, 2:-2] = True
        expected[4, 4] = expected[5, 5] = False
        np.testing.assert_array_equal(coverage, expected)
        self.assertFalse((maximum >= .5 * opacity)[coverage].any())
        counts = coverage_counts(coverage, ids, ids.size)
        self.assertEqual(int(counts.sum()), 47)
        self.assertEqual(int(counts[hidden_id]), 0)

    def test_missing_changes_without_changing_the_background_denominator(self):
        evidence = PartEvidence.__new__(PartEvidence)
        evidence.views = evidence.generation_views = ["view"]
        evidence.positive_counts = {"view": np.array([4, 0, 0, 0])}
        evidence.negative_counts = {"view": np.array([0, 0, 2, 0])}
        evidence.positive_totals = {"view": 4}
        evidence.coverage_counts = {"view": np.array([4, 6, 0, 0])}
        evidence.coverage_totals = {"view": 10}
        small = evidence.observation_loss(np.array([0, 2]))
        whole = evidence.observation_loss(np.array([0, 1, 2]))
        self.assertAlmostEqual(small["missing"], .6)
        self.assertAlmostEqual(whole["missing"], 0.)
        self.assertAlmostEqual(small["background"], 2 / 6)
        self.assertAlmostEqual(whole["background"], 2 / 6)
        self.assertEqual(small["per_view"][0]["fn"], 0.)
        self.assertEqual(small["per_view"][0]["coverage_fn"], 6.)
        restricted = evidence.observation_loss(np.array([0, 1, 2]), region=np.array([0, 2]))
        self.assertAlmostEqual(restricted["missing"], 0.)
        self.assertAlmostEqual(restricted["background"], 2 / 6)

    def test_new_coverage_does_not_silently_change_legacy_view_eligibility(self):
        evidence = PartEvidence.__new__(PartEvidence)
        evidence.views = evidence.generation_views = ["a", "b"]
        evidence.positive_counts = {"a": np.array([1, 0]), "b": np.array([0, 0])}
        evidence.negative_counts = {"a": np.array([0, 1]), "b": np.array([0, 0])}
        evidence.positive_totals = {"a": 1, "b": 0}
        evidence.coverage_counts = {"a": np.array([1, 4]), "b": np.array([3, 8])}
        evidence.coverage_totals = {"a": 5, "b": 11}
        result = evidence.observation_loss(np.array([0, 1]))
        self.assertAlmostEqual(result["background"], .5)
        self.assertEqual(len(result["per_view"]), 1)

    @unittest.skipUnless(importlib.util.find_spec("scipy"), "constructor uses the existing scipy dependency")
    def test_production_constructor_preserves_strong_evidence_and_shape_domain(self):
        shape = (17, 17)
        ids = np.arange(np.prod(shape)).reshape(shape)
        mask = np.zeros(shape, bool)
        mask[5:12, 5:12] = True
        maximum, opacity = np.full(shape, .2), np.full(shape, .8)
        maximum[8, 8] = maximum[8, 2] = .6
        reliable = maximum >= .5 * opacity
        unknown = np.array([ids[8, 9]])
        arrays = dict(sam=mask, observed_pixels=np.ones(shape, bool), alpha_ids=np.array([], int))
        row = dict(camera_uid="view", actual_input=dict(point_image=[8, 8]), semantics={})
        cropped = dict(row, actual_input=dict(
            point_image=[8, 8], crop=dict(left=6, top=6, width=5, height=5)))
        data = dict(ids=ids, maximum=maximum, opacity=opacity,
                    positive=np.ones(shape, bool), reliable=reliable)
        runtime = SimpleNamespace(
            assets=SimpleNamespace(xyz_scene=np.zeros((ids.size, 3)), scale_m_per_unit=1.),
            scale_priors={}, plan=dict(classes32=["cup"]), cameras={"view": object()},
            observation=lambda path: (cropped if path == "a-cropped" else row, arrays, None),
            data=lambda _: data,
            occlusion_unknown=lambda _: unknown, pairs=lambda *_: [],
        )
        with patch("category_priors.regional_evidence_runtime.cached_region_semantics", return_value={}):
            evidence = PartEvidence(runtime, ["a-cropped", "b-full"])
        self.assertEqual(len(evidence.observations), 1)
        self.assertEqual(evidence.observations[0]["anchors"], {ids[8, 8]})
        self.assertEqual(evidence.observations[0]["positive_ids"].tolist(), [ids[8, 8]])
        self.assertEqual(evidence.observations[0]["negative_set"], {ids[8, 2]})
        self.assertEqual(int(evidence.positive_counts["view"].sum()), 1)
        self.assertEqual(int(evidence.negative_counts["view"].sum()), 1)
        self.assertEqual(int(evidence.domains["view"][0].sum()), 1)
        self.assertEqual(int(evidence.domains["view"][1].sum()), 1)
        self.assertEqual(int(evidence.coverage_counts["view"].sum()), 8)


if __name__ == "__main__":
    unittest.main()
