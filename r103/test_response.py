"""Offline checks using analytic inputs, without any photographs."""

import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from paint_response import AZIMUTH_BINS, ELEVATION_BINS, build_probe, fit_response, reflect
from run import frame_split, paired_changes, turn_half


class PaintResponseTests(unittest.TestCase):
    def test_mirror_and_half_turn(self):
        view = np.array([[0.6, 0, 0.8]])
        reflected, cosine = reflect(np.array([[0, 0, 1]]), view)
        assert_allclose(reflected, [[-0.6, 0, 0.8]])
        assert_allclose(cosine, [0.8])
        assert_allclose(turn_half(reflected, np.array([0, 1, 0])), [[0.6, 0, -0.8]])

    def test_probe_excludes_single_camera_bins(self):
        samples = np.full((3, AZIMUTH_BINS * ELEVATION_BINS, 3), np.nan)
        samples[:2, 12] = 0.25
        samples[2, 20] = 1
        probe = build_probe(samples, np.eye(3))
        self.assertEqual(probe.observed.sum(), 1)
        self.assertAlmostEqual(probe.mean_luma, 0.25)
        features, weight = probe.sample(probe.vectors[[12, 20]], np.ones(2), 24)
        assert_allclose(features, 0.04)
        self.assertTrue(np.all((0 < weight) & (weight < 1)))

    def test_uniform_probe_has_full_support(self):
        samples = np.full((2, AZIMUTH_BINS * ELEVATION_BINS, 3), 0.1)
        probe = build_probe(samples, np.eye(3))
        features, weight = probe.sample(np.eye(3), np.ones(3), 12)
        assert_allclose(features, 0.04)
        assert_allclose(weight, 1)

    def test_response_recovers_gain_and_three_channel_fixed_term(self):
        ids = np.repeat([0, 1], 3)
        feature = np.arange(18, dtype=float).reshape(6, 3) / 100
        base = np.array([[0.08, 0.02, 0.18], [0.6, 0.3, 0.4]])
        measured = base[ids] + 0.85 * feature
        result = fit_response(ids, measured, feature, np.ones(6), 2)
        self.assertAlmostEqual(result.gain, 0.85)
        assert_allclose(result.base, base)
        self.assertLess(result.train_mse, 1e-20)

    def test_nonnegative_fixed_term_handles_brightness_constraint(self):
        ids = np.zeros(3, dtype=int)
        feature = np.repeat(np.array([[0.1], [0.2], [0.3]]), 3, axis=1)
        result = fit_response(ids, feature - 0.05, feature, np.ones(3), 1)
        assert_allclose(result.base, 0)
        self.assertAlmostEqual(result.gain, 1 - 0.05 * np.sum(feature) / np.sum(feature**2))

    def test_inverse_feature_cannot_create_negative_gain(self):
        ids = np.zeros(3, dtype=int)
        feature = np.repeat(np.array([[0.1], [0.2], [0.3]]), 3, axis=1)
        result = fit_response(ids, feature[::-1], feature, np.ones(3), 1)
        self.assertEqual(result.gain, 0.0)

    def test_frame_holdout_blocks_all_held_camera_rows(self):
        observations = {"camera": np.repeat([6, 7, 8, 46, 47, 48], 32),
                        "tracks": np.tile(np.arange(32), 6)}
        train, score = frame_split(observations, 0, 45, 32)
        assert_array_equal(np.unique(observations["camera"][train]), [46, 47, 48])
        assert_array_equal(np.unique(observations["camera"][score]), [6, 7, 8])
        self.assertFalse(np.any(train & score))

    def test_paired_score_cancels_fixed_term(self):
        direction = np.array([[1, 0, 0], [0, 1, 0]])
        truth = np.array([[0.2, 0.2, 0.2], [0.4, 0.4, 0.4]])
        pairs = paired_changes(np.zeros(2, dtype=int), direction, truth,
                               {"correct_diff": truth + 0.3, "const": np.full((2, 3), 0.4)})
        self.assertEqual(pairs["pairs"], 1)
        self.assertAlmostEqual(pairs["luma_diff_mae_linear"]["correct_diff"], 0.0)
        self.assertAlmostEqual(pairs["luma_diff_mae_linear"]["const"], 0.2)


if __name__ == "__main__":
    unittest.main()
