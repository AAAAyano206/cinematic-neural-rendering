"""Offline checks for geometry and photometric ambiguity on controlled inputs."""

import unittest

import numpy as np

from capture_overlap import (
    additive_split, depth_nearest, lift_region, linear_luminance, match_rays,
    project, sample_luminance, unproject,
)


class CaptureOverlapTest(unittest.TestCase):
    def setUp(self):
        self.k = np.array([[100, 0, 24], [0, 100, 16], [0, 0, 1]], dtype=float)
        self.pose = np.eye(4)
        self.wh = (48, 32)
        self.depth = np.full((8, 12), 2, dtype=np.float32)
        self.xy = np.array([[20.5, 13.5], [28.5, 17.5]])
        self.points = unproject(self.xy, np.array([2.0, 2.0]), self.k, self.pose)

    def test_project_unproject(self):
        xy, z = project(self.points, self.k, self.pose)
        np.testing.assert_allclose(xy, self.xy)
        np.testing.assert_allclose(z, 2)

    def test_scaled_depth_sampling_and_bounds(self):
        depth = np.arange(6).reshape(2, 3)
        observed = depth_nearest(depth, np.array([[14, 4], [36, 28], [-1, 1], [48, 0],
                                                  [np.nan, 1]]), self.wh)
        np.testing.assert_allclose(observed, [0, 5, np.nan, np.nan, np.nan])

    def test_depth_edges_are_excluded_from_lift(self):
        depth = self.depth.copy()
        depth[:, :6] = 4
        xy, _ = lift_region(depth, [[0, 0], [47, 0], [47, 31], [0, 31]], self.k, self.pose,
                            self.wh, stride=1)
        self.assertGreater(len(xy), 0)
        self.assertTrue(np.all((xy[:, 0] < 20) | (xy[:, 0] > 28)))

    def test_translated_target_round_trip(self):
        target = np.eye(4)
        target[0, 3] = 0.2
        xy, ok, dz, error, angle = match_rays(self.points, self.xy, self.k, self.pose, self.depth,
                                               self.k, target, self.wh)
        self.assertTrue(ok.all())
        np.testing.assert_allclose(xy, self.xy - [10, 0])
        np.testing.assert_allclose(dz, 0)
        np.testing.assert_allclose(error, 0, atol=1e-10)
        self.assertTrue(np.all((angle > 5) & (angle < 6)))

    def test_false_depth_has_large_residual_and_roundtrip(self):
        target = np.eye(4)
        target[0, 3] = 0.2
        _, ok, dz, error, _ = match_rays(self.points, self.xy, self.k, self.pose, self.depth - 1,
                                        self.k, target, self.wh)
        self.assertTrue(ok.all())
        np.testing.assert_allclose(dz, 1)
        np.testing.assert_allclose(error, 10)

    def test_luminance_pixel_centers(self):
        bgr = np.array([[[0, 0, 0], [255, 255, 255], [0, 0, 255]]], dtype=np.uint8)
        luminance = linear_luminance(bgr)
        values = sample_luminance(luminance, np.array([[0.5, 0.5], [1.0, 0.5], [2.5, 0.5]]))
        np.testing.assert_allclose(values, [0, 0.5, 0.2126], atol=1e-6)
        self.assertEqual(len(sample_luminance(luminance, np.empty((0, 2)))), 0)

    def test_distinct_splits_match_observed_but_predict_different_fixed_gain(self):
        measured = np.array([0.02, 0.04, 0.10])
        fixed_a, residual_a = additive_split(measured, 0.2)
        fixed_b, residual_b = additive_split(measured, 0.8)
        self.assertTrue(np.all(residual_a >= 0) and np.all(residual_b >= 0))
        np.testing.assert_allclose(fixed_a + residual_a, measured)
        np.testing.assert_allclose(fixed_b + residual_b, measured)
        np.testing.assert_allclose((2 * fixed_b + residual_b) - (2 * fixed_a + residual_a), 0.012)

    def test_invalid_track_is_rejected(self):
        for bad_track in ([], [-0.01], [np.nan]):
            with self.subTest(bad_track=bad_track), self.assertRaises(ValueError):
                additive_split(bad_track, 0.2)


if __name__ == "__main__":
    unittest.main()
