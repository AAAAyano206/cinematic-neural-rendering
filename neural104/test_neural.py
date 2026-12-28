import unittest

import numpy as np
import torch

from fit import Field, angle_prior, encoded
from render import errors, splat


class NeuralAppearanceTests(unittest.TestCase):
    def test_angular_prior_skips_training_camera(self):
        samples = np.array([[0, 0, 0], [64, 64, 64], [192, 192, 192]], np.float32)
        train = {
            "track": np.zeros(3, dtype=int), "view": np.arange(3), "rgb": samples,
            "direction": np.eye(3, dtype=np.float32), "median": np.median(samples, axis=0)[None, :],
        }
        colors, nearest, angles = angle_prior(train, train, training=True)
        np.testing.assert_allclose(colors[0], [128, 128, 128])
        np.testing.assert_array_equal(nearest[0], samples[1])
        np.testing.assert_allclose(angles, 90)

    def test_geometry_features_and_component_cap(self):
        block = {"xyz": np.zeros((2, 3), np.float32), "part": np.array([0, 2]),
                 "direction": np.array([[1, 0, 0], [0, 0, 1]], np.float32), "track": np.arange(2)}
        geometry = np.array([[1, 0, 0], [0, 0, 0]], np.float32)
        features, caps = encoded(block, geometry, np.zeros(3, np.float32), 1, np.array([0, 32], np.float32))
        np.testing.assert_allclose(features[0, -7:], [1, 0, 0, 1, 0, 0, 1])
        np.testing.assert_allclose(features[1, -7:], np.zeros(7))
        np.testing.assert_allclose(caps[:, 0], [0.16, 0.045 / np.e], rtol=1e-6)
        field = Field(features.shape[1])
        with torch.no_grad():
            field.layers[-1].bias.fill_(8)
            colors, residual = field(torch.from_numpy(features), torch.full((2, 3), 0.5), torch.from_numpy(caps))
        self.assertTrue(torch.all(residual <= torch.from_numpy(caps)))
        self.assertTrue(torch.all(colors > 0.5))

    def test_splat_uses_nearer_sample_at_overlap(self):
        colors, mask = splat(np.array([[3.5, 3.5], [3.5, 3.5]]), np.array([1, 2]),
                             np.array([[220, 0, 0], [0, 220, 0]]), np.zeros(2), (8, 8), 1)
        np.testing.assert_array_equal(colors[3, 3], [0, 0, 220])
        self.assertEqual(mask[3, 3], 1)
        self.assertEqual(mask[0, 0], 0)

    def test_edge_score_ignores_uniform_color_offset(self):
        samples = np.array([[10, 20, 30], [20, 30, 40]], np.float32)
        mae, luma, pairs = errors(samples, {"offset": samples + 10}, np.array([[1.875, 1.875], [5.625, 1.875]]))
        self.assertEqual((mae["offset"], luma["offset"], pairs), (10, 0, 1))


if __name__ == "__main__":
    unittest.main()
