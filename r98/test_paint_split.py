"""Deterministic tests with known linear RGB, normals, and illumination."""

import unittest

import numpy as np

from paint_split import fit_split, lobe_features, reflect, sphere_directions


class PaintSplitTests(unittest.TestCase):
    def test_reflection_obeys_geometry(self):
        reflection, cosine = reflect([[0, 0, 1], [1, 0, 0]], [[3, 0, 4], [2, 2, 0]])
        np.testing.assert_allclose(reflection, [[-0.6, 0, 0.8], [2**-0.5, -2**-0.5, 0]])
        np.testing.assert_allclose(cosine, [0.8, 2**-0.5])

    def test_constant_field_obeys_fresnel_independent_of_lobe_orientation(self):
        directions = [[1, 0, 0], [0, -2, 0], [0, 0, 1]]
        cosines = np.array([1, 0.5, 0])
        expected = 0.04 + 0.96 * (1 - cosines)**5
        anchors = sphere_directions()
        features = lobe_features(directions, cosines, anchors)
        self.assertTrue((features >= 0).all())
        np.testing.assert_allclose(features.sum(axis=1), expected)

    def test_recovers_known_shared_lobes_and_fixed_color(self):
        tracks = np.repeat([0, 1, 3], 4)
        features = np.tile([[0, 0], [0.1, 0], [0, 0.2], [0.1, 0.2]], (3, 1))
        fixed = np.array([[0.1, 0.11, 0.08], [0.3, 0.0, 0.2], [0, 0, 0], [0.4, 0.1, 0.12]])
        field = np.array([[0.2, 0.0, 0.2], [0.0, 0.6, 0.45]])
        rgb = fixed[tracks] + features @ field
        seen = np.arange(len(tracks)) % 4 != 3
        result = fit_split(tracks[seen], rgb[seen], features[seen], np.ones(seen.sum()),
                           len(fixed), ridge=1e-10)
        observed_fixed, observed_specular = result.components(tracks[~seen], features[~seen])
        np.testing.assert_allclose(result.fixed, fixed, atol=2e-6)
        np.testing.assert_allclose(result.field, field, atol=2e-6)
        np.testing.assert_allclose(observed_fixed + observed_specular, rgb[~seen], atol=2e-6)
        np.testing.assert_array_equal(result.supported, [True, True, False, True])
        with self.assertRaises(ValueError):
            result.components(np.array([2]), np.zeros((1, 2)))

    def test_nonnegative_fixed_constraint_reoptimizes_field(self):
        tracks = np.array([0, 0, 1, 1])
        features = np.array([[0.0], [1.0], [1.0], [1.0]])
        rgb = np.repeat([[0.0], [1.0], [0.2], [0.2]], 3, axis=1)
        # Above a field of 0.2 the second track's fixed term is zero.
        # The first track's fixed term is (1 - field) / 2, so the
        # profiled objective is 0.5 * (1 - field)^2 + 2 * (field - 0.2)^2.
        result = fit_split(tracks, rgb, features, np.ones(4), 2, ridge=1e-10)
        np.testing.assert_allclose(result.field, 0.36, atol=2e-7)
        np.testing.assert_allclose(result.fixed, np.repeat([[0.32], [0.0]], 3, axis=1))

    def test_invalid_observations_are_rejected(self):
        with self.assertRaises(ValueError):
            fit_split(np.array([0]), np.zeros((1, 3)), np.ones((1, 1)), [-1], 1)
        with self.assertRaises(ValueError):
            reflect([[0, 0, 0]], [[0, 1, 0]])

if __name__ == "__main__":
    unittest.main()
