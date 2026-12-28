import importlib.util
from pathlib import Path
import unittest

import numpy as np


spec = importlib.util.spec_from_file_location("sweep_audit", Path(__file__).with_name("sweep-audit.py"))
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class SweepAuditTest(unittest.TestCase):
    def test_exact_stokes_and_wrap(self):
        expected_dolp = np.array([0.15, 0.72])
        expected_aolp = np.array([178.0, 2.0])
        mean = np.array([100.0, 50.0])
        phase = np.deg2rad(2 * expected_aolp)
        coefficients = np.stack((mean, mean * expected_dolp * np.cos(phase),
                                 mean * expected_dolp * np.sin(phase)))
        for angles in audit.SUBSETS.values():
            model = audit.fit_harmonic(angles, audit.analyzer_design(angles) @ coefficients)
            degree, angle = audit.polarization(model)
            np.testing.assert_allclose(degree, expected_dolp)
            np.testing.assert_allclose(angle, expected_aolp)
        self.assertEqual(audit.axial_error_degrees(178.0, 2.0), 4.0)

    def test_rank_deficient_angles_rejected(self):
        with self.assertRaisesRegex(ValueError, "three coefficients"):
            audit.fit_harmonic([0, 90, 180], [100, 70, 100])

    def test_holdout_does_not_intersect_any_fit(self):
        for count, angles in audit.SUBSETS.items():
            self.assertEqual(len(angles), count)
            self.assertEqual(np.intersect1d(angles, audit.HOLDOUT).size, 0)
        self.assertEqual(len(audit.HOLDOUT), 36)
        for offset in audit.FOUR_ANGLE_OFFSETS:
            self.assertLess(np.max(audit.SUBSETS[4] + offset), 180)
            self.assertEqual(np.intersect1d(audit.SUBSETS[4] + offset, audit.HOLDOUT).size, 0)

    def test_holdout_influences_error_only(self):
        samples = audit.analyzer_design(audit.ANGLES) @ np.array([[90.0], [20.0], [12.0]])
        error_free = audit.report_region(samples)
        samples[audit.HOLDOUT] += 7.0
        perturbed = audit.report_region(samples)
        self.assertEqual(perturbed["reference_dolp"], error_free["reference_dolp"])
        self.assertEqual(perturbed["models"]["4"]["holdout_rmse_dn"]["p50"], 7.0)
        self.assertEqual(perturbed["models"]["144"]["holdout_rmse_dn"]["p50"], 7.0)

    def test_range_and_low_modulation(self):
        samples = np.full((180, 5), 80, dtype=np.uint8)
        samples[0, :] = [7, 251, 8, 250, 80]
        result = audit.report_region(samples)
        self.assertEqual(result["accepted_sites"], 3)
        self.assertEqual(result["dark_rejected"], 1)
        self.assertEqual(result["bright_rejected"], 1)
        self.assertEqual(result["aolp_supported_sites"], 0)
        self.assertIsNone(result["models"]["4"]["aolp_axial_difference_deg"])

    def test_green_parity_keeps_absolute_crop_origin(self):
        np.testing.assert_array_equal(audit.gray_sites((1, 0, 4, 2), (3, 4)),
                                      [[True, False, True], [False, True, False]])
        with self.assertRaisesRegex(ValueError, "outside"):
            audit.gray_sites((1, 0, 5, 2), (3, 4))


if __name__ == "__main__":
    unittest.main()
