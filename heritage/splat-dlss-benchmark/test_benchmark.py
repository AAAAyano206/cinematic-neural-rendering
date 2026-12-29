"""Checks for shot-pair accounting and the historical DLSS measurements."""

import unittest

import numpy as np

from benchmark import frame_metrics, historical, ssim


class BenchmarkTests(unittest.TestCase):
    def test_temporal_distance_is_between_not_within_frames(self):
        native0 = np.full((12, 12, 3), 100, dtype=np.uint8)
        native1 = np.full((12, 12, 3), 150, dtype=np.uint8)
        candidate0 = np.full((12, 12, 3), 105, dtype=np.uint8)
        candidate1 = np.full((12, 12, 3), 145, dtype=np.uint8)
        first, previous_diff = frame_metrics(candidate0, native0)
        second, _ = frame_metrics(candidate1, native1, previous_diff)
        self.assertEqual(first["mae"], 5.0)
        self.assertNotIn("temporal_error", first)
        self.assertEqual(second["mae"], 5.0)
        self.assertEqual(second["temporal_error"], 10.0)
        self.assertAlmostEqual(ssim(native0, native0), 1.0, places=6)

    def test_historical_aggregate_and_ngx_receipts(self):
        report = historical()
        self.assertEqual(report["improved_frames"], 0)
        self.assertEqual(report["improved_ssaa"], 0)
        self.assertEqual(report["all"]["matched_dlss"]["temporal_error"], 2.28983)
        self.assertEqual(report["all"]["matched_lanczos"]["temporal_error"], 1.22686)
        self.assertEqual(report["runtime"]["matched"]["success_frames"], 360)


if __name__ == "__main__":
    unittest.main()
