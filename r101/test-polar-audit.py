"""Tests for held-out separation, angle coverage and cross-sweep donor exclusion."""

import importlib.util
from pathlib import Path
import unittest

import numpy as np

spec = importlib.util.spec_from_file_location("polar_audit", Path(__file__).with_name("polar-audit.py"))
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class PolarAuditTest(unittest.TestCase):
    def setUp(self):
        self.test = audit.AXIS[:30]
        self.train = audit.AXIS[30:]
        coefficients = np.array([[0.10, 0.20], [0.05, -0.10]])
        self.expected = coefficients
        self.scale = np.array([100.0, 150.0])
        modulated = audit.DESIGN @ coefficients * self.scale
        self.frames = np.vstack((self.scale + modulated, self.scale - modulated))

    def test_orthogonal_pairs_cover_all_frames_exactly_once(self):
        sets = [np.concatenate((block, block + 90)) for block in np.array_split(audit.AXIS, audit.FOLD_COUNT)]
        self.assertEqual([len(items) for items in sets], [60, 60, 60])
        np.testing.assert_array_equal(np.sort(np.concatenate(sets)), np.arange(180))

    def test_fit_separates_pair_mean_and_difference(self):
        sites, scale, coefficients = audit.fit_region(self.frames, self.train)
        difference, means = audit.pair_measurements(self.frames, sites, self.test)
        np.testing.assert_allclose(scale, self.scale)
        np.testing.assert_allclose(means, np.broadcast_to(self.scale, means.shape))
        np.testing.assert_allclose(coefficients, self.expected)
        np.testing.assert_allclose(audit.DESIGN[self.test] @ coefficients * scale, difference, atol=1e-12)

    def test_held_out_brightness_cannot_change_the_fit_or_training_mask(self):
        changed = self.frames.copy()
        changed[self.test] = 255
        changed[self.test + 90] = 0
        fit = audit.fit_region(self.frames, self.train)
        altered_fit = audit.fit_region(changed, self.train)
        for first, second in zip(fit, altered_fit):
            np.testing.assert_array_equal(first, second)

    def test_same_archive_donors_excluded_and_wheel_abstains(self):
        target = ("capture-a", "rear-side-window")
        signatures = {
            target: np.array([100.0, 100.0]),
            ("capture-a", "front-side-window"): np.array([100.0, 100.0]),
            ("capture-b", "front-side-window"): np.array([0.10, 0.15]),
            ("capture-c", "rear-side-window"): np.array([0.30, 0.05]),
            ("capture-c", "door-paint"): np.array([5.0, 5.0]),
        }
        coefficients, donors = audit.transfer_signature(target, signatures, True)
        np.testing.assert_allclose(coefficients, [0.20, 0.10])
        self.assertEqual(donors, ["capture-b/front-side-window", "capture-c/rear-side-window"])
        coefficients, donors = audit.transfer_signature(("capture-a", "wheel-region"), signatures, True)
        self.assertIsNone(coefficients)
        self.assertEqual(donors, [])

    def test_test_values_cannot_change_cross_sweep_signatures(self):
        donor = ("capture-b", "front-side-window")
        target = ("capture-a", "rear-side-window")
        full = {target: self.frames.copy(), donor: self.frames.copy()}
        full_changed = {key: frames.copy() for key, frames in full.items()}
        for frames in full_changed.values():
            frames[self.test] = 255
            frames[self.test + 90] = 0
        base = audit.evaluate_fold(full, self.train, self.test)["/".join(target)]
        changed = audit.evaluate_fold(full_changed, self.train, self.test)["/".join(target)]
        self.assertEqual(base["cross_sweep_transfers"], changed["cross_sweep_transfers"])
        self.assertEqual(base["accepted_training_sites"], changed["accepted_training_sites"])
        self.assertNotEqual(base["difference_models"], changed["difference_models"])


if __name__ == "__main__":
    unittest.main()
