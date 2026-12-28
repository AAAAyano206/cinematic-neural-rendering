"""Offline R95 checks for calibrated receivers, protected regions and response."""

import unittest

import cv2 as cv
import numpy as np

from grounding import composite_road, fuse_view, ground_coordinates, match_response, road_depth_ev, shadow_fields


class GroundingTests(unittest.TestCase):
    def setUp(self):
        cv.setNumThreads(2)
        self.k = np.array([[400, 0, 399.5], [0, 400, 299.5], [0, 0, 1]], np.float32)
        self.pose = np.diag([1, -1, -1, 1]).astype(np.float32)
        self.pose[:3, 3] = [0, 1.5, 8]
        self.hubs = np.array([[-.9, .31, 1.4], [.9, .31, 1.4],
                              [-.9, .31, -1.4], [.9, .31, -1.4]], np.float32)

    def test_pinhole_plane_and_focused_contact(self):
        ground, hit = ground_coordinates((600, 800), self.k, self.pose)
        self.assertFalse(hit[298, 400])
        self.assertTrue(hit[374, 399])
        # (399.5, 374.5) is one half pixel to the left of the central ray's
        # array index and passes through the plane at Z=0, X=0.
        np.testing.assert_allclose(ground[374, 399], [0, 0], atol=2e-5)
        locations = np.array([[[.9, 1.4], [0, 0], [2.5, 1.4]]])
        ambient, contact = shadow_fields(locations, self.hubs, 1.2)
        np.testing.assert_allclose(ambient[0, :2], [1.2, 1.2])
        self.assertAlmostEqual(float(contact[0, 0]), 1, places=5)
        self.assertEqual(float(contact[0, 1]), 0)
        self.assertEqual(float(ambient[0, 2]), 0)

    def test_road_soft_support_and_texture(self):
        plate = np.full((100, 160, 3), [110, 121, 155], np.uint8)
        frame = np.full_like(plate, [35, 39, 47])
        support = np.zeros((100, 160), bool)
        support[20:80, 20:140] = True
        frame[50, 82] += 8
        ambient = np.full(support.shape, 1.2, np.float32)
        contact = np.zeros(support.shape, np.float32)
        old = road_depth_ev(frame, plate)
        result = composite_road(frame, support, old, ambient, contact, 2.2, "projection")
        np.testing.assert_array_equal(result[~support], frame[~support])
        self.assertGreater(int(result[50, 80, 1]), int(frame[50, 80, 1]) + 8)
        self.assertGreater(int(result[50, 82, 1]), int(result[50, 80, 1]))
        self.assertLess(int(result[20, 80, 1]), int(result[50, 80, 1]))
        untouched = composite_road(frame, support, old, ambient, contact, 2.2, "contact")
        np.testing.assert_array_equal(untouched, frame)

    def test_response_is_local_and_pinned_at_highlights(self):
        frame = np.full((40, 80, 3), [32, 39, 42], np.uint8)
        frame[11:22, 20:59] = [110, 121, 155]
        paint = np.zeros((40, 80), np.float32)
        paint[4:35, 10:67] = 1
        corrected, row = match_response(frame, paint, .07, -1.5)
        np.testing.assert_array_equal(corrected[paint == 0], frame[paint == 0])
        np.testing.assert_array_equal(corrected[11:22, 20:59], frame[11:22, 20:59])
        self.assertLess(abs(row["dark_p20_ev_after"] + 1.5), abs(row["dark_p20_ev_before"] + 1.5))

    def test_shared_entry_keeps_wheel_window_and_lamp_pixels(self):
        plate = np.full((600, 800, 3), [100, 112, 123], np.uint8)
        baseline = plate.copy()
        baseline[322:411, 319:480] = [37, 42, 46]
        baseline[352:389, 330:475] = [27, 49, 44]
        matte = np.zeros((600, 800), np.float32)
        matte[305:374, 325:475] = 1
        shot = dict(box=[322, 302, 478, 376], angle=45,
                    window=[[365, 305], [431, 305], [431, 328], [365, 328]],
                    protected_lamps=[[[328, 342], [355, 342], [355, 352], [328, 352]]])
        modes, report = fuse_view(baseline, plate, baseline, matte, self.k, self.pose, self.hubs,
                                  shot, dict(ambient_ev=1.15, contact_ev=2.2, dark_ev=-1.3))
        self.assertEqual(report["modes"]["response"]["road_changed"], 0)
        self.assertGreater(report["modes"]["projection"]["road_changed"], 0)
        self.assertGreater(report["modes"]["response"]["paint_changed"], 0)
        for mode, im in modes.items():
            self.assertEqual(report["modes"][mode]["outside_changed"], 0)
            self.assertEqual(report["modes"][mode]["tyres_changed"], 0)
            np.testing.assert_array_equal(im[306:328, 365:431], baseline[306:328, 365:431])
            np.testing.assert_array_equal(im[343:352, 328:355], baseline[343:352, 328:355])


if __name__ == "__main__":
    unittest.main(verbosity=2)
