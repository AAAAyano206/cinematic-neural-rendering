"""Synthetic checks for the R98 road/optics correction, with no image assets."""
import unittest

import cv2 as cv
import numpy as np

from camera_response import (edge_camera, edge_regions, exposure_depth,
                             projected_shadow, rectangle_view_factor, road_shadow)

HUBS = np.array([[-.9, .31, -1.4], [.9, .31, -1.4], [-.9, .31, 1.4], [.9, .31, 1.4]])


class CameraResponseTest(unittest.TestCase):
    def test_view_factor_geometry(self):
        points = np.float32([[0, 0], [-2, 0], [2, 0], [12, 0]])
        lo = np.float32([-1, -2])
        hi = np.float32([1, 2])
        factor = rectangle_view_factor(points, lo, hi, .30)
        self.assertTrue(np.all((factor >= 0) & (factor <= 1)))
        self.assertGreater(factor[0], .90)
        self.assertAlmostEqual(float(factor[1]), float(factor[2]), places=7)
        self.assertLess(factor[-1], .001)
        self.assertLess(rectangle_view_factor(points, lo, hi, .75)[0], factor[0])

    def test_contact_concentration(self):
        ground = np.array([[[.9, 1.4], [.70, 1.4], [3., 0]]], np.float32)
        out, ambient, weight = projected_shadow(ground, HUBS, 1.35, 2.38)
        self.assertAlmostEqual(out[0, 0], 2 ** -2.38, places=6)
        self.assertGreater(weight[0, 0], weight[0, 1])
        self.assertGreater(weight[0, 1], weight[0, 2])
        self.assertGreater(ambient[0, 0], out[0, 0])
        self.assertGreater(out[0, -1], .99)

    def test_achromatic_bumper_hole_is_not_road(self):
        shape = (84, 125)
        plate = np.full((*shape, 3), (84, 102, 132), np.uint8)
        frame = (plate * .50).astype(np.uint8)
        yy, xx = np.indices(shape, dtype=np.float32)
        ground = np.stack(((xx - 62) * .037, (yy - 62) * .037), axis=-1)
        matte = np.zeros(shape, np.float32)
        matte[20:56, 31:94] = 1
        matte[49:52, 50:70] = 0
        inside = cv.distanceTransform((matte > .5).astype(np.uint8), cv.DIST_L2, 5)
        empty = np.zeros(shape, bool)
        result, write, zones = road_shadow(
            frame, plate, frame, matte, ground, ~empty, HUBS, [31, 20, 93, 55],
            empty, inside, empty, 1.35, 2.38
        )
        self.assertFalse(write[49:52, 50:70].any())
        np.testing.assert_array_equal(result[49:52, 50:70], frame[49:52, 50:70])
        self.assertTrue(zones["between_wheels"].any())
        depth = exposure_depth(result, plate)
        self.assertLess(depth[64, 62], exposure_depth(frame, plate)[64, 62])
        self.assertGreater(int(write.sum()), 120)

    def test_camera_mask_protects_fixture_and_background(self):
        frame = np.full((90, 144, 3), 75, np.uint8)
        plate = frame.copy()
        matte = np.zeros(frame.shape[:2], np.float32)
        matte[28:73, 20:125] = 1
        frame[matte > .5] = 29
        frame[31, 60] = 84
        frame[31, 102] = 84
        rims = np.array([[40., 61.]])
        feet = np.array([[40., 72.]])
        fixture = [[[94, 29], [108, 29], [108, 37], [94, 37]]]
        inside, outside, tyres, lamps = edge_regions(matte, rims, feet, fixture)
        result, write, metrics = edge_camera(frame, plate, matte, inside, outside, tyres | lamps, 3.0)
        self.assertGreater(metrics["additional_sigma_px"], 0)
        self.assertLess(int(result[31, 60, 0]), 84)
        self.assertFalse(write[tyres | lamps].any())
        np.testing.assert_array_equal(result[~write], frame[~write])
        np.testing.assert_array_equal(result[25:28, 20:125], plate[25:28, 20:125])
        np.testing.assert_array_equal(result[52:55, 60:92], frame[52:55, 60:92])

    def test_sharpness_target_does_not_deconvolve(self):
        frame = np.full((90, 100, 3), 84, np.uint8)
        plate = np.copy(frame)
        matte = np.zeros(frame.shape[:2], np.float32)
        matte[20:78, 30:80] = 1
        frame[matte > .5] = 24
        frame = cv.GaussianBlur(frame, (0, 0), 1.1)
        inside, outside, tyres, lamps = edge_regions(matte, np.empty((0, 2)), np.empty((0, 2)), [])
        _, _, row = edge_camera(frame, plate, matte, inside, outside, tyres | lamps, 1.0)
        self.assertGreater(row["before_width_px"], 1)
        self.assertEqual(row["additional_sigma_px"], 0)


if __name__ == "__main__":
    cv.setNumThreads(2)
    unittest.main()
