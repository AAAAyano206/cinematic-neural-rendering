"""Checks for input conversion, unique placement and perspective projection."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from district import Placement, blender_camera_packet, load_placed_numpy
from field import load_ply, write_ply
from test_raster import splat
from verify import historical, projected_count, read


class DistrictTests(unittest.TestCase):
    def test_placement_partitions_source_and_keeps_points_outside_city(self):
        points = np.array([[-1, 2, 1], [1, 2, 1], [0, 1, -3]], dtype=np.float32)
        quats = np.tile([1, 0, 0, 0], (3, 1))
        with tempfile.TemporaryDirectory() as folder:
            asset = Path(folder) / "district.npz"
            np.savez(asset, p=points, q=quats, scale=np.full((3, 3), 0.1),
                     a=np.full(3, 0.8), rgb=np.full((3, 3), 0.5))
            placed = load_placed_numpy(asset, Placement())

        np.testing.assert_allclose(placed["p"], [[499, 952, 1], [1297, 659, 1]])
        np.testing.assert_allclose(placed["q"], [[1, 0, 0, 0], [2**-0.5, 0, 0, -2**-0.5]], atol=0.0002)

    def test_blender_projection_and_frustum_counts(self):
        view, intrinsics = blender_camera_packet(np.eye(4), 36, 1000, 500)
        np.testing.assert_allclose(view @ [0, 0, -10, 1], [0, 0, 10, 1])
        np.testing.assert_allclose(intrinsics[:2], [[1000, 0, 500], [0, 1000, 250]])
        points = np.array([[0, 0, -10], [0, 0, 10], [10, 0, -10], [0, 0, 0]])
        count = projected_count(points, {"view": view, "K": intrinsics, "width": 1000, "height": 500})
        self.assertEqual(count, 1)

    def test_saved_camera_packets_preserve_projection(self):
        for frame, packet in read("a-camera.json").items():
            with self.subTest(frame=frame):
                view, intrinsics = blender_camera_packet(
                    packet["matrix_world"], packet["lens_mm"], packet["width"], packet["height"]
                )
                np.testing.assert_allclose(view, packet["view"], atol=8e-5)
                np.testing.assert_allclose(intrinsics, packet["K"], atol=3e-5)

    def test_degree_zero_ply_roundtrip(self):
        rows = np.stack([splat(), splat(xyz=(1, 2, 3), opacity=0.3)])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "roundtrip.ply"
            write_ply(path, rows)
            actual = load_ply(path)
        np.testing.assert_allclose(actual, rows, atol=2e-7)

    def test_historical_measurements(self):
        result = historical()
        self.assertEqual(result["views_at_least_10000"], 7)
        self.assertEqual(result["median_centers_in_frustum"], 461616)
        self.assertEqual(result["vehicle_contacts"], 7)
        self.assertEqual(result["road_contacts"], 3)
        self.assertEqual(result["contact_median_before_cm"], 23.98)
        self.assertEqual(result["contact_median_after_cm"], 1.3)


if __name__ == "__main__":
    unittest.main()
