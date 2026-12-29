"""CPU fixtures for independent validation of the R107 checks."""

from importlib.util import module_from_spec, spec_from_file_location
from io import BytesIO
from pathlib import Path
import unittest
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np


def load(name):
    path = Path(__file__).with_name(name + ".py")
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


light = load("audit-light")
geometry = load("audit-geometry")
bmw = load("audit-bmw")


class AuditTests(unittest.TestCase):
    def test_held_out_targets_do_not_change_predictions(self):
        light_sample = [1, 0.6, 0.25, 0.15, 0.0625, 0.02]
        target = 3 * np.asarray(light_sample)
        times = [0, 100, 220, 380, 410, 500]
        original = light.score(target, light_sample, times, (0, 2, 4))
        changed = target.copy()
        changed[1::2] *= 4
        rerun = light.score(changed, light_sample, times, (0, 2, 4))
        for key in ("constant", "elapsed_time", "measured_probe", "reversed_probe_on_test"):
            self.assertEqual(original[key]["prediction_relative_to_time0_stops"],
                             rerun[key]["prediction_relative_to_time0_stops"])
        self.assertAlmostEqual(original["measured_probe"]["mae_stops"], 0)
        self.assertAlmostEqual(rerun["measured_probe"]["mae_stops"], 2)
        self.assertGreater(original["reversed_probe_on_test"]["mae_stops"], 0)

    def test_solid_angle_reduces_polar_influence(self):
        panorama = np.zeros((8, 16))
        panorama[0] = 1
        self.assertLess(light.spherical_mean(panorama), panorama.mean())
        self.assertAlmostEqual(light.spherical_mean(np.ones((8, 16))), 1)

    def test_mesh_checks_bad_indices(self):
        object_bytes = (b"v 0 0 0\nv 1 1 1\nv 0 1 0\nvt 0 0\nvn 0 0 1\n"
                        b"f 1/1/1 2/1/1 3/1/1\n")
        points, result = geometry.read_mesh(BytesIO(object_bytes))
        self.assertEqual(points.shape, (3, 3))
        self.assertEqual(result["counts"]["f"], 1)
        bad = object_bytes.replace(b"3/1/1", b"4/1/1")
        with self.assertRaisesRegex(ValueError, "outside"):
            geometry.read_mesh(BytesIO(bad))

    def test_empty_elevation_bin_stays_missing(self):
        points = np.array([[0.1, 0.2, 0.3], [0.1, 0.2, 0.7], [1.2, 1.3, 0.4]])
        edges = ([0, 1, 2], [0, 1, 2])
        low, high = geometry.elevation(points, edges)
        self.assertEqual(low[0, 0], 0.3)
        self.assertEqual(high[0, 0], 0.7)
        self.assertTrue(np.isnan(low[0, 1]))

    def test_ranged_zip_cross_checks_local_header(self):
        blob = BytesIO()
        with ZipFile(blob, "w", ZIP_DEFLATED) as archive:
            archive.writestr("first.JPG", b"example")
            archive.writestr("next.JPG", b"sample")
        binary = blob.getvalue()
        first, second = bmw.central_directory(binary, len(binary))
        header_and_data = binary[:second["offset"]]
        self.assertEqual(bmw.decode_member(header_and_data, first), b"example")
        with self.assertRaisesRegex(ValueError, "disagrees"):
            bmw.decode_member(header_and_data, dict(first, crc32=1))


if __name__ == "__main__":
    unittest.main(verbosity=2)
