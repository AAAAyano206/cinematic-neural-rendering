import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import cv2 as cv
import numpy as np

from fuse import apply_contact
from measure import LUMA, linear
from projection import Projector
import r92
import r93
import register

ROOT = Path(__file__).resolve().parent


def build(path):
    flags = ["-dynamiclib"] if sys.platform == "darwin" else ["-shared"]
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2", "-fPIC", *flags,
                    str(ROOT / "projector.cpp"), "-o", str(path)], check=True)


def fixture():
    k = np.array([[400, 0, 400], [0, 400, 300], [0, 0, 1]], np.float32)
    pose = np.eye(4, dtype=np.float32)
    pose[2, 3] = 1
    y, x = np.mgrid[338:488, 280:510].astype(np.float32)
    xyz = np.stack(((x+.5-400)/400, (y+.5-300)/400, x*0), axis=-1).reshape(-1, 3)
    plate = np.full((600, 800, 3), (110, 122, 130), np.uint8)
    base = plate.copy()
    tile = (48 + 12*np.sin(x*.12) + 9*np.cos(y*.32) + 7*np.sin(y*.28-x*.14))
    base[338:488, 280:510] = np.stack((tile+18, tile+4, tile+7), axis=-1).astype(np.uint8)
    novel = base.copy()
    novel[340:486, 282:508] += np.array([7, 10, 16], np.uint8)
    sheet = np.tile(novel, (3, 2, 1))
    shots = [dict(box=[280, 338, 509, 487], angle=90,
                  window=[[330, 345], [463, 345], [463, 393], [330, 393]],
                  protected_lamps=[[[286, 402], [320, 402], [320, 416], [286, 416]]])
             for _ in range(6)]
    k = k.astype(np.float32)
    bundle = dict(xyz=xyz, intrinsics=k, poses=np.repeat(pose[None], 6, 0),
                  hubs=np.empty((0, 3), np.float32), plates=np.repeat(plate[None], 6, 0),
                  frozen=np.repeat(base[None], 6, 0), baseline=np.repeat(base[None], 6, 0),
                  source_photo=np.repeat(base[None], 6, 0), sheet=sheet)
    settings = dict(shots=shots, target=dict(dark_ev=-2.7, highlight_ev=-.3, body_sigma=1.5,
                                             edge_width=2.65, contact_ev=-2.2))
    return bundle, settings


class StreetChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv.setNumThreads(2)
        cv.setRNGSeed(9301)
        cls.temp = tempfile.TemporaryDirectory(dir=ROOT)
        cls.addClassCleanup(cls.temp.cleanup)
        cls.library = Path(cls.temp.name) / "projector.lib"
        build(cls.library)

    def test_depth_and_same_view_color(self):
        projector = Projector(self.library)
        # The first and rear point share one ray. Only the front point contributes.
        uvx, uvy = 120.5, 100.5
        xyz = np.array([[uvx, uvy, 1], [uvx*1.2, uvy*1.2, 1.2],
                        [-uvx, -uvy, -1], [float("nan"), uvy, 1]], np.float32)
        matrices = np.repeat(np.eye(4, dtype=np.float32)[None, :3], 6, axis=0)
        cache = projector.project(xyz, matrices)
        self.assertEqual(cache[1][0, 100, 120], 1)
        self.assertEqual(cache[2].sum(), 12)
        rgb = np.full((6, 600, 800, 3), 25, np.uint8)
        rgb[1, :, :, 2] = 255
        registration = np.repeat(np.eye(2, 3, dtype=np.float32)[None], 6, axis=0)
        # Changing views 1–5 must not change view 0 with same-view-only sharing.
        surface, weights = projector.render(cache, rgb, registration)
        rgb[1:] = 255 - rgb[1:]
        changed, _ = projector.render(cache, rgb, registration)
        np.testing.assert_array_equal(surface[0], changed[0])
        np.testing.assert_allclose(surface[0, 100, 120], 25)
        np.testing.assert_allclose(weights[0, 100, 120], 1, atol=2e-4)
        # A neighbouring point can survive its own sample but lose the far-side splat.
        xyz = np.array([[120.5, 100.5, 1], [121.5*1.2, 100.5*1.2, 1.2]], np.float32)
        _, weight = projector.render(projector.project(xyz, matrices), rgb, registration)
        self.assertAlmostEqual(weight[0, 100, 120], 1, places=4)

    def test_residual_stops_at_existing_dark_contact(self):
        frame = np.array([[[60]*3, [170]*3, [170]*3]], np.float32)
        plate = np.full((1, 3), float(linear(np.array(180/255))), np.float32)
        current = linear(frame/255) @ LUMA
        protection = np.array([[True, True, False]])
        weights = np.ones((1, 3), np.float32)
        residual, supported = apply_contact(frame, plate, current, weights, weights, "residual", -1.8, protection)
        stacked, _ = apply_contact(frame, plate, current, weights, weights, "stack", -1.8, protection)
        self.assertLess(stacked[0, 0, 0], frame[0, 0, 0])
        np.testing.assert_allclose(residual[0, 0], frame[0, 0], atol=1e-5)
        self.assertLess(residual[0, 1, 0], frame[0, 1, 0])
        np.testing.assert_array_equal(residual[0, 2], frame[0, 2])
        np.testing.assert_array_equal(supported, protection)

    def test_similarity_recovers_shift(self):
        bundle, settings = fixture()
        photo = bundle["source_photo"][0]
        shifted = cv.warpAffine(photo, np.float32([[1, 0, 8], [0, 1, -5]]), (800, 600))
        reg, result = register.estimate(photo, shifted, settings["shots"][0]["box"])
        shift = reg @ [395, 410, 1] - [395, 410]
        np.testing.assert_allclose(shift, [8, -5], atol=.8)
        self.assertGreater(result["corr_after"], result["corr_before"])

    def test_vehicle_and_lamp_guards_are_exact(self):
        b, s = fixture()
        shot = s["shots"][0]
        frame = b["baseline"][0]
        matte = np.zeros(frame.shape[:2], np.float32)
        matte[338:488, 280:510] = 1
        surface = np.asarray(list(r93.split(b["sheet"]))[0], np.float32)
        # Project a visible near wheel at the bottom right of the car.
        pose = np.eye(4, dtype=np.float32)
        pose[0, 3], pose[2, 3] = -.4, 4
        hubs = np.array([[.82, 1.15, -.55]], np.float32)
        wheel = r92.tyre_mask(b["intrinsics"], pose, hubs, shot["box"])
        self.assertGreater(wheel.sum(), 0)
        out, info = r93.combine(frame, b["plates"][0], surface, matte > 0, shot, matte,
                                b["intrinsics"], pose, hubs, shot["window"],
                                shot["protected_lamps"], s["target"], 1)
        np.testing.assert_array_equal(out[wheel], frame[wheel])
        self.assertEqual(info["protected_lamp_changed_pixels"], 0)
        self.assertEqual(info["outside_vehicle_changed_pixels"], 0)
        self.assertGreater(info["transferred_glass_pixels"], 0)

    def test_six_view_runner(self):
        b, settings = fixture()
        directory = Path(self.temp.name)
        source = directory / "bundle.npz"
        config = directory / "settings.json"
        np.savez_compressed(source, **b)
        config.write_text(json.dumps(settings))
        for mode in ("r92", "r93"):
            output = directory / mode
            subprocess.run([sys.executable, str(ROOT / "run.py"), str(source), str(config), str(output),
                            "--library", str(self.library), "--mode", mode], check=True)
            rows = json.loads((output / "metrics.json").read_text())
            self.assertEqual(len(rows), 6)
            for i, row in enumerate(rows, 1):
                frame = cv.imread(str(output / f"{i:02}.png"))
                np.testing.assert_array_equal(frame[:300], b["baseline"][i-1, :300])
                self.assertGreater(row.get("changed_pixels", row.get("car_changed_pixels")), 0)

    def test_recompute_published_result_counts(self):
        def load(name):
            return json.loads((ROOT / "evidence" / f"{name}.json").read_text())

        residual, stack = load("r91-residual"), load("r91-stack")
        for s, road, contact_mae, changed, glass, outside in [
            ("arc", 2951, .435, 114741, 29605, 2573445),
            ("lane", 2989, .416, 94520, 28092, 2603570),
        ]:
            rows = residual["streets"][s]["views"]
            goal = residual["streets"][s]["target"]["contact_ev"]
            errors = [abs(p["vs_original_road_ev"] - goal) for row in rows
                      for p in row["contact_after"] if p["residual_anchor"]]
            self.assertAlmostEqual(float(np.mean(errors)), contact_mae, places=3)
            self.assertEqual(sum(row["road_changed_pixels"] for row in rows), road)
            self.assertGreater(sum(r["road_changed_pixels"] for r in stack["streets"][s]["views"]), road)
            self.assertEqual(load(f"r87-{s}")["points"], 1334754)
            for row in load(f"r87-{s}")["shots"]:
                self.assertEqual(row["changed_outside"], 0)
            rows = load(f"r93-{s}")["views"]
            self.assertEqual(sum(r["changed_pixels"] for r in rows), changed)
            self.assertEqual(sum(r["transferred_glass_pixels"] for r in rows), glass)
            self.assertEqual(sum(r["box_outside_pixels"] for r in rows), outside)
            for key in ("outside_vehicle_changed_pixels", "protected_wheel_changed_pixels",
                        "protected_lamp_changed_pixels", "box_outside_changed_pixels"):
                self.assertEqual(sum(row[key] for row in rows), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
