import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

import r79
import r91
from run import fit_bundle

ROOT = Path(__file__).resolve().parent


def sample():
    rng = np.random.default_rng(91741)
    n, views = 32, 9
    xyz = rng.normal(0, .2, (n, 3)).astype(np.float32)
    xyz[:, 1] += .65
    normals = xyz - np.array([0, .65, 0], dtype=np.float32)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    sight = np.broadcast_to(normals[:, None, :], (n, views, 3)).copy()
    sight += rng.normal(0, .35, sight.shape)
    sight /= np.linalg.norm(sight, axis=-1, keepdims=True)
    obs = rng.uniform(.04, .24, (n, views, 3)).astype(np.float32)
    valid = np.ones((n, views), bool)
    valid[:, -1] = False
    obs[~valid] = np.nan
    sight[~valid] = np.nan
    env = np.full((24, 48, 3), .25, np.float32)
    env[6:19, 13:28] = [.94, .61, .36]
    return dict(xyz=xyz, normal=normals, part=np.repeat([1, 2], n // 2),
                obs=obs, valid=valid, directions=sight, view=normals, probe=env,
                world_to_probe=np.eye(3, dtype=np.float32),
                frozen_rgb=np.full((n, 3), .12, dtype=np.float32))


class LightingChecks(unittest.TestCase):
    def test_r79_positive_environment_and_factorization(self):
        b = sample()
        values = [torch.from_numpy(b[key]) for key in
                  ("obs", "directions", "valid", "normal", "part", "xyz")]
        model, trace = r79.fit(*values, steps=4)
        ids = torch.arange(len(b["xyz"]))
        body, spec, ray, gain = model.components(ids, torch.from_numpy(b["view"]))
        self.assertTrue(torch.isfinite(body).all())
        self.assertEqual(trace["steps_completed"], 4)
        torch.testing.assert_close(spec, gain * model.environment(ray))
        self.assertAlmostEqual(float(model.environment(model.env.probes).mean().detach()), .18, places=6)

    def test_r91_keeps_triplet_at_luminance_quantile(self):
        colors = torch.tensor([[[1., 1., 1.], [0., .3, 0.], [.1, .1, .5], [float("nan")] * 3]])
        valid = torch.tensor([[True, True, True, False]])
        torch.testing.assert_close(r91.rgb_quantile(colors, valid, .2), colors[:, 2])

    def test_r91_rotation_and_part_guards(self):
        bundle = sample()
        arrays, score = fit_bundle(bundle, "r91-d", 4, "cpu")
        self.assertGreater(score["novel_to_turn_linear_mae"], 1e-5)
        glass = bundle["part"] == 2
        np.testing.assert_array_equal(arrays["novel"][glass], bundle["frozen_rgb"][glass])
        np.testing.assert_array_equal(arrays["turn"][glass], bundle["frozen_rgb"][glass])
        np.testing.assert_array_equal(arrays["body"], bundle["frozen_rgb"])
        bundle["probe"][:] = .5
        constant, _ = fit_bundle(bundle, "r91-d", 4, "cpu")
        np.testing.assert_allclose(constant["novel"], constant["turn"], atol=2e-7)
        np.testing.assert_array_equal(arrays["point_ids"], np.arange(32))

    def test_input_contract_and_file_output(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            source = Path(directory) / "input.npz"
            output = Path(directory) / "output.npz"
            np.savez(source, **sample())
            subprocess.run([sys.executable, str(ROOT / "run.py"), str(source), str(output),
                            "--mode", "r91-a", "--steps", "3"], check=True)
            self.assertGreater(json.loads(output.with_suffix(".npz.json").read_text())
                               ["novel_to_turn_linear_mae"], 1e-5)

    def test_recompute_published_result_means(self):
        load = lambda name: json.loads((ROOT / "evidence" / f"{name}.json").read_text())
        candidates = {name: load(f"r91-{name}") for name in ("initial", "spatial", "mixed", "final")}
        for name, expected in {"initial": 30.20, "spatial": 41.78, "mixed": 28.35, "final": 28.22}.items():
            data = candidates[name]
            self.assertAlmostEqual(np.mean([row["masked_mae"] for row in data["tests"]["inverse"]]),
                                   expected, places=2)
            self.assertFalse(set(data["train_ids"]) & set(data["test_ids"]))
        final = candidates["final"]
        self.assertAlmostEqual(np.mean([row["masked_mae"] for row in final["tests"]["rgb_sh"]]), 28.15, places=2)
        self.assertAlmostEqual(np.mean([row["masked_mae"] for row in final["tests"]["photo_source"]]), 31.28, places=2)
        self.assertAlmostEqual(np.mean([row["masked_mae"] for row in load("r79-arc")["tests"]["recoverarc"]]),
                               29.39, places=2)
        for street, expected in {"arc": .508, "lane": .272}.items():
            rows = final["street"][street]
            self.assertAlmostEqual(np.mean([row["turn_mae"] for row in rows]), expected, places=3)
            self.assertEqual(sum(row["outside_changes"] for row in rows), 0)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
