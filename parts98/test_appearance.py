import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from appearance import (
    QUERY_KEYS, AppearanceField, features, fit, load_arrays, validate_split,
)


def sample_arrays():
    xyz = np.array([[0, 1, 0], [1, 0, 0]], dtype="f")
    directions = np.array([[0, 0, 1], [0, 1, 0]], dtype="f")
    median = np.array([[52, 82, 103], [40, 90, 95]], dtype="f")
    same = dict(xyz=xyz, part=np.array([0, 1]), median=median,
                track=np.array([0, 1]), direction=directions)
    train = dict(same, view=np.array([10, 10]), allowed_views=np.array([10, 12]),
                 rgb=median + 10)
    query = dict(same, view=np.array([20, 20]), xy=np.zeros((2, 2)),
                 nearest=median.copy(), angle=np.array([26, 14]))
    return train, query


class AppearanceTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.train, self.query = sample_arrays()

    def test_geometry_only_archive(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "query.npz"
            np.savez(path, **self.query)
            self.assertEqual(set(load_arrays(path, QUERY_KEYS)), QUERY_KEYS)
            np.savez(path, **self.query, rgb=self.train["rgb"])
            with self.assertRaisesRegex(ValueError, "unexpected fields"):
                load_arrays(path, QUERY_KEYS)

    def test_disallows_holdout_in_allowed_training_cameras(self):
        validate_split(self.train, self.query)
        self.train["allowed_views"][1] = self.query["view"][0]
        with self.assertRaisesRegex(ValueError, "overlap"):
            validate_split(self.train, self.query)

    def test_disallows_query_color_anchor_mutation(self):
        self.query["median"] = self.query["median"].copy()
        self.query["median"][0, 0] += 1
        with self.assertRaisesRegex(ValueError, "differs from training"):
            validate_split(self.train, self.query)

    def test_shared_branch_really_ignores_parts(self):
        inputs = features(self.query, 0, 1, "cpu")
        model = AppearanceField(2, "shared_direction")
        nn_output = model.net[-1]
        torch.nn.init.normal_(nn_output.weight)
        xyz, direction, part, median = inputs
        torch.testing.assert_close(model(*inputs), model(xyz, direction, 1 - part, median))

    def test_static_branch_really_ignores_view_direction(self):
        inputs = features(self.query, 0, 1, "cpu")
        model = AppearanceField(2, "part_static")
        torch.nn.init.normal_(model.net[-1].weight)
        xyz, direction, part, median = inputs
        torch.testing.assert_close(model(*inputs), model(xyz, -direction, part, median))

    def test_fit_runs_backprop_and_improves_toy_target(self):
        device = torch.device("cpu")
        train_features = features(self.train, 0, 1, device)
        query_features = features(self.query, 0, 1, device)
        prediction, stats = fit(self.train, train_features, query_features, 2, "part_direction", device, 20)
        baseline_mae = np.abs(self.train["median"] - self.train["rgb"]).mean()
        self.assertLess(np.abs(prediction - self.train["rgb"]).mean(), baseline_mae)
        self.assertTrue(np.all((0 <= prediction) & (prediction <= 255)))
        self.assertGreater(stats["parameters"], 0)


if __name__ == "__main__":
    unittest.main()
