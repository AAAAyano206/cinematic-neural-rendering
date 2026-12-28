"""Small deterministic CPU tests for R95, with no external data."""
import unittest

import torch

from r95 import NeuralShader, fit_shader, occlusion_confidence


class TestNeuralShader(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(13)
        self.position = torch.randn(12, 3)
        self.normal = torch.nn.functional.normalize(torch.randn(12, 3))
        self.part = torch.tensor([1, 2] * 6)
        self.anchor = torch.full((12, 3), .13)
        self.view = torch.nn.functional.normalize(torch.randn(12, 3))

    @torch.no_grad()
    def test_view_changes_optical_terms_without_changing_body(self):
        model = NeuralShader()
        a = model.terms(self.position, self.normal, self.part, self.anchor, self.view)
        b = model.terms(self.position, self.normal, self.part, self.anchor, self.normal)
        torch.testing.assert_close(a.body, b.body)
        self.assertGreater(float((a.ray-b.ray).abs().mean()), .1)
        self.assertGreater(float((model.source_specular(a)-model.source_specular(b)).abs().mean()), .001)

    def test_angular_footprint_is_unit_and_integrates_constants(self):
        model = NeuralShader()
        terms = model.terms(self.position, self.normal, self.part, self.anchor, self.view)
        rays = model.incident_rays(terms.ray, terms.width)
        torch.testing.assert_close(rays.norm(dim=-1), torch.ones((len(self.view), 5)))
        torch.testing.assert_close(rays[:, 0], terms.ray)
        rgb = torch.tensor([.2, .3, .4]).expand_as(rays)
        torch.testing.assert_close(model.integrate(rgb), rgb[:, 0])

    def test_depth_and_grazing_reduce_confidence(self):
        depth_error = torch.tensor([0., .03, 0.])
        normal = torch.tensor([[0., 1., 0.]]).expand(3, -1)
        sight = torch.tensor([[0., 1., 0.], [0., 1., 0.], [1., 0., 0.]])
        quality = occlusion_confidence(depth_error, normal, sight)
        torch.testing.assert_close(quality[0], torch.tensor(1.))
        self.assertTrue(bool((quality[1:] < quality[0]).all()))

    def test_training_decreases_error_and_ignores_invalid_rgb(self):
        directions = torch.nn.functional.normalize(torch.randn(12, 6, 3), dim=-1)
        valid = torch.ones((12, 6), dtype=torch.bool)
        valid[:, -1] = False
        clean = (self.anchor[:, None] + .09 + .05*directions[..., 1:2]).clone()
        noisy = clean.clone()
        noisy[~valid] = torch.nan
        depth_error = torch.zeros_like(valid, dtype=torch.float32)
        depth_error[:, 0] = .025
        params = dict(steps=70, batch_size=72, seed=9)
        fitted, anchor, log = fit_shader(self.position, self.normal, self.part,
                                         clean, valid, directions, depth_error, **params)
        second, second_anchor, _ = fit_shader(self.position, self.normal, self.part,
                                               noisy, valid, directions, depth_error, **params)
        self.assertLess(log["trace"][-1]["unweighted_error"], log["trace"][0]["unweighted_error"])
        torch.testing.assert_close(anchor, second_anchor)
        for key in fitted.state_dict():
            torch.testing.assert_close(fitted.state_dict()[key], second.state_dict()[key])

    def test_invalid_point_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "valid source observation"):
            fit_shader(self.position, self.normal, self.part, torch.zeros(12, 1, 3),
                       torch.zeros(12, 1, dtype=torch.bool), self.view[:, None],
                       torch.zeros(12, 1), steps=1)


if __name__ == "__main__":
    unittest.main()
