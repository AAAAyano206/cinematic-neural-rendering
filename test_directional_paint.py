"""Offline checks with analytic paint observations and radiance probes."""
import math
import unittest

import torch

from directional_paint import angular_basis, centre_probe, directions, fit_paint, linear, probe_field, reflect, srgb


class DirectionalPaintTests(unittest.TestCase):
    def setUp(self):
        self.rng = torch.Generator().manual_seed(95)
        self.rgb = torch.zeros(1, dtype=torch.float64)

    def test_srgb_round_trip(self):
        rgb = torch.linspace(0, 1, 256, dtype=torch.float64)
        torch.testing.assert_close(srgb(linear(rgb)), rgb)

    def test_reflection_and_normal_sign(self):
        n = torch.tensor([0., 1., 0.])
        v = torch.tensor([.6, .8, 0.])
        a, fa = reflect(n, v)
        b, fb = reflect(-n, v)
        torch.testing.assert_close(a, torch.tensor([-.6, .8, 0.]))
        torch.testing.assert_close(a, b)
        torch.testing.assert_close(fa, fb)

    def test_body_and_lobe_fit_with_disjoint_observations(self):
        centre = directions(32, self.rgb)
        n = directions(50, self.rgb)
        view = torch.randn(50, 19, 3, generator=self.rng, dtype=n.dtype)
        rays, gloss = reflect(n[:, None], view)
        basis = angular_basis(rays, gloss, centre, 12.)
        coef = .025 * centre[:, :1] * torch.tensor([[1., .65, .35]], dtype=n.dtype)
        coef -= coef.mean(0)
        body = .07 + .05 * torch.rand(50, 3, generator=self.rng, dtype=n.dtype)
        clean = body[:, None] + basis @ coef
        noisy = clean.clone()
        noisy[:, 3] += .36
        noisy[:, 0] = .95
        weight = torch.ones(50, 19, dtype=n.dtype)
        weight[:, ::4] = 0
        fitted = fit_paint(noisy, n, view, weight)
        assert torch.isfinite(fitted.reliability).all()
        pred = fitted.body[:, None] + fitted.source(rays, gloss)
        baseline = ((clean[:, 1::4].mean(1)[:, None] - clean[:, ::4]).abs().mean())
        candidate = (pred[:, ::4] - clean[:, ::4]).abs().mean()
        self.assertLess(float(candidate), float(baseline) * .33)
        torch.testing.assert_close(fitted.body, body, atol=.004, rtol=0)

    def test_rotating_probe_changes_direction_with_fixed_mean(self):
        height, width = 48, 96
        yaw = math.tau * ((torch.arange(width, dtype=self.rgb.dtype) + .5) / width - .5)
        signal = .25 + .16 * yaw.cos()
        env = signal[None, :, None].expand(height, width, 3)
        centres = self.rgb.new_tensor([[0., 0., 1.], [0., 0., -1.]])
        original, mean = probe_field(env, centres)
        rotated, rotated_mean = probe_field(env, -centres)
        torch.testing.assert_close(mean, rotated_mean)
        torch.testing.assert_close(original[0], rotated[1])
        torch.testing.assert_close(original[1], rotated[0])
        self.assertGreater(float((original[0] - original[1]).mean()), .22)
        a, rms = centre_probe(original, mean, .01)
        b, same_rms = centre_probe(rotated, mean, .01, normalizer=rms)
        torch.testing.assert_close(rms, same_rms)
        torch.testing.assert_close(a[0], b[1])

    def test_uniform_probe_has_zero_directional_signal(self):
        env = torch.full((8, 16, 3), .1, dtype=self.rgb.dtype)
        field, mean = probe_field(env, directions(32, self.rgb))
        visual, _ = centre_probe(field, mean, .02)
        torch.testing.assert_close(visual, torch.zeros_like(visual), atol=1e-12, rtol=0)


if __name__ == "__main__":
    unittest.main()
