"""Separate a directional residual from a pointwise colour under one lighting setup."""

from dataclasses import dataclass
import math

import torch
from torch.nn import functional as F


def linear(rgb):
    """Decode standard display sRGB into relative linear RGB."""
    return torch.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055).pow(2.4))


def srgb(rgb):
    rgb = rgb.clamp(0, 1)
    return torch.where(rgb <= .0031308, 12.92 * rgb, 1.055 * rgb.pow(1 / 2.4) - .055)


def directions(count, like):
    idx = torch.arange(count, dtype=like.dtype, device=like.device)
    y = 1 - 2 * (idx + .5) / count
    radial = (1 - y.square()).sqrt()
    phi = idx * (math.pi * (3 - math.sqrt(5)))
    return torch.stack((radial * phi.cos(), y, radial * phi.sin()), -1)


def reflect(normal, view):
    normal = F.normalize(normal, dim=-1)
    view = F.normalize(view, dim=-1)
    cosine = (normal * view).sum(-1, keepdim=True)
    ray = 2 * cosine * normal - view
    # Normal sign is irrelevant to reflection. The capped Schlick factor
    # restrains grazing-angle sensitivity to uncertain measured normals.
    gloss = (1 + 5 * (1 - cosine.abs().clamp(0, 1)).pow(5)).clamp(max=2.5)
    return ray, gloss


def angular_basis(ray, gloss, centres, sharpness):
    return (sharpness * (ray @ centres.T - 1)).softmax(-1) * gloss


def average(value, weight):
    weight = weight[..., None]
    return (value * weight).sum(1) / weight.sum(1).clamp_min(1e-8)


@dataclass
class PaintFit:
    centres: torch.Tensor
    coefficient: torch.Tensor
    body: torch.Tensor
    source_mean: torch.Tensor
    reliability: torch.Tensor
    sharpness: float

    def basis(self, ray, gloss):
        return angular_basis(ray, gloss, self.centres, self.sharpness)

    def source(self, ray, gloss):
        return self.basis(ray, gloss) @ self.coefficient


def fit_paint(rgb, normals, views, weight, count=32, sharpness=12., ridge=.015, iterations=4):
    """Robust weighted fit with a free RGB intercept for each measured point.

    Supply relative linear RGB and non-negative observation weights, with zero
    for unavailable slots. The returned body is an operational intercept under
    a zero angular mean. Absolute albedo and the constant gloss are unresolved.
    """
    rays, gloss = reflect(normals[:, None], views)
    return fit_angular(rgb, rays, gloss, weight, count, sharpness, ridge, iterations)


def fit_angular(rgb, rays, gloss, weight, count=32, sharpness=12., ridge=.015, iterations=4):
    """Fit supplied unit directions so reflection can be compared with view direction."""
    centres = directions(count, rgb)
    design = angular_basis(rays, gloss, centres, sharpness)
    # Remove the angularly constant colour mode before eliminating intercepts.
    design -= gloss / count
    idx = weight > 0
    measured = rgb[idx]
    active = weight
    penalty = torch.eye(count, device=rgb.device, dtype=rgb.dtype) * ridge
    for _ in range(iterations):
        design_mean = average(design, active)
        rgb_mean = average(rgb, active)
        scale = active[idx].sqrt()
        centered = (design - design_mean[:, None])[idx] * scale[:, None]
        target = (measured - rgb_mean[:, None].expand_as(rgb)[idx]) * scale[:, None]
        gram = centered.T @ centered
        # Scale ridge by average lobe support. Zero support still yields zero.
        prior = penalty * (gram.trace() / count).clamp_min(1e-5)
        coefficient = torch.linalg.solve(gram + prior, centered.T @ target)
        coefficient -= coefficient.mean(0)
        source = design @ coefficient
        body = average(rgb - source, active)
        error = (rgb - (body[:, None] + source)).abs().mean(-1)
        active = weight * (.022 / error.clamp_min(.022))
    mean_source = average(source, active)
    ray_spread = (1 - torch.linalg.vector_norm(average(rays, weight), dim=-1)).clamp_min(0)
    coverage = ((idx.sum(1) - 4) / 10).clamp(0, 1)
    diversity = (ray_spread / .09).clamp(0, 1).sqrt()
    stability = 1 / (1 + average(error[..., None], weight)[:, 0] / .045)
    confidence = coverage * diversity * stability
    return PaintFit(centres, coefficient, body, mean_source, confidence, sharpness)


def probe_field(environment, camera_centres, kappa=18.):
    """Project a top-down positive-Y camera-frame lat/long probe onto lobes.

    The source convention has +Z at the middle longitude and +Y down. Pixel
    latitude weights account for solid angle. Return lobe radiances and their
    shared sphere-wide reference mean in relative linear input units.
    """
    height, width = environment.shape[:2]
    opts = dict(device=environment.device, dtype=environment.dtype)
    lat = math.pi * ((torch.arange(height, **opts) + .5) / height - .5)
    yaw = math.tau * ((torch.arange(width, **opts) + .5) / width - .5)
    lat, yaw = torch.meshgrid(lat, yaw, indexing="ij")
    rays = torch.stack((lat.cos() * yaw.sin(), lat.sin(), lat.cos() * yaw.cos()), -1)
    omega = lat.cos().reshape(-1)
    flat = environment.reshape(-1, 3)
    mean = (flat * omega[:, None]).sum(0) / omega.sum()
    kernel = (kappa * (camera_centres @ rays.reshape(-1, 3).T - 1)).exp() * omega
    field = (kernel @ flat) / kernel.sum(1, keepdim=True).clamp_min(1e-8)
    return field, mean


def centre_probe(field, mean, strength, *, normalizer=None):
    """Remove mean RGB and align directional contrast under unknown exposure."""
    y = field.new_tensor((.2126, .7152, .0722))
    relative = field - mean
    if normalizer is None:
        normalizer = ((relative @ y).square().mean()).sqrt().clamp_min(.015)
    return relative * (strength / normalizer), normalizer
