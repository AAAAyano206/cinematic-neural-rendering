"""Nonnegative view-dependent decomposition of linear RGB surface tracks."""

from dataclasses import dataclass

import numpy as np


def unit(vectors):
    vectors = np.asarray(vectors, dtype=float)
    norm = np.linalg.norm(vectors, axis=-1, keepdims=True)
    if np.any(~np.isfinite(norm) | (norm <= 0)):
        raise ValueError("directions must be finite and nonzero")
    return vectors / norm


def reflect(normals, views):
    """Mirror response for outward normals and directions toward the camera."""
    n, v = unit(normals), unit(views)
    cosine = np.sum(n * v, axis=-1, keepdims=True)
    return 2 * cosine * n - v, cosine[:, 0]


def sphere_directions(count=32):
    index = np.arange(count, dtype=float) + 0.5
    z = 1 - 2 * index / count
    phase = np.pi * (3 - np.sqrt(5)) * index
    radius = np.sqrt(1 - z**2)
    return np.column_stack((radius * np.cos(phase), radius * np.sin(phase), z))


def lobe_features(directions, cosine, anchors, width_deg=24.0, f0=0.04):
    """Sample a nonnegative smooth incident field and apply Schlick Fresnel."""
    dot = np.clip(unit(directions) @ unit(anchors).T, -1.0, 1.0)
    if not 0 < width_deg < 90 or not 0 < f0 <= 1:
        raise ValueError("width and Fresnel intercept are outside their physical ranges")
    spread = np.deg2rad(width_deg)
    lobe = np.exp((dot - dot.max(axis=1, keepdims=True)) / spread**2)
    fresnel = f0 + (1 - f0) * (1 - np.clip(cosine, 0, 1))**5
    return lobe / lobe.sum(axis=1, keepdims=True) * fresnel[:, None]


def track_means(values, tracks, weights, count):
    totals = np.bincount(tracks, weights, minlength=count)
    sums = np.zeros((count, values.shape[1]), dtype=float)
    for channel in range(values.shape[1]):
        sums[:, channel] = np.bincount(tracks, weights * values[:, channel], minlength=count)
    return sums / np.maximum(totals[:, None], np.finfo(float).tiny), totals


@dataclass(frozen=True)
class PaintSplit:
    fixed: np.ndarray
    field: np.ndarray
    supported: np.ndarray
    steps: int

    def components(self, tracks, features):
        if not np.all(self.supported[tracks]):
            raise ValueError("prediction needs a fixed term learned for every track")
        return self.fixed[tracks], features @ self.field


def fit_split(tracks, rgb, features, weights, track_count, *, ridge=0.001, iterations=1200):
    """Fit nonnegative fixed RGB per track and a shared nonnegative directional field.

    Profile out the nonnegative intercept exactly at each projected-gradient step.
    The ridge penalty scales with total sample weight. Track ids need not be dense.
    """
    tracks = np.asarray(tracks)
    weights, rgb, features = (np.asarray(x, dtype=float) for x in (weights, rgb, features))
    if (tracks.ndim != 1 or tracks.dtype.kind not in "iu" or not len(tracks)
            or tracks.min() < 0 or tracks.max() >= track_count
            or rgb.shape != (len(tracks), 3) or weights.shape != tracks.shape
            or features.ndim != 2 or len(features) != len(tracks) or not features.shape[1]
            or any(np.any(~np.isfinite(x) | (x < 0)) for x in (weights, rgb, features))
            or not weights.sum() or ridge <= 0 or iterations < 1):
        raise ValueError("expected valid nonnegative weighted RGB tracks and features")
    mean_rgb, totals = track_means(rgb, tracks, weights, track_count)
    mean_x, _ = track_means(features, tracks, weights, track_count)
    all_xx = (features.T * weights) @ features
    centered_x = features - mean_x[tracks]
    gram = (centered_x.T * weights) @ centered_x
    regularization = ridge * weights.sum()
    gram += regularization * np.eye(features.shape[1])
    rhs = (centered_x.T * weights) @ (rgb - mean_rgb[tracks])
    lipschitz = np.linalg.eigvalsh(all_xx)[-1] + regularization
    field = accelerated = np.zeros((features.shape[1], 3))
    momentum = 1.0
    for step in range(1, iterations + 1):
        below_zero = np.maximum(mean_x @ accelerated - mean_rgb, 0)
        gradient = gram @ accelerated - rhs + mean_x.T @ (totals[:, None] * below_zero)
        updated = np.maximum(accelerated - gradient / lipschitz, 0)
        if np.max(np.abs(updated - field)) <= 1e-9:
            field = updated
            break
        next_momentum = (1 + np.sqrt(1 + 4 * momentum**2)) / 2
        accelerated = updated + (momentum - 1) / next_momentum * (updated - field)
        field = updated
        momentum = next_momentum
    return PaintSplit(np.maximum(mean_rgb - mean_x @ field, 0), field, totals > 0, step)
