"""Build a background-only incident proxy and fit a nonnegative paint response."""

from dataclasses import dataclass

import numpy as np


AZIMUTH_BINS = 36
ELEVATION_BINS = 18
LOBE_WIDTHS = (12.0, 24.0, 42.0)
LUMA = np.array([0.2126, 0.7152, 0.0722])
F0 = 0.04
GAIN_MAX = 2.0


def unit(vectors):
    vectors = np.asarray(vectors, dtype=float)
    norm = np.linalg.norm(vectors, axis=-1, keepdims=True)
    if np.any(~np.isfinite(norm) | (norm <= 0)):
        raise ValueError("expected finite, nonzero vectors")
    return vectors / norm


def reflect(normals, views):
    normal, view = unit(normals), unit(views)
    cosine = np.sum(normal * view, axis=1)
    return 2 * cosine[:, None] * normal - view, cosine


def to_linear(srgb):
    x = np.asarray(srgb, dtype=float) / 255
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def to_display(linear):
    x = np.clip(linear, 0, 1)
    return 255 * np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)


def world_basis(poses):
    """Use training camera geometry to estimate point of aim and gravity axis."""
    rays = unit(poses[:, :3, 2])
    projections = np.eye(3) - rays[:, :, None] * rays[:, None, :]
    center = np.linalg.solve(projections.sum(axis=0), np.einsum("nij,nj->i", projections, poses[:, :3, 3]))
    up = unit(-np.median(poses[:, :3, 1], axis=0))
    axis = np.eye(3)[np.argmin(np.abs(up))]
    east = unit(np.cross(axis, up))
    north = np.cross(east, up)
    return center, np.stack((east, up, north), axis=1)


def direction_bins(directions, basis):
    x, y, z = (unit(directions) @ basis).T
    yaw = np.arctan2(z, x)
    pitch = np.arcsin(np.clip(y, -1.0, 1.0))
    column = np.floor((yaw / (2 * np.pi) + 0.5) * AZIMUTH_BINS).astype(int) % AZIMUTH_BINS
    row = np.clip(np.floor((pitch / np.pi + 0.5) * ELEVATION_BINS).astype(int), 0, ELEVATION_BINS - 1)
    return row * AZIMUTH_BINS + column


def background_samples(rgb, depth_mm, intrinsics, pose, center):
    """RGB-D returns outside the exclusion sphere, sampled every two depth cells."""
    height, width = depth_mm.shape
    jj, ii = np.mgrid[:height:2, :width:2]
    z = depth_mm[jj, ii].ravel() / 1000.0
    x = (ii.ravel() + 0.5) * rgb.shape[1] / width
    y = (jj.ravel() + 0.5) * rgb.shape[0] / height
    valid = (z >= 0.5) & (z <= 25)
    x, y, z = x[valid], y[valid], z[valid]
    pixels = np.column_stack((x, y, np.ones(len(z))))
    local = (pixels @ np.linalg.inv(intrinsics).T) * z[:, None]
    radial = local @ pose[:3, :3].T + pose[:3, 3] - center
    outside = np.linalg.norm(radial, axis=1) >= 3.2
    return radial[outside], to_linear(rgb[y[outside].astype(int), x[outside].astype(int)])


def photo_bins(directions, rgb, basis):
    ids = direction_bins(directions, basis)
    raster = np.full((AZIMUTH_BINS * ELEVATION_BINS, 3), np.nan)
    for cell in np.unique(ids):
        raster[cell] = np.median(rgb[ids == cell], axis=0)
    return raster


@dataclass(frozen=True)
class Probe:
    vectors: np.ndarray
    area: np.ndarray
    observed: np.ndarray
    rgb: np.ndarray
    mean_luma: float
    camera_count: np.ndarray

    def sample(self, directions, cosine, width):
        """Return normalized RGB × Fresnel and angular weight on observed bins."""
        dot = np.clip(unit(directions) @ self.vectors.T, -1, 1)
        kernel = np.exp((dot - 1) / np.deg2rad(width)**2) * self.area
        direct = kernel[:, self.observed]
        direct_weight = direct.sum(axis=1)
        rgb = direct @ self.rgb / direct_weight[:, None]
        fresnel = F0 + (1 - F0) * (1 - np.clip(cosine, 0, 1))**5
        return rgb * fresnel[:, None], direct_weight / kernel.sum(axis=1)


def build_probe(camera_bins, basis):
    """Equal weight per camera in each covered direction, excluding one-camera cells."""
    samples = np.asarray(camera_bins)
    coverage = np.isfinite(samples[:, :, 0]).sum(axis=0)
    observed = coverage >= 2
    if not np.any(observed):
        raise ValueError("probe has no direction covered by two training photos")
    rgb = np.nanmedian(samples[:, observed], axis=0)
    yaw = ((np.arange(AZIMUTH_BINS) + 0.5) / AZIMUTH_BINS - 0.5) * 2 * np.pi
    elevation_edges = (np.arange(ELEVATION_BINS + 1) / ELEVATION_BINS - 0.5) * np.pi
    elevation = (elevation_edges[:-1] + elevation_edges[1:]) / 2
    yaw_grid, pitch = np.meshgrid(yaw, elevation)
    vectors = np.stack((np.cos(pitch) * np.cos(yaw_grid), np.sin(pitch),
                        np.cos(pitch) * np.sin(yaw_grid)), axis=-1).reshape(-1, 3)
    area = np.repeat(np.diff(np.sin(elevation_edges)), AZIMUTH_BINS)
    mean_luma = float(np.average(rgb @ LUMA, weights=area[observed]))
    if not np.isfinite(mean_luma) or mean_luma <= 0:
        raise ValueError("probe does not have a positive mean brightness")
    return Probe(vectors @ basis.T, area, observed, rgb / mean_luma, mean_luma, coverage)


def track_means(values, tracks, weights, count):
    totals = np.bincount(tracks, weights, minlength=count)
    summed = np.column_stack(
        [np.bincount(tracks, weights * channel, minlength=count) for channel in values.T]
    )
    return summed / np.where(totals > 0, totals, 1.0)[:, None]


@dataclass(frozen=True)
class Response:
    base: np.ndarray
    gain: float
    train_mse: float

    def components(self, tracks, features):
        return self.base[tracks], self.gain * features


def fit_response(tracks, rgb, feature, weights, count):
    """Profile out nonnegative RGB intercepts, then solve a bounded one-variable fit."""
    mean_rgb = track_means(rgb, tracks, weights, count)
    mean_x = track_means(feature, tracks, weights, count)
    centered_rgb = rgb - mean_rgb[tracks]
    centered_x = feature - mean_x[tracks]
    weights = weights[:, None]
    curvature = np.sum(weights * centered_x**2)
    covariance = np.sum(weights * centered_x * centered_rgb)
    totals = np.bincount(tracks, weights[:, 0], minlength=count)[:, None]

    def half_gradient(gain):
        intercept_violation = np.maximum(gain * mean_x - mean_rgb, 0)
        return curvature * gain - covariance + np.sum(totals * mean_x * intercept_violation)

    if half_gradient(0.0) >= 0:
        gain = 0.0
    elif half_gradient(GAIN_MAX) <= 0:
        gain = GAIN_MAX
    else:
        low, high = 0.0, GAIN_MAX
        for _ in range(48):
            middle = (low + high) / 2
            if half_gradient(middle) > 0:
                high = middle
            else:
                low = middle
        gain = (low + high) / 2
    base = np.maximum(mean_rgb - gain * mean_x, 0.0)
    mse = np.sum(weights * ((base[tracks] + gain * feature) - rgb)**2) / (3 * weights.sum())
    return Response(base, gain, float(mse))
