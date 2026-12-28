"""Depth-checked photometry for posed RGB-D observations of one object."""

from __future__ import annotations

import cv2
import numpy as np


def unproject(xy, depth, intrinsics, camera_to_world):
    """Unproject camera-Z depth using RGB coordinates with half-pixel centers."""
    rays = np.column_stack((xy, np.ones(len(xy)))) @ np.linalg.inv(intrinsics).T
    return (rays * depth[:, None]) @ camera_to_world[:3, :3].T + camera_to_world[:3, 3]


def project(points, intrinsics, camera_to_world):
    world_to_camera = np.linalg.inv(camera_to_world)
    camera = points @ world_to_camera[:3, :3].T + world_to_camera[:3, 3]
    homogeneous = camera @ intrinsics.T
    with np.errstate(divide="ignore", invalid="ignore"):
        xy = homogeneous[:, :2] / homogeneous[:, 2, None]
    return xy, camera[:, 2]


def depth_nearest(depth, xy, rgb_wh):
    """Sample the nearest low-resolution depth cell containing each RGB ray."""
    height, width = depth.shape
    scale = np.array([width, height]) / rgb_wh
    inside = np.isfinite(xy).all(axis=1) & (xy >= 0).all(axis=1) & (xy < rgb_wh).all(axis=1)
    cell = np.floor(np.where(inside[:, None], xy, 0) * scale).astype(int)
    values = depth[cell[:, 1], cell[:, 0]]
    return np.where(inside, values, np.nan)


def lift_region(depth, polygon, intrinsics, camera_to_world, rgb_wh, stride=2, local_span=0.12):
    """Lift a regular grid of interior depth cells and reject depth edges."""
    height, width = depth.shape
    scale = np.asarray(rgb_wh, dtype=float) / [width, height]
    mask = np.zeros(depth.shape, np.uint8)
    polygon_depth = np.round((np.asarray(polygon) / scale - 0.5) * 256).astype(np.int32)
    cv2.fillConvexPoly(mask, polygon_depth, 1, shift=8)
    mask = cv2.erode(mask, np.ones((3, 3), np.uint8))
    neighborhood = np.ones((3, 3), np.uint8)
    variation = cv2.dilate(depth, neighborhood) - cv2.erode(depth, neighborhood)
    yy, xx = np.indices(depth.shape)
    valid = (mask > 0) & (xx % stride == 0) & (yy % stride == 0)
    valid &= np.isfinite(depth) & (depth > 0) & (variation <= local_span)
    xy = np.column_stack((xx[valid] + 0.5, yy[valid] + 0.5)) * scale
    return xy, unproject(xy, depth[valid], intrinsics, camera_to_world)


def match_rays(points, reference_xy, reference_k, reference_pose, target_depth, target_k,
               target_pose, rgb_wh):
    """Return geometric residuals for one source point in the other camera."""
    xy, predicted_z = project(points, target_k, target_pose)
    observed_z = depth_nearest(target_depth, xy, rgb_wh)
    target_world = unproject(xy, observed_z, target_k, target_pose)
    roundtrip_xy, roundtrip_z = project(target_world, reference_k, reference_pose)
    valid = (observed_z > 0) & (predicted_z > 0) & (roundtrip_z > 0)
    left = reference_pose[:3, 3] - points
    right = target_pose[:3, 3] - points
    dot = (left * right).sum(axis=1) / (np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1))
    angle = np.rad2deg(np.arccos(np.clip(dot, -1, 1)))
    return xy, valid, np.abs(predicted_z - observed_z), np.linalg.norm(roundtrip_xy - reference_xy, axis=1), angle


def linear_luminance(bgr):
    """Approximate display-linear luminance of a decoded sRGB JPEG."""
    code = bgr.astype(np.float32) / 255
    linear = np.where(code <= 0.04045, code / 12.92, ((code + 0.055) / 1.055) ** 2.4)
    return linear @ np.array([0.0722, 0.7152, 0.2126], dtype=np.float32)


def sample_luminance(luminance, xy):
    coords = (np.asarray(xy) - 0.5).astype(np.float32)
    if len(coords) == 0:
        return np.empty(0, np.float32)
    # OpenCV remap limits each array dimension to fewer than 32767 elements.
    batches = []
    for batch in np.array_split(coords, 1 + len(coords) // 16000):
        x, y = batch.T[:, :, None]
        samples = cv2.remap(luminance, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        batches.append(samples[:, 0])
    return np.concatenate(batches)


def additive_split(values, diffuse_fraction):
    """Split a nonnegative brightness track into constant and free residual terms."""
    values = np.asarray(values, dtype=float)
    if (values.ndim != 1 or not len(values) or not np.isfinite(values).all()
            or np.any(values < 0) or not 0 <= diffuse_fraction <= 1):
        raise ValueError("expected a finite nonnegative brightness track and fraction in [0, 1]")
    fixed = diffuse_fraction * values.min()
    return float(fixed), values - fixed
