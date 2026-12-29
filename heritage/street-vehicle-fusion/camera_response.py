"""Locally match camera edge spread and project diffuse road occlusion."""
from math import pi, sqrt

import cv2 as cv
import numpy as np

from grounding import ground_coordinates
from measure import LUMA, edge_width, encode, linear, luma, spot

GAUSSIAN_RISE = 2.5631


def smoothstep(values, low, high):
    t = np.clip((values - low) / (high - low), 0, 1)
    return t * t * (3 - 2 * t)


def rectangle_view_factor(ground, lo, hi, height):
    """Cosine-weighted fraction of sky blocked by a horizontal rectangle."""
    x0, z0 = np.moveaxis(lo - ground, -1, 0)
    x1, z1 = np.moveaxis(hi - ground, -1, 0)

    def corner(x, z):
        rx = np.hypot(x, height)
        rz = np.hypot(z, height)
        return (x / rx * np.arctan2(z, rx) + z / rz * np.arctan2(x, rz)) / (2 * pi)

    return np.clip(corner(x1, z1) - corner(x0, z1) -
                   corner(x1, z0) + corner(x0, z0), 0, 1)


def projected_shadow(ground, hubs, ambient_ev, contact_ev):
    """Estimate road transmittance from an underbody and four tyre contacts."""
    wheels = hubs[:, [0, 2]]
    lo = wheels.min(axis=0) + [.12, -.75]
    hi = wheels.max(axis=0) + [-.12, .75]
    near = rectangle_view_factor(ground, lo, hi, .30)
    far = rectangle_view_factor(ground, lo, hi, .75)
    ambient = 1 - (1 - 2 ** -ambient_ev) * (.70 * near + .30 * far)
    contact = np.zeros(ground.shape[:2], dtype=np.float32)
    for wheel in wheels:
        d2 = np.sum(((ground - wheel) / [.13, .18]) ** 2, axis=-1)
        contact = np.maximum(contact, np.exp(-.5 * d2))
    transmission = ambient + (np.minimum(ambient, 2 ** -contact_ev) - ambient) * contact
    return transmission, ambient, contact


def proportional_loss(frame, plate):
    """Return display-space loss and distance from a darkened plate colour."""
    p = plate.astype(np.float32)
    f = frame.astype(np.float32)
    denominator = np.maximum(np.sum(p * p, axis=-1), 1)
    ratio = np.clip(np.sum(p * f, axis=-1) / denominator, 0, 1)
    error = np.abs(f - p * ratio[..., None]).max(axis=-1)
    return 1 - ratio, error


def edge_regions(matte, hubs_xy, feet_xy, lamps):
    """Fixed contour and protected detail at the projected view."""
    binary = (matte > .5).astype(np.uint8)
    inside = cv.distanceTransform(binary, cv.DIST_L2, 5)
    outside = cv.distanceTransform(1 - binary, cv.DIST_L2, 5)
    yy, xx = np.ogrid[:matte.shape[0], :matte.shape[1]]
    tyres = np.zeros(matte.shape, bool)
    for (x, y), (_, bottom) in zip(hubs_xy, feet_xy, strict=True):
        r = max(6, bottom - y)
        tyres |= (((xx - x) / (1.33 * r)) ** 2 + ((yy - y) / (1.12 * r)) ** 2 <= 1
                  ) & (yy <= bottom + 2)
    lamp_space = np.zeros(matte.shape, np.uint8)
    for polygon in lamps:
        cv.fillPoly(lamp_space, [np.asarray(polygon, np.int32)], 1)
    lamp_space = cv.dilate(lamp_space, cv.getStructuringElement(cv.MORPH_ELLIPSE, (7, 7)))
    return inside, outside, tyres, lamp_space.astype(bool)


def road_shadow(frame, plate, frozen, matte, ground, hit, hubs, box, tyres,
                inside, lamp_mask, ambient_ev, contact_ev):
    transmission, ambient, contact = projected_shadow(ground, hubs, ambient_ev, contact_ev)
    inherited_loss, inherited_error = proportional_loss(frozen, plate)
    _, current_error = proportional_loss(frame, plate)
    yy, xx = np.ogrid[:matte.shape[0], :matte.shape[1]]
    x0, y0, x1, y1 = box
    scale = max(1, y1 - y0)
    horizontal_gap = np.maximum(x0 - xx, xx - x1)
    crop_falloff = ((1 - smoothstep(horizontal_gap, .08 * scale, .56 * scale))
                    * smoothstep(yy, y0 + .55 * scale, y0 + .73 * scale)
                    * (1 - smoothstep(yy - y1, .13 * scale, .53 * scale)))
    wheel_min = hubs[:, [0, 2]].min(axis=0)
    wheel_max = hubs[:, [0, 2]].max(axis=0)
    plane_gap = np.maximum(np.maximum(wheel_min - ground, ground - wheel_max), 0)
    aperture = 1 - smoothstep(plane_gap / [1.55, 2.0], .74, 1).max(axis=-1)
    # A dark bumper recess may resemble a dimmed road pixel. Exclude every
    # such hole above the last supported surface in nearby image columns.
    footprint = cv.dilate((matte > .09).astype(np.uint8), np.ones((1, 9), np.uint8))
    silhouette_bottom = np.max(np.where(footprint, yy, -10), axis=0)
    lower_clearance = yy - silhouette_bottom
    silhouette_guard = smoothstep(lower_clearance, .5, 5.5)
    # Road estimation is admitted by the original and current colour, or an
    # exact match to the plate. The fixed matte excludes mixed edge pixels.
    confidence = ((1 - smoothstep(inherited_error, .7, 2.75))
                  * (1 - smoothstep(current_error, .8, 2.75)))
    eligible = hit & (crop_falloff > 0) & (matte < .09) & (~tyres | (inside == 0)) & ~lamp_mask
    strength = (confidence * eligible * crop_falloff * aperture * silhouette_guard
                * (1 - smoothstep(matte, .015, .09)))
    # Blend the model into the inherited soft perimeter instead of stamping a
    # new edge at the write boundary. The same field modulates all channels.
    boundary = cv.GaussianBlur((strength > 0).astype(np.float32), (0, 0), 1.25)
    strength *= smoothstep(boundary, .18, .82)
    old_ev = exposure_depth(frame, plate)
    model_ev = np.maximum(-np.log2(transmission),
                          contact_ev * smoothstep(contact, .035, .35))
    # Keep the existing tyre creases dark. Limit broad lift and preserve some
    # inherited penumbra because the directional illumination is unobserved.
    max_lift = .82 - .75 * smoothstep(contact, .045, .30)
    delta = np.clip(model_ev - old_ev, -max_lift, .55)
    mix = .87 * strength * smoothstep(np.maximum(1 - transmission, inherited_loss), .018, .085)
    delta *= mix
    change = np.abs(delta) > .008
    result = frame.copy()
    f_linear = linear(frame[change].astype(np.float32) / 255)
    result[change] = np.rint(255 * encode(f_linear * np.exp2(-delta[change, None]))).astype(np.uint8)
    zones = {
        "contact": eligible & (strength > .24) & (contact >= .26),
        "between_wheels": eligible & (strength > .35) & (ambient <= .76) & (contact < .08),
        "inherited_outer": eligible & (strength > .35) & (ambient >= .79) & (inherited_loss > .12),
    }
    return result, change, zones


def witness_edge(plate, coords):
    allowed = np.zeros(plate.shape[:2], bool)
    spot(allowed, coords["edge"])[:] = True
    width, count = edge_width(luma(plate), allowed)
    return width, count


def edge_camera(frame, plate, matte, inside, outside, protect, target_width):
    probe = (inside < 3.5) & (outside < 3.5) & ~protect
    band = (inside < 8) & (outside < 3) & ~protect & (matte > .015)
    y = luma(frame)
    width, count = edge_width(y, probe)
    sigma = 0.0 if width is None else min(
        .92, sqrt(max(0, target_width ** 2 - width ** 2)) / GAUSSIAN_RISE
    )

    display = frame.astype(np.float32)
    med = cv.medianBlur(frame, 5).astype(np.float32)
    residual = y - luma(med)
    # Only trim narrow outliers. Blending a full median along the edge would
    # round folds and spill dark paint over a well-defined sky-body contour.
    fine = y - cv.GaussianBlur(y, (0, 0), .75)
    narrow = (np.sign(fine) == np.sign(residual))
    impulse_weight = (smoothstep(np.minimum(abs(fine) * 1.7, abs(residual)), 5, 23)
                      * smoothstep(np.minimum(inside, 6), .7, 2.4)
                      * (1 - smoothstep(inside, 4.5, 8))
                      * band * narrow * .82)
    clipped = np.clip(med - display, -31, 31)
    cleaned = display + impulse_weight[..., None] * clipped

    if sigma > .15:
        # Convolve the foreground signal relative to the aligned plate. A
        # direct convolution of the composite would blur the real background.
        plate_linear = linear(plate.astype(np.float32) / 255)
        signal = linear(cleaned / 255) - plate_linear
        blur = cv.GaussianBlur(signal, (0, 0), sigma)
        blurred = encode(plate_linear + blur) * 255
        weight = (1 - smoothstep(inside, 2.2, 6.5)) * (1 - smoothstep(outside, .9, 3))
        weight *= band
        cleaned += weight[..., None] * (blurred - cleaned)

    output = frame.copy()
    output[band] = np.rint(np.clip(cleaned[band], 0, 255)).astype(np.uint8)
    post_width, post_count = edge_width(luma(output), probe)
    return output, band, {
        "before_width_px": width, "before_profiles": count,
        "after_width_px": post_width, "after_profiles": post_count,
        "additional_sigma_px": sigma, "impulse_pixels": int((impulse_weight > .01).sum()),
    }


def exposure_depth(frame, plate):
    plate_y = linear(plate.astype(np.float32) / 255) @ LUMA
    frame_y = linear(frame.astype(np.float32) / 255) @ LUMA
    return np.log2(np.maximum(plate_y, 1 / 4096) / np.maximum(frame_y, 1 / 4096))


def fuse(frame, plate, frozen, matte, intrinsics, pose, hubs, box, lamps,
         width_px, ambient_ev, contact_ev):
    """Return ground-only, camera-only and joint images on the same baseline."""
    from fuse import project

    feet = hubs.copy()
    feet[:, 1] = 0
    inside, outside, tyres, lamp_mask = edge_regions(
        matte, project(hubs, intrinsics, pose), project(feet, intrinsics, pose), lamps
    )
    ground, hit = ground_coordinates(matte.shape, intrinsics, pose)
    shadow, road_write, zones = road_shadow(
        frame, plate, frozen, matte, ground, hit, hubs, box, tyres,
        inside, lamp_mask, ambient_ev, contact_ev,
    )
    camera, camera_write, photo = edge_camera(
        frame, plate, matte, inside, outside, tyres | lamp_mask, width_px,
    )
    joint = shadow.copy()
    joint[camera_write] = camera[camera_write]
    images = {"ground": shadow, "camera": camera, "joint": joint}
    guards = {
        "outside": ~(road_write | camera_write),
        "wheel_core": tyres & (matte > .09),
        "lamps": lamp_mask,
        "body_core": inside >= 8,
    }
    for name, out in images.items():
        delta = np.any(out != frame, axis=-1)
        assert all(not np.any(delta & guard) for guard in guards.values()), name
    return images, dict(zones, **guards, road_write=road_write, camera_write=camera_write), photo
