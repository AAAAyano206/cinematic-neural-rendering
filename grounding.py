"""Local road-shadow replacement and protected display-response matching."""

import cv2 as cv
import numpy as np

from measure import LUMA, encode, linear


def ground_coordinates(shape, intrinsics, pose):
    """Intersect pixel-center rays with the fixed car coordinate plane Y=0."""
    y, x = np.indices(shape, dtype=np.float32)
    pixels = np.stack((x + .5, y + .5, np.ones_like(x)), axis=-1)
    rotation = pose[:3, :3]
    camera_center = -rotation.T @ pose[:3, 3]
    rays = pixels @ np.linalg.inv(intrinsics).T @ rotation
    valid = (rays[..., 1] < -1e-5) & (camera_center[1] > 0)
    depth = np.divide(-camera_center[1], rays[..., 1], out=np.zeros_like(x), where=valid)
    ground = camera_center[[0, 2]] + rays[..., [0, 2]] * depth[..., None]
    return ground, valid & (depth < 40)


def shadow_fields(ground, hubs, ambient_ev):
    """Soft footprint and tyre patches in road metres, shared by all views."""
    wheels = hubs[:, [0, 2]]
    midpoint = (wheels.min(axis=0) + wheels.max(axis=0)) / 2
    half_span = (wheels.max(axis=0) - wheels.min(axis=0)) / 2
    # Longitudinal offset covers the overhang between axle and bumper. The
    # two falloffs distinguish sky occlusion from the loaded tyre contact.
    outside = np.maximum(np.abs(ground - midpoint) - half_span - [.01, .54], 0)
    distance = np.sum((outside / [.33, .43]) ** 2, axis=-1)
    ambient = np.where(distance < 12, ambient_ev * np.exp(-.5 * distance), 0)
    contact = np.zeros(ground.shape[:2], np.float32)
    for wheel in wheels:
        d2 = np.sum(((ground - wheel) / [.14, .22]) ** 2, axis=-1)
        contact = np.maximum(contact, np.where(d2 < 10, np.exp(-.5 * d2), 0))
    return ambient, contact


def receiver(frame, plate, frozen, matte, tyre, box, ground, hit, hubs):
    """Admit only the inherited road shadow, away from visible car content."""
    p = plate.astype(np.float32)
    b = frozen.astype(np.float32)
    f = frame.astype(np.float32)
    denom = np.sum(p * p, axis=-1).clip(1)
    fit = np.clip(np.sum(p * b, axis=-1) / denom, 0, 1)
    residual = np.abs(b - fit[..., None] * p).max(axis=-1)
    x0, y0, x1, y1 = box
    y, x = np.ogrid[:frame.shape[0], :frame.shape[1]]
    lo = hubs[:, [0, 2]].min(axis=0) - [.85, 1.50]
    hi = hubs[:, [0, 2]].max(axis=0) + [.85, 1.50]
    close = np.all((ground >= lo) & (ground <= hi), axis=-1)
    # A shadow-only pixel has inherited, proportional RGB loss in display
    # space. Require the same chromatic relation in the candidate to exclude
    # new content delivered by a different branch.
    candidate_fit = np.clip(np.sum(p * f, axis=-1) / denom, 0, 1)
    candidate_error = np.abs(f - candidate_fit[..., None] * p).max(axis=-1)
    safe = (
        hit & close & (x >= x0 - 60) & (x <= x1 + 60)
        & (y >= y0 + .61 * (y1 - y0)) & (y <= y1 + 45)
        & (matte < .025) & ~tyre & (fit < .983) & (residual < 1.28)
        & (candidate_error < 1.8) & (p @ LUMA > 17)
    )
    return safe


def road_depth_ev(frame, plate):
    image_y = linear(frame.astype(np.float32) / 255) @ LUMA
    plate_y = linear(plate.astype(np.float32) / 255) @ LUMA
    depth = np.log2(plate_y.clip(1 / 4096) / image_y.clip(1 / 4096))
    return depth


def composite_road(frame, support, old, ambient, contact, core_ev, mode):
    """Modify the inherited attenuation once, preserving the road texture."""
    result = frame.copy()
    if mode not in ("contact", "projection", "joint"):
        raise ValueError(f"Unknown grounding mode {mode!r}")
    # Fade the *correction*, not the entire underlying shadow. The footprint
    # sets a metric-space envelope but the inherited soft perimeter remains.
    envelope = np.clip((ambient - .10) / .94, 0, 1)
    excess = np.clip(old - ambient, 0, 1.30)
    broad_delta = -excess * envelope * (1 - contact) ** 1.7
    local_delta = contact * np.clip(core_ev - old, -.85, .75)
    if mode == "contact":
        delta = local_delta
    elif mode == "projection":
        delta = broad_delta
    else:
        delta = broad_delta + local_delta

    # Regularize the correction on road only. A rollback to zero correction
    # through the receiver's boundary avoids a stamped-out polygon on asphalt.
    delta = cv.GaussianBlur(np.where(support, delta, 0).astype(np.float32), (0, 0), 2.4)
    edge = cv.distanceTransform(support.astype(np.uint8), cv.DIST_L2, 5)
    mix = np.clip(edge / 4, 0, 1)
    delta *= mix
    write = support & (np.abs(delta) >= .025)
    rgb = linear(frame[write].astype(np.float32) / 255) * np.exp2(-delta[write, None])
    result[write] = np.rint(255 * encode(rgb)).astype(np.uint8)
    return result


def match_response(frame, paint, road_y, witness_dark_ev, max_ev=.38):
    """Adjust paint mid-shadows while preserving colour ratios and highlights."""
    scene = linear(frame.astype(np.float32) / 255)
    luma = scene @ LUMA
    core = paint > .85
    if core.sum() < 200 or road_y <= 0:
        return frame.copy(), {"pixels": int(core.sum()), "target_dark_ev": None}
    q20, q85 = np.percentile(luma[core], [20, 85])
    dark_ev = float(np.log2(max(q20, 1 / 4096) / road_y))
    gain_ev = float(np.clip(.45 * (witness_dark_ev - dark_ev), -max_ev, max_ev))
    # Truncate the toe adjustment in black and taper to zero before high
    # reflectance. No spatial blur, grain, channel remapping or painting.
    high = np.clip((q85 - luma) / max(q85 - q20, .001), 0, 1)
    toe = np.clip(luma / max(.6 * q20, .001), 0, 1)
    factor = np.exp2(gain_ev * high * toe * paint)
    support = (paint > 0) & (factor != 1)
    result = frame.copy()
    result[support] = np.rint(255 * encode(scene[support] * factor[support, None])).astype(np.uint8)
    return result, {
        "pixels": int(core.sum()),
        "target_dark_ev": float(witness_dark_ev),
        "dark_p20_ev_before": dark_ev,
        "dark_p20_ev_after": float(np.log2(max(np.percentile(
            linear(result[core].astype(np.float32) / 255) @ LUMA, 20), 1 / 4096) / road_y)),
        "gain_ev": gain_ev,
    }


def local_road_y(plate, box):
    x0, _, x1, y1 = box
    mid = (x0 + x1) // 2
    patch = plate[min(y1 + 15, 590):min(y1 + 34, 600), max(0, mid - 35):mid + 35]
    return float(np.median(linear(patch.astype(np.float32) / 255) @ LUMA))


def fuse_view(frame, plate, frozen, matte, intrinsics, pose, hubs, shot, target):
    """Run the three isolated R95 corrections and their joint candidate.

    Frame inputs are aligned uint8 OpenCV BGR. The shot provides the same
    box/window/protected_lamps fields as R93. Target values are EV with
    positive attenuation magnitudes for both road terms.
    """
    from fuse import project
    from r92 import confidence_mask, tyre_mask

    if hubs.shape != (4, 3) or not np.isfinite(hubs).all():
        raise ValueError("R95 requires four finite 3D wheel centers")
    if matte.shape != (600, 800) or not all(
        im.shape == (600, 800, 3) and im.dtype == np.uint8 for im in (frame, plate, frozen)
    ):
        raise ValueError("R95 requires aligned 800x600 BGR uint8 inputs and a 600x800 matte")
    if not 0 < target["ambient_ev"] < target["contact_ev"]:
        raise ValueError("R95 requires positive EV attenuation with ambient_ev < contact_ev")

    tyre = tyre_mask(intrinsics, pose, hubs, shot["box"])
    paint, _, _ = confidence_mask(matte, tyre, shot, shot["window"])
    lamps = np.zeros(tyre.shape, np.uint8)
    for polygon in shot["protected_lamps"]:
        cv.fillPoly(lamps, [np.asarray(polygon, np.int32)], 1)
    if abs(shot["angle"]) in (0, 180):
        # The projected front/rear paint core is dominated by hood/roof
        # reflection. Witness dark samples are from wheels and side trim.
        paint.fill(0)
    if lamps.any():
        clearance = cv.distanceTransform((lamps == 0).astype(np.uint8), cv.DIST_L2, 5)
        paint *= np.clip(clearance / 4, 0, 1)
    ground, hit = ground_coordinates(matte.shape, intrinsics, pose)
    ambient, contact = shadow_fields(ground, hubs, target["ambient_ev"])

    # Protect the whole wheel for paint. Allow road work just *below* the
    # wheel-ground plane, where the extended wheel protection also reaches.
    feet = hubs.copy()
    feet[:, 1] = 0
    feet_xy = project(feet, intrinsics, pose)
    hubs_xy = project(hubs, intrinsics, pose)
    y, x = np.ogrid[:matte.shape[0], :matte.shape[1]]
    nearest = np.argmin(
        (x[..., None] - feet_xy[:, 0]) ** 2
        + (y[..., None] - feet_xy[:, 1] + 7) ** 2,
        axis=-1,
    )
    radius = np.abs(feet_xy[:, 1] - hubs_xy[:, 1])
    wheel_bottom_guard = tyre & (y <= feet_xy[nearest, 1] + 1 + .045 * radius[nearest])
    road = receiver(frame, plate, frozen, matte, wheel_bottom_guard, shot["box"], ground, hit, hubs)
    old = road_depth_ev(frame, plate)
    road_y = local_road_y(plate, shot["box"])
    response, photo = match_response(frame, paint, road_y, target["dark_ev"])
    images = {"response": response}
    for mode in ("contact", "projection", "joint"):
        images[mode] = composite_road(frame, road, old, ambient, contact,
                                      target["contact_ev"], mode)
    images["joint"][paint > 0] = response[paint > 0]

    confirmed_tyres = (tyre & (matte >= .025)) | wheel_bottom_guard
    zones = {
        "road": road, "paint": paint > 0, "tyres": confirmed_tyres,
        "contact": road & (contact >= .37),
        "underbody": road & (ambient >= .60 * target["ambient_ev"]) & (contact < .18),
    }
    output_metrics = {}
    for mode, im in images.items():
        changed = np.any(im != frame, axis=-1)
        allowed = zones["paint"] if mode == "response" else road
        if mode == "joint":
            allowed = allowed | zones["paint"]
        outside = int((changed & ~allowed).sum())
        tyres = int((changed & confirmed_tyres).sum())
        if outside or tyres:
            raise AssertionError(f"{mode} violated its write support")
        ev = road_depth_ev(im, plate)
        output_metrics[mode] = dict(
            road_changed=int((changed & road).sum()),
            paint_changed=int((changed & zones["paint"]).sum()),
            outside_changed=outside, tyres_changed=tyres,
            underbody_ev=median_inside(ev, zones["underbody"]),
            contact_ev=median_inside(ev, zones["contact"]),
            underbody_gt_2ev=int((zones["underbody"] & (ev > 2)).sum()),
        )
    measurements = {
        "zones": {key: int(zone.sum()) for key, zone in zones.items()},
        "unchanged_scope": int((~(road | zones["paint"])).sum()),
        "contact_ground_xy": np.round(feet_xy, 2).tolist(),
        "baseline": dict(
            underbody_ev=median_inside(old, zones["underbody"]),
            contact_ev=median_inside(old, zones["contact"]),
            underbody_gt_2ev=int((zones["underbody"] & (old > 2)).sum()),
        ),
        "local_road_y_linear": road_y, "response": photo, "modes": output_metrics,
    }
    return images, measurements


def median_inside(values, roi):
    return float(np.median(values[roi])) if roi.any() else None
