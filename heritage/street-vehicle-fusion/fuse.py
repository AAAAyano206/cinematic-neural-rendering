"""R91 street exposure and contact correction, on fixed pose and silhouette."""
import cv2 as cv
import numpy as np

from measure import LUMA, edge_width, encode, linear, luma, rel_ev

SEED = 910391
IMAGE_SHAPE = (600, 800)


def disk(size):
    return cv.getStructuringElement(cv.MORPH_ELLIPSE, (size, size))


def project(points, k, pose):
    camera = points @ pose[:3, :3].T + pose[:3, 3]
    return camera @ k[:2].T / camera[:, 2, None]


def footprints(k, pose, hubs, matte):
    ground = hubs.copy()
    ground[:, 1] = 0
    centres = project(ground, k, pose)
    yy, xx = np.ogrid[:600, :800]
    broad = np.zeros_like(matte)
    tight = np.zeros_like(matte)
    anchors = []
    centre = -pose[:3, :3].T @ pose[:3, 3]
    facing_axis = 0 if abs(centre[0]) > .35 * np.linalg.norm(centre[[0, 2]]) else 2
    for (px, py), hub in zip(centres, hubs, strict=True):
        d = ((xx - px) / 15) ** 2
        line = (d < 1) & (abs(yy - py) < 11) & (matte > .7)
        if not line.any():
            continue
        # Move only the measurement anchor to the visible silhouette edge.
        # The body and wheels are never translated or warped.
        bottom = int(np.nonzero(line)[0].max())
        right_below = (yy >= bottom + 2) & (yy <= bottom + 7) & (abs(xx - px) <= 10) & (matte < .02)
        if right_below.sum() < 10:
            continue
        trusted = bool(hub[facing_axis] * centre[facing_axis] > 0 and abs(bottom - py) <= 7)
        anchors.append((float(px), float(py), bottom, right_below, trusted))
        wide = ((xx - px) / 14) ** 2 + ((yy - bottom - 3) / 5.5) ** 2
        local = ((xx - px) / 10) ** 2 + ((yy - bottom - 3) / 3.4) ** 2
        broad = np.maximum(broad, np.where(wide <= 6, np.exp(-wide / 2), 0).astype("f"))
        if trusted:
            tight = np.maximum(tight, np.where(local <= 5, np.exp(-local / 2), 0).astype("f"))
    return anchors, broad, tight


def photo_metrics(frame, core, edge_band, road_y):
    y = luma(frame)
    light = linear(frame.astype("f") / 255) @ LUMA
    q05, q50, q95 = np.percentile(light[core], (5, 50, 95))
    width, count = edge_width(y, edge_band)
    e = y - cv.GaussianBlur(y, (5, 5), .82)
    smooth = cv.GaussianBlur(y, (5, 5), 1.05)
    gy, gx = np.gradient(smooth)
    gradient = np.hypot(gx, gy)
    use = core & (gradient <= np.percentile(gradient[core], 15))
    sigma = float(1.4826 * np.median(np.abs(e[use] - np.median(e[use]))))
    return {
        "dark_ev": rel_ev(q05, road_y),
        "median_ev": rel_ev(q50, road_y),
        "highlight_ev": rel_ev(q95, road_y),
        "dark_code_p05": float(np.percentile(y[core], 5)),
        "highlight_code_p95": float(np.percentile(y[core], 95)),
        "flat_sigma_code": sigma,
        "edge_width_px": width,
        "edge_profiles": count,
    }


def camera(frame, matte, core, metrics, street_target, road_y, random, match_detail=True):
    display = frame.astype("f") / 255
    scene = linear(display)
    y = scene @ LUMA
    lo, hi = np.percentile(y[core], (5, 95))
    # Limit the correction to an exposure envelope derived from unrelated
    # witness cars. Keep tonal order and existing RGB ratios in linear space.
    lo_goal = road_y * 2 ** street_target["dark_ev"]
    hi_goal = road_y * 2 ** street_target["highlight_ev"]
    lower_ev = np.clip(rel_ev(lo_goal, lo) * .35, -.24, .40)
    upper_ev = np.clip(rel_ev(hi_goal, hi) * .30, -.35, .24)
    weight = np.clip((np.log2(y.clip(1 / 4096)) - np.log2(max(lo, 1 / 4096))) /
                     max(rel_ev(hi, lo), .5), 0, 1)
    factor = np.exp2(lower_ev + weight * (upper_ev - lower_ev))
    corrected = encode(scene * factor[..., None]) * 255

    reference_width = street_target["edge_width"]
    width = metrics["edge_width_px"]
    blur_sigma = 0.0
    if match_detail and width is not None and reference_width is not None and reference_width > width + .20:
        blur_sigma = float(np.clip(np.sqrt(reference_width**2 - width**2) / 2.563, .0, .64))
        # Renormalize inside the matte to keep street pixels out of the blur.
        mask = (matte > .65).astype("f")
        numerator = cv.GaussianBlur(corrected * mask[..., None], (5, 5), blur_sigma)
        denominator = cv.GaussianBlur(mask, (5, 5), blur_sigma)
        corrected = np.where((denominator > .1)[..., None],
                             numerator / denominator.clip(.1)[..., None], corrected)
    delta_sigma = max(street_target["body_sigma"]**2 - metrics["flat_sigma_code"]**2, 0)
    # Coverage-dependent dither, tied to the measured flat-patch residual.
    noise_sigma = float(np.clip(np.sqrt(delta_sigma) * .45, 0, .72)) if match_detail else 0.0
    noise = random.standard_normal(matte.shape, dtype=np.float32) * noise_sigma
    corrected += noise[..., None]
    amount = np.clip((matte - .35) / .6, 0, 1)
    result = frame + (corrected - frame) * amount[..., None]
    return result.clip(0, 255), {
        "shadow_gain_ev": float(lower_ev), "highlight_gain_ev": float(upper_ev),
        "blur_sigma_px": blur_sigma, "luma_dither_sigma_code": noise_sigma,
    }


def apply_contact(frame, plate_lin, current_lin, broad, tight, mode, goal, protection):
    weight = broad if mode == "stack" else tight
    support = (weight > 0) & protection
    if mode == "stack":
        # First test, with the entire term added to R82/R84's existing attenuation.
        delta_ev = np.full_like(weight, np.clip(-goal * .26, .10, .65))
    else:
        # A bounded residual accounts for inherited occlusion. If the captured
        # or composited pixel is already darker than the witness, leave it alone.
        existing_ev = np.log2(current_lin.clip(1 / 4096) / plate_lin.clip(1 / 4096))
        delta_ev = np.clip(existing_ev - goal, 0, .65)
    transmittance = np.exp2(-weight * delta_ev)
    modified = frame.copy()
    modified[support] = encode(linear(frame[support] / 255) * transmittance[support, None]) * 255
    return modified, support


def contact_metrics(image, plate_light, anchors):
    y = linear(image.astype("f") / 255) @ LUMA
    return [
        {
            "projected_x": round(px, 2), "projected_y": round(py, 2), "matte_bottom": int(bottom),
            "n": int(sample.sum()), "residual_anchor": trusted, "vs_original_road_ev": rel_ev(np.median(y[sample]), np.median(plate_light[sample])),
        }
        for px, py, bottom, sample, trusted in anchors
    ]


def supported_scene(plate, base, matte, x_bounds):
    """Receiver guard inherited from the old static pose and plate."""
    linear_plate = linear(plate.astype("f") / 255)
    base_linear = linear(base.astype("f") / 255)
    denominator = (linear_plate * linear_plate).sum(-1).clip(1e-7)
    fit = ((linear_plate * base_linear).sum(-1) / denominator).clip(0, 1)
    error = abs(base_linear - fit[..., None] * linear_plate).max(-1)
    # Only raster pixels close to the established vehicle shadow are receivers.
    old_shadow = (fit < .99) & (error < .006) & (matte < .025)
    near_old_shadow = cv.dilate(old_shadow.astype(np.uint8), disk(5)) > 0
    return x_bounds & near_old_shadow & (matte < .025) & (linear_plate @ LUMA > .004)


def fit_view(frame, base, plate, shot, geo, target, mode, rng, surface_filter=None):
    matte, k, pose, hubs = geo
    core = cv.erode((matte > .8).astype(np.uint8), disk(9)) > 0
    if core.sum() < 1000:
        raise ValueError("Projected interior is too small")
    x0, y0, x1, y1 = shot["box"]
    use = np.zeros(IMAGE_SHAPE, bool)
    use[max(y0-2, 0):min(y1+22, 600), max(x0-12, 0):min(x1+13, 800)] = True
    changed_from_plate = np.max(np.abs(frame.astype(np.int16) - plate), axis=2) > 4
    changed_from_base = np.max(np.abs(frame.astype(np.int16) - base), axis=2) > 4
    if (changed_from_plate & core).sum() < .40 * core.sum() or (changed_from_base & ~use).sum() > 1000:
        raise ValueError("The frame and the frozen vehicle pose/composite are not aligned")
    edge_band = (cv.dilate((matte > .5).astype(np.uint8), disk(5)) !=
                 cv.erode((matte > .5).astype(np.uint8), disk(5)))
    road = plate[min(y1+15, 590):min(y1+34, 600), (x0+x1)//2-35:(x0+x1)//2+35]
    road_y = float(np.median(linear(road.astype("f") / 255) @ LUMA))
    before = photo_metrics(frame, core, edge_band, road_y)
    corrected, gain = camera(frame, matte, core, before, target, road_y, rng,
                             match_detail=surface_filter is None)
    detail = {}
    if surface_filter is not None:
        corrected, detail = surface_filter(frame, corrected, shot, geo, target)
    anchors, broad, tight = footprints(k, pose, hubs, matte)
    plate_light = linear(plate.astype("f") / 255) @ LUMA
    current_light = linear(frame.astype("f") / 255) @ LUMA
    guard = supported_scene(plate, base, matte, use)
    result, road_support = apply_contact(corrected, plate_light, current_light, broad,
                                         tight, mode, target["contact_ev"], guard)
    result = np.rint(result).clip(0, 255).astype(np.uint8)
    changed = np.any(result != frame, axis=2)
    car = matte > .35
    assert not (changed & ~car & ~road_support).any()
    assert not (changed & ~use).any()
    assert not (road_support & car).any()
    return result, core, {
        "angle_deg": shot["angle"], "road_y_linear": road_y, "inside_mask_pixels": int(core.sum()),
        "car_changed_pixels": int((changed & car).sum()), "road_changed_pixels": int((changed & road_support).sum()),
        "outside_change_pixels": int((changed & ~use).sum()),
        "background_guard_pixels": int((~car & ~road_support).sum()),
        "background_guard_changed_pixels": int((changed & ~car & ~road_support).sum()),
        "source_gt4_vs_pose_composite_outside_support": int((changed_from_base & ~use).sum()),
        "camera": gain, **detail, "before": before, "after": photo_metrics(result, core, edge_band, road_y),
        "contact_before": contact_metrics(frame, plate_light, anchors),
        "contact_after": contact_metrics(result, plate_light, anchors),
    }
