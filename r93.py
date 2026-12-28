"""R93 same-view reprojection guards and transfer on the frozen R92 frame."""
import cv2 as cv
import numpy as np

from fuse import disk
from measure import LUMA, encode, linear, luma, rel_ev
import r92


def split(sheet):
    height, width = sheet.shape[:2]
    for row in range(3):
        for col in range(2):
            y0, y1 = round(row * height / 3), round((row + 1) * height / 3)
            x0, x1 = round(col * width / 2), round((col + 1) * width / 2)
            yield cv.resize(sheet[y0:y1, x0:x1], (800, 600), interpolation=cv.INTER_LANCZOS4)


def permitted_source(image, matte, reg):
    """Initialize a local foreground solve from projected measured geometry."""
    warped = cv.warpAffine(matte, reg, (800, 600), flags=cv.INTER_LINEAR)
    body = (warped > .55).astype(np.uint8)
    wide = cv.dilate(body, disk(25)).astype(bool)
    likely = cv.dilate(body, disk(9)).astype(bool)
    core = cv.erode(body, disk(25)).astype(bool)
    classes = np.full(body.shape, cv.GC_BGD, np.uint8)
    classes[wide] = cv.GC_PR_BGD
    classes[likely] = cv.GC_PR_FGD
    classes[core] = cv.GC_FGD
    cv.grabCut(image, classes, None, np.zeros((1, 65), np.float64),
               np.zeros((1, 65), np.float64), 2, cv.GC_INIT_WITH_MASK)
    estimated = (classes == cv.GC_FGD) | (classes == cv.GC_PR_FGD)
    # Use the intersection. Geometry fixes the target outline, while the
    # estimated source object prevents admitting adjacent generated background.
    return cv.erode((estimated & (body > 0)).astype(np.uint8), disk(9))


def match_photo(surface, baseline, paint, glass, plate, box, photo_target):
    """Match relative exposure within the same car and roll off excessive gloss."""
    scene = linear(np.clip(surface, 0, 255).astype("f") / 255)
    base_light = linear(baseline.astype("f") / 255) @ LUMA
    y = scene @ LUMA
    x0, _, x1, y1 = box
    road = plate[min(y1+15,590):min(y1+34,600), (x0+x1)//2-35:(x0+x1)//2+35]
    road_y = float(np.median(linear(road.astype("f") / 255) @ LUMA))
    observed_dark = np.percentile(y[paint], 15)
    observed_glint = np.percentile(y[paint], 95)
    floor = np.percentile(base_light[paint], 15)
    high = np.percentile(base_light[paint], 95)
    shadow_gain = np.clip(.53 * rel_ev(floor, observed_dark), -.15, .52)
    highlight_target = np.sqrt(high * road_y * 2 ** photo_target["highlight_ev"])
    high_gain = np.clip(.36 * rel_ev(highlight_target, observed_glint), -.43, .13)
    mix = np.clip((np.log2(y.clip(1/4096)) - np.log2(max(float(observed_dark), 1/4096))) /
                  max(rel_ev(observed_glint, observed_dark), .5), 0, 1)
    gain = shadow_gain * (1 - mix) + high_gain * mix
    gain[glass] = np.clip(gain[glass], -.24, .18)
    corrected = encode(scene * np.exp2(gain[..., None])) * 255
    return corrected, {"paint_shadow_gain_ev": float(shadow_gain),
                       "paint_reflection_gain_ev": float(high_gain),
                       "road_y_linear": road_y}


def combine(baseline, plate, surface, support, shot, matte, k, pose, hubs, outline,
            protected_parts, target, strength):
    protected = r92.tyre_mask(k, pose, hubs, shot["box"])
    paint, glass, _ = r92.confidence_mask(matte, protected, shot, outline)
    lamps = np.zeros(matte.shape, np.uint8)
    lamp_weight = np.ones(matte.shape, np.float32)
    if protected_parts:
        cv.fillPoly(lamps, [np.asarray(polygon, np.int32) for polygon in protected_parts], 1)
        lamp_margin = cv.distanceTransform(1 - lamps, cv.DIST_L2, 5)
        lamp_weight = np.clip(lamp_margin / 5, 0, 1)
    inner = cv.distanceTransform((matte > .96).astype(np.uint8), cv.DIST_L2, 5)
    take = np.clip((inner - 2) / 7, 0, 1) * support
    medium = np.maximum(.88 * paint, .98 * glass)
    soft = cv.GaussianBlur(take, (5, 5), 1.1) * (take > 0)
    amount = np.clip(soft * medium * strength * lamp_weight, 0, 1)
    visible_paint = (paint > .55) & (take > .5) & (glass < .05)
    visible_glass = (glass > .5) & (take > .5)
    if visible_paint.sum() < 100:
        raise ValueError("Too few depth-visible paint pixels for photo matching")
    matched, photo = match_photo(surface, baseline, visible_paint, visible_glass, plate,
                                 shot["box"], target)
    restricted = matte > .90
    baseline_y = luma(baseline)
    floor_y = float(np.percentile(baseline_y[restricted], 5))
    merged = baseline + amount[..., None] * (matched - baseline)
    # Prevent edited shadows from introducing new crush while retaining dark
    # pixels that were already below the percentile in the same-car input.
    new_floor = np.minimum(baseline_y, floor_y - 1.0)
    lift = np.clip(new_floor - luma(merged), 0, 18) * np.clip(amount / .15, 0, 1)
    result = np.rint(merged + lift[..., None]).clip(0, 255).astype(np.uint8)
    changed = np.any(result != baseline, axis=2)
    x0, y0, x1, y1 = shot["box"]
    box_mask = np.zeros(changed.shape, bool)
    box_mask[y0:y1+1, x0:x1+1] = True
    assert not (changed & ~box_mask).any()
    assert not (changed & protected).any()
    assert not (changed & (amount <= 0)).any()
    assert not (changed & (lamps > 0)).any()
    summary = {
        "point_and_source_support_pixels": int(support.sum()),
        "weighted_transfer_pixels": int((amount > .01).sum()),
        "transferred_glass_pixels": int((visible_glass & changed).sum()),
        "box_outside_pixels": int((~box_mask).sum()),
        "box_outside_changed_pixels": int((changed & ~box_mask).sum()),
        "outside_vehicle_changed_pixels": int((changed & ~restricted).sum()),
        "protected_wheel_changed_pixels": int((changed & protected).sum()),
        "protected_lamp_changed_pixels": int((changed & (lamps > 0)).sum()),
        "changed_pixels": int(changed.sum()),
        "baseline_body_dark_code_p05": float(np.percentile(luma(baseline)[restricted], 5)),
        "output_body_dark_code_p05": float(np.percentile(luma(result)[restricted], 5)),
        "baseline_body_bright_code_p95": float(np.percentile(luma(baseline)[restricted], 95)),
        "output_body_bright_code_p95": float(np.percentile(luma(result)[restricted], 95)),
        **photo,
    }
    assert summary["outside_vehicle_changed_pixels"] == 0
    return result, summary
