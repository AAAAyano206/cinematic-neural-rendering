"""R92 bounded texture correction and part support masks."""
import cv2 as cv
import numpy as np

from fuse import project
from measure import luma

YY, XX = np.ogrid[:600, :800]


def tyre_mask(k, pose, hubs, box):
    centres = project(hubs, k, pose)
    rim_direction = np.array([0, .31, 0], dtype=np.float32)
    radii = abs(project(hubs + rim_direction, k, pose)[:, 1] - centres[:, 1])
    centre = -pose[:3, :3].T @ pose[:3, 3]
    near_fraction = abs(centre[0]) / np.linalg.norm(centre[[0, 2]])
    visibility_axis = 0 if near_fraction > .35 else 2
    keep = np.zeros((600, 800), bool)
    x0, y0, x1, y1 = box
    for (x, y), radius, hub in zip(centres, radii, hubs, strict=True):
        if hub[visibility_axis] * centre[visibility_axis] <= 0:
            continue
        rx = max(radius * (.63 + .52 * near_fraction), 13.0) + 5
        ry = radius * 1.11 + 5
        if x0 - 4 <= x <= x1 + 4 and y0 <= y <= y1 + 4:
            keep |= ((XX - x) / rx) ** 2 + ((YY - y) / ry) ** 2 <= 1.0
    return keep


def confidence_mask(matte, wheel, shot, outline):
    """Stay on the vehicle. Protect wheel geometry and front/rear lamps and grilles."""
    x0, y0, x1, y1 = shot["box"]
    inner = cv.distanceTransform((matte > .90).astype(np.uint8), cv.DIST_L2, 5)
    weight = np.clip((inner - 1.3) / 4.0, 0, 1)
    glass = np.zeros(weight.shape, np.uint8)
    cv.fillPoly(glass, [np.asarray(outline, np.int32)], 1)
    glass_inner = cv.distanceTransform(glass, cv.DIST_L2, 5)
    glass_weight = np.clip((glass_inner - 1.0) / 2.5, 0, 1)
    near_perimeter = np.clip((9 - glass_inner) / 6, 0, 1) * glass_weight
    paint = weight * (glass == 0)
    if abs(shot["angle"]) in (0, 180):
        fascia = np.clip((y0 + .61 * (y1 - y0) - YY) / 12.0, 0, 1)
        paint *= fascia
    elif abs(shot["angle"]) in (45, 135):
        # The left end of the front three-quarter view and the right
        # end of the rear three-quarter view carry fine lamp and grille details.
        if abs(shot["angle"]) == 45:
            fascia = np.clip((XX - (x0 + .13 * (x1 - x0))) / 23.0, 0, 1)
        else:
            fascia = np.clip(((x1 - .10 * (x1 - x0)) - XX) / 23.0, 0, 1)
        paint *= np.where(YY > y0 + .56 * (y1-y0), fascia, 1)
    paint[wheel] = 0
    glass_weight[wheel] = near_perimeter[wheel] = 0
    return paint, glass_weight * weight, near_perimeter * weight


def topology(y):
    smooth = cv.GaussianBlur(y, (0, 0), 1.55)
    dx = cv.Sobel(smooth, cv.CV_32F, 1, 0, scale=.125)
    dy = cv.Sobel(smooth, cv.CV_32F, 0, 1, scale=.125)
    a = cv.GaussianBlur(dx * dx, (0, 0), 2.4)
    b = cv.GaussianBlur(dy * dy, (0, 0), 2.4)
    cross = cv.GaussianBlur(dx * dy, (0, 0), 2.4)
    energy = a + b
    coherence = np.sqrt((a-b)**2 + 4*cross**2) / (energy + 1e-5)
    # High coherence plus a strong sustained edge indicates detail to keep.
    keep = np.clip((coherence - .33) / .49, 0, 1) * np.clip((np.sqrt(energy) - .8) / 4.2, 0, 1)
    return 1 - .89 * keep


def weighted_blur(frame, support, sigma):
    smooth = cv.GaussianBlur(frame * support[..., None], (0, 0), sigma)
    normal = cv.GaussianBlur(support, (0, 0), sigma)
    return np.where(normal[..., None] > .07, smooth / normal[..., None].clip(.07), frame)


def photometric_detail(frame, corrected, shot, geo, target, outline, strength):
    matte, k, pose, hubs = geo
    wheel = tyre_mask(k, pose, hubs, shot["box"])
    paint, glass, rim = confidence_mask(matte, wheel, shot, outline)
    y = luma(corrected)
    directional = topology(y)

    # Fine seams on the selected same-car texture are incoherent. Keep
    # long coherent creases, handles and glass divider lines at original scale.
    paint_support = (paint > .02).astype(np.float32)
    glass_support = (glass > .02).astype(np.float32)
    paint_fine = weighted_blur(corrected, paint_support, 1.45)
    paint_mid = weighted_blur(corrected, paint_support, 2.8)
    glass_fine = weighted_blur(corrected, glass_support, 1.30)
    glass_mid = weighted_blur(corrected, glass_support, 2.20)

    target_width = target["edge_width"] or 2.65
    measured_noise = target["body_sigma"]
    base_multiplier = np.clip((target_width - 1.8) / 1.15, .50, 1.05)
    noise_multiplier = np.clip(1.13 - .09 * measured_noise, .82, 1.05)
    texture_weight = strength * base_multiplier * noise_multiplier * paint * directional
    glass_weight = strength * (glass * .54 + rim * .32) * directional
    # Clip corrections at each band so broad reflection shapes and existing
    # component alignment remain. No colour is imported from other vehicles.
    fine_delta = np.clip(paint_fine - corrected, -23, 23)
    mid_delta = np.clip(paint_mid - paint_fine, -11, 11)
    paint_delta = texture_weight[..., None] * (.76 * fine_delta + .30 * mid_delta)
    g_fine_delta = np.clip(glass_fine - corrected, -16, 16)
    g_mid_delta = np.clip(glass_mid - glass_fine, -8, 8)
    glass_delta = glass_weight[..., None] * (.91 * g_fine_delta + .24 * g_mid_delta)
    result = np.clip(corrected + paint_delta + glass_delta, 0, 255)

    # Report values on a fixed core away from the edge of each operation.
    paint_sample = (paint > .68) & (directional > .52)
    glass_sample = (rim > .25) & (glass > .4)
    prev = np.rint(frame.clip(0, 255)).astype(np.uint8)
    post = np.rint(result).astype(np.uint8)
    delta = np.any(post != np.rint(corrected).astype(np.uint8), axis=2)
    assert not (delta & wheel).any()

    def highpass_rms(im, region):
        gray = luma(im)
        high = gray - cv.GaussianBlur(gray, (0, 0), 1.15)
        return float(np.sqrt(np.mean(high[region]**2))) if region.any() else None

    values = {
        "protected_tyre_pixels": int(wheel.sum()),
        "detail_changed_tyre_pixels": int((delta & wheel).sum()),
        "paint_pixels": int(paint_sample.sum()),
        "window_near_edge_pixels": int(glass_sample.sum()),
        "paint_fine_rms_before": highpass_rms(prev, paint_sample),
        "paint_fine_rms_after": highpass_rms(post, paint_sample),
        "window_near_edge_rms_before": highpass_rms(prev, glass_sample),
        "window_near_edge_rms_after": highpass_rms(post, glass_sample),
    }
    return result, {"local_detail": values}
