"""Street photography measurements with OpenCV BGR inputs."""
import cv2 as cv
import numpy as np

LUMA = np.array([0.0722, 0.7152, 0.2126], dtype=np.float32)


def spot(image, coords):
    x0, y0, x1, y1 = coords
    return image[y0:y1, x0:x1]


def linear(value):
    return np.where(value <= .04045, value / 12.92, ((value + .055) / 1.055) ** 2.4)


def encode(value):
    value = np.clip(value, 0, 1)
    return np.where(value <= .0031308, value * 12.92, 1.055 * value ** (1 / 2.4) - .055)


def luma(image):
    return image.astype(np.float32) @ LUMA


def rel_ev(a, b):
    return float(np.log2(max(float(a), 1 / 4096) / max(float(b), 1 / 4096)))


def residual(y):
    return y - cv.GaussianBlur(y, (5, 5), .82, borderType=cv.BORDER_REFLECT_101)


def flat_sigma(y):
    # Use only the lower half of local gradient amplitudes in the declared patch.
    smooth = cv.GaussianBlur(y, (5, 5), 1.05)
    dy, dx = np.gradient(smooth)
    g = np.hypot(dy, dx)
    selection = (g <= np.median(g))
    e = residual(y)[selection]
    return float(1.4826 * np.median(abs(e - np.median(e))))


def edge_width(y, allowed):
    """Median 10–90% rise from sufficiently straight, high-contrast edge profiles."""
    smooth = cv.GaussianBlur(y, (3, 3), .55)
    dx = cv.Sobel(smooth, cv.CV_32F, 1, 0, scale=.125)
    dy = cv.Sobel(smooth, cv.CV_32F, 0, 1, scale=.125)
    magnitude = np.hypot(dx, dy)
    peaks = allowed & (magnitude >= cv.dilate(magnitude, np.ones((3, 3), np.uint8)))
    rr, cc = np.nonzero(peaks & (magnitude >= 3.0))
    if not len(rr):
        return None, 0
    steps = np.linspace(-4, 4, 33, dtype=np.float32)
    step_strength = magnitude[rr, cc]
    xf = cc[:, None] + dx[rr, cc, None] / step_strength[:, None] * steps
    yf = rr[:, None] + dy[rr, cc, None] / step_strength[:, None] * steps
    profiles = cv.remap(y, xf.astype(np.float32), yf.astype(np.float32), cv.INTER_LINEAR)
    widths = []
    for profile in profiles:
        left, right = profile[:5].mean(), profile[-5:].mean()
        contrast = right - left
        if contrast < 12 or np.abs(np.diff(profile)).sum() > 1.4 * contrast:
            continue
        p = np.maximum.accumulate((profile - left) / contrast)
        at_10, at_90 = np.interp((.1, .9), p, steps)
        if -.75 <= (at_10 + at_90) / 2 <= .75:
            widths.append(at_90 - at_10)
    return (float(np.median(widths)) if len(widths) >= 3 else None), len(widths)


def witness(plate, coords):
    y = luma(plate)
    light = linear(plate.astype(np.float32) / 255) @ LUMA
    selected = np.zeros(y.shape, bool)
    spot(selected, coords["edge"])[:] = True
    width, count = edge_width(y, selected)
    code = {
        "dark_p20": float(np.percentile(spot(y, coords["dark"]), 20)),
        "body_p50": float(np.median(spot(y, coords["body"]))),
        "glint_p85": float(np.percentile(spot(y, coords["glint"]), 85)),
        "road_p50": float(np.median(spot(y, coords["road"]))),
        "contact_p50": float(np.median(spot(y, coords["contact"]))) if coords["contact"] else None,
    }
    lin = {
        key: float(np.percentile(spot(light, coords[region]), q)) if coords[region] else None
        for key, region, q in (
            ("dark_p20", "dark", 20), ("body_p50", "body", 50),
            ("glint_p85", "glint", 85), ("contact_p50", "contact", 50),
            ("road_p50", "road", 50),
        )
    }
    return {
        "code_y": code,
        "linear_y": lin,
        "dark_vs_road_ev": rel_ev(lin["dark_p20"], lin["road_p50"]),
        "glint_vs_road_ev": rel_ev(lin["glint_p85"], lin["road_p50"]),
        "contact_vs_road_ev": rel_ev(lin["contact_p50"], lin["road_p50"]) if coords["contact"] else None,
        "body_flat_sigma_code": flat_sigma(spot(y, coords["body"])),
        "road_flat_sigma_code": flat_sigma(spot(y, coords["road"])),
        "edge_width_px": width,
        "edge_profile_count": count,
    }
