"""Render R109 RGB and intervention evidence from six public R106f frames."""

import argparse
import hashlib
import json
import platform
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates

from geometry import cabin, mirror, surface, unit, window_transport

HERE = Path(__file__).resolve().parent
SHAPE = (600, 800)
PANES = ("front", "rear", "side-front", "side-rear")
LABELS = {"reflection": 1, "transmission": 1, "paint": 2}
LUMA = np.array([.2126, .7152, .0722])


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def linear(value):
    x = np.asarray(value) / 255.0
    return np.where(x <= .04045, x / 12.92, ((x + .055) / 1.055) ** 2.4)


def display(value):
    x = np.clip(value, 0, 1)
    x = np.where(x <= .0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - .055)
    return np.rint(x * 255).astype(np.uint8)


def camera(spec):
    pose = np.array(spec["world_to_camera"])
    rotation = pose[:3, :3]
    return -rotation.T @ pose[:3, 3], rotation, np.asarray(spec["intrinsics"])


def rays(x, y, view):
    _, rotation, k = view
    pixel = np.c_[x + .5, y + .5, np.ones(len(x))]
    return unit(pixel @ np.linalg.inv(k).T @ rotation)


def polygon(vertices):
    mask = Image.new("L", SHAPE[::-1])
    ImageDraw.Draw(mask).polygon([tuple(v) for v in vertices], fill=1)
    return np.array(mask, dtype=bool)


def wheels(spec):
    y, x = np.indices(SHAPE)
    protection = np.zeros(SHAPE, dtype=bool)
    for cx, cy, rx, ry in spec["wheel"]:
        protection |= ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 <= 1
    return protection


def masks(spec, foreground):
    """Freeze interior pixels relative to the old foreground raster and wheel group."""
    safe = (distance_transform_edt(foreground) > 2) & ~wheels(spec)
    glass = np.zeros(SHAPE, dtype=bool)
    masks = {}
    for kind, vertices in spec["glass"].items():
        pane = polygon(vertices) & ~glass
        glass |= pane
        masks[kind] = pane & safe
    for kind, vertices in spec["paint"].items():
        masks["deck" if kind == "rear" else kind] = polygon(vertices) & safe & ~glass
    return masks


def write_png(path, array):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).save(path)


def build_probe(images, cameras):
    """Average street samples by spherical direction, with a smooth fallback."""
    height, width = 45, 120
    y, x = np.mgrid[6:375:4, 6:795:4]
    total = np.zeros((height * width, 3))
    count = np.zeros(height * width)
    for image, view in zip(images, cameras):
        color = linear(image[y, x]).reshape(-1, 3)
        direction = rays(x.ravel(), y.ravel(), view)
        theta = (np.arctan2(direction[:, 0], direction[:, 2]) + np.pi) / (2 * np.pi)
        phi = (np.arcsin(direction[:, 1]) + np.pi / 2) / np.pi
        index = np.clip((phi * height).astype(int), 0, height - 1) * width
        index += (theta * width).astype(int) % width
        np.add.at(total, index, color)
        np.add.at(count, index, 1)
    field = total.reshape(height, width, 3)
    count = count.reshape(height, width)
    # Use the uppermost observed part of each azimuth to color an explicit sky
    # extrapolation. Confidence stays zero outside the actual plate support.
    top_mask = (count > 0) & (np.arange(height)[:, None] >= int(.54 * height))
    top_color = gaussian_filter((field * top_mask[..., None]).sum(axis=0), (2.8, 0), mode="wrap")
    top_weight = gaussian_filter((count * top_mask).sum(axis=0), 2.8, mode="wrap")
    neutral = np.array([.093, .108, .131])
    sky = np.divide(top_color, np.maximum(top_weight[:, None], 1e-8))
    sky = np.where(top_weight[:, None] > .05, np.clip(sky, .048, .25), neutral)
    sky = neutral * .64 + sky * .36
    altitude = np.linspace(-1., 1., height)[:, None, None]
    fallback = np.clip(altitude * 1.48, 0, 1) * sky[None, :, :]
    fallback += (1 - np.clip(altitude * 1.48, 0, 1)) * neutral
    values = []
    for blur in ((.72, 1.12), (1.4, 2.5)):
        used = gaussian_filter(count, blur, mode=("nearest", "wrap"))
        smooth = np.stack([
            gaussian_filter(field[:, :, channel], blur, mode=("nearest", "wrap"))
            for channel in range(3)
        ], axis=2)
        known = np.clip(used / .45, 0, 1)
        values.append((smooth / np.maximum(used[:, :, None], 1e-10) * known[:, :, None]
                       + fallback * (1 - known[:, :, None]), known))
    return values, float(np.mean(count > 0))


def probe_sample(probe, direction):
    field, confidence = probe
    h, w = confidence.shape
    theta = (np.arctan2(direction[:, 0], direction[:, 2]) + np.pi) / (2 * np.pi)
    phi = (np.arcsin(direction[:, 1]) + np.pi / 2) / np.pi
    coords = np.vstack((phi * h - .5, theta * w + .5))
    padded = np.concatenate((field[:, -1:], field, field[:, :1]), axis=1)
    padded_confidence = np.c_[confidence[:, -1], confidence, confidence[:, 0]]
    color = np.column_stack([map_coordinates(padded[..., c], coords, order=1, mode="nearest")
                             for c in range(3)])
    return color, map_coordinates(padded_confidence, coords, order=1, mode="nearest")


def blur_respecting_mask(values, mask, sigma):
    image = np.zeros((*SHAPE, 3))
    image[mask] = values
    low = gaussian_filter(image, (sigma, sigma, 0), mode="nearest")
    weight = gaussian_filter(mask.astype(float), sigma, mode="nearest")
    return low[mask] / np.maximum(weight[mask, None], 1e-10)


def glass_terms(kind, pixels, image, view, probe):
    origin = view[0]
    y, x = np.nonzero(pixels)
    ray = rays(x, y, view)
    hit, normal = surface(kind, np.sign(origin[0]), origin, ray)
    reflected, reflectance, exit_point, transport = window_transport(ray, normal, hit)
    light, confidence = probe_sample(probe, reflected)
    rotated, _ = probe_sample(probe, reflected * [-1, 1, -1])
    generated_cabin, ids, cabin_depth = cabin(exit_point, ray)
    alternate_cabin, alternate_ids, _ = cabin(exit_point, ray, steering_side=-1)
    strength = .46 if kind == "front" else .40
    amount = strength * np.clip((distance_transform_edt(pixels)[pixels] - .7) / 4.0, 0, 1)
    base = image[pixels]
    # Anchor to the base exposure using only a scalar pane statistic. Interior and
    # external signals are independent, and remain separable after compositing.
    reference = np.quantile(base @ LUMA, .54)
    source_level = max(np.quantile(light @ LUMA, .54), .02)
    map_light = np.clip(reference / source_level * .57, .08, .65)
    cabin_scale = np.clip(reference / .022 * .90, .42, 2.3)
    front_reflectance = reflectance + (1 - reflectance) ** 2 * reflectance * .80
    reflected_rgb = light * map_light * front_reflectance[:, None]
    turned_rgb = rotated * map_light * front_reflectance[:, None]
    transmitted_rgb = generated_cabin * transport * cabin_scale
    alternate_rgb = alternate_cabin * transport * cabin_scale
    transmitted_rgb = blur_respecting_mask(transmitted_rgb, pixels, .68)
    alternate_rgb = blur_respecting_mask(alternate_rgb, pixels, .68)
    floor = .18 * base
    residual = (1 - amount[:, None]) * base + amount[:, None] * floor
    terms = {
        "residual": residual,
        "reflection": amount[:, None] * reflected_rgb,
        "rotate-reflection": amount[:, None] * turned_rgb,
        "transmission": amount[:, None] * transmitted_rgb,
        "wrong-seat": amount[:, None] * alternate_rgb,
    }
    summary = {
        "pixels": len(x),
        "observed_probe_fraction_confidence_ge_half": float(np.mean(confidence >= .5)),
        "reflection_coefficient_median": float(np.median(front_reflectance)),
        "transmission_rgb_mean": float(transport.mean()),
        "geometry_pixels": int(np.count_nonzero(ids)),
        "steering_pixels": int(np.count_nonzero(ids == 8)),
        "opposite_steering_pixels": int(np.count_nonzero(alternate_ids == 8)),
        "interior_hit_beyond_glass_median_m": float(np.median(cabin_depth[np.isfinite(cabin_depth)]))
        if np.isfinite(cabin_depth).any() else None,
    }
    return terms, summary


def paint_delta(kind, pixels, image, view, probe):
    origin = view[0]
    y, x = np.nonzero(pixels)
    ray = rays(x, y, view)
    _, normal = surface(kind, np.sign(origin[0]), origin, ray)
    reflected, cosine = mirror(ray, normal)
    sampled, confidence = probe_sample(probe, reflected)
    fresnel = .038 + .962 * (1 - cosine) ** 5
    highlight = sampled * fresnel[:, None]
    low = blur_respecting_mask(image[pixels], pixels, 1.55)
    paint_reference = np.quantile(low @ LUMA, .55)
    energy = np.quantile(highlight @ LUMA, .55)
    normalized = highlight * np.clip(paint_reference / max(energy, .005), .25, 3.)
    spatial = blur_respecting_mask(normalized, pixels, 2.3)
    spatial -= np.median(spatial, axis=0)
    # Signed clearcoat correction around a frozen photographed-looking base.
    delta = np.clip(.18 * spatial + .16 * (low - image[pixels]), -.0075, .0075)
    weight = np.clip((distance_transform_edt(pixels)[pixels] - .7) / 4.0, 0, 1)
    return delta * weight[:, None], float(np.mean(confidence >= .5))


def audit_change(first, second, domain):
    difference = np.abs(first.astype(np.int16) - second)
    changed = np.any(difference != 0, axis=2)
    return {
        "changed_pixels": int(changed.sum()),
        "changed_outside_domain": int(np.count_nonzero(changed & ~domain)),
        "max_code_delta": int(difference.max()),
        "domain_mae_code": float(difference[domain].mean()) if domain.any() else 0.0,
        "domain_pixels": int(domain.sum()),
    }


def render_view(baseline, spec, view, foreground, probes):
    original = linear(baseline)
    region_masks = masks(spec, foreground)
    groups = ("final", "off-reflection", "off-transmission", "off-paint",
              "rotate-reflection", "wrong-seat")
    images = {group: baseline.copy() for group in groups}
    labels = np.zeros(SHAPE, dtype=np.uint8)
    parts = {}
    for kind, pixels in region_masks.items():
        if not pixels.any():
            raise ValueError(f"empty {kind} region")
        if kind not in PANES:
            delta, confidence = paint_delta(kind, pixels, original, view, probes[1])
            colors = display(original[pixels] + delta)
            for group in groups:
                if group != "off-paint":
                    images[group][pixels] = colors
            labels[pixels] = 2
            parts[kind] = {"pixels": int(pixels.sum()),
                           "observed_probe_fraction_confidence_ge_half": confidence}
            continue
        terms, parts[kind] = glass_terms(kind, pixels, original, view, probes[0])
        for group in groups:
            result = terms["residual"].copy()
            if group != "off-reflection":
                name = "rotate-reflection" if group == "rotate-reflection" else "reflection"
                result += terms[name]
            if group != "off-transmission":
                name = "wrong-seat" if group == "wrong-seat" else "transmission"
                result += terms[name]
            images[group][pixels] = display(result)
        labels[pixels] = 1
    wheel = wheels(spec)
    assert not np.any((labels != 0) & wheel)
    changed = audit_change(images["final"], baseline, labels != 0)
    changed["wheel_changed_pixels"] = audit_change(images["final"], baseline, ~wheel)["changed_outside_domain"]
    changed["silhouette_outside_changed_pixels"] = audit_change(images["final"], baseline, foreground)[
        "changed_outside_domain"]
    received = {}
    for layer, domain in LABELS.items():
        difference = audit_change(images["final"], images[f"off-{layer}"], labels == domain)
        assert difference["changed_pixels"] > 0 and difference["changed_outside_domain"] == 0
        received[layer] = difference
    assert all(changed[name] == 0 for name in
               ("changed_outside_domain", "wheel_changed_pixels", "silhouette_outside_changed_pixels"))
    negative = {key: audit_change(images["final"], images[key], labels == 1)
                for key in ("rotate-reflection", "wrong-seat")}
    # Test edge/trim identity in the unedited car interior and 2 px silhouette band.
    # The result is a continuity-to-base test. Physical same-car evidence is separate.
    keep = foreground & (labels == 0)
    changed["protected_car_pixels"] = int(keep.sum())
    changed["wheel_pixels"] = int(wheel.sum())
    changed["protected_car_mae_code"] = float(np.abs(
        images["final"][keep].astype(np.int16) - baseline[keep]).mean())
    changed["wheel_mae_code"] = float(np.abs(
        images["final"][wheel].astype(np.int16) - baseline[wheel]).mean()) if wheel.any() else None
    return images, labels, parts, changed, received, negative


def main():
    start = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("output", type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--pack", type=Path, help="R105 project-specific lane alpha buffers")
    source.add_argument("--foreground", type=Path, help="public binary R109 foreground inputs")
    args = parser.parse_args()
    config = json.loads((HERE / "regions.json").read_text())
    calibration = json.loads(args.calibration.read_text())
    keys = list(config)
    views = [camera(calibration[str(int(key))]) for key in keys]
    paths = [args.baseline / f"shared-{key}.png" for key in keys]
    images = []
    for path in paths:
        with Image.open(path) as frame:
            if frame.size != SHAPE[::-1] or frame.mode != "RGB":
                raise ValueError(f"expected 800x600 RGB: {path.name}")
            images.append(np.array(frame))
    probes, observed_fraction = build_probe(images, views)
    summary = []
    for key, path, baseline, view in zip(keys, paths, images, views):
        if args.pack:
            with np.load(args.pack / f"lane-{key}.npz", allow_pickle=False) as data:
                foreground = data["alpha"] >= 128
        else:
            foreground = np.array(Image.open(args.foreground / f"{key}.png")) > 0
        write_png(args.output / "foreground" / f"{key}.png", (foreground * 255).astype(np.uint8))
        result, labels, parts, identity, interventions, negatives = render_view(
            baseline, config[key], view, foreground, probes)
        write_png(args.output / "support" / f"{key}.png", labels)
        outputs = {}
        for group, rgb in result.items():
            dest = args.output / group / f"{key}.png"
            write_png(dest, rgb)
            outputs[group] = sha(dest)
        summary.append(dict(view=key, parts=parts, identity=identity,
                            interventions=interventions, negatives=negatives,
                            baseline_sha256=sha(path), outputs=outputs))
    report = {
        "task_id": "r109-optics-cpu",
        "backend": "NumPy analytic first-path camera rays, SciPy filtered plate probe, CPU",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "probe_measured_direction_bin_fraction": observed_fraction,
        "resolution": list(SHAPE[::-1]),
        "seed": None,
        "foreground_threshold_u8": 128,
        "calibration_sha256": sha(args.calibration),
        "frames": summary,
        "elapsed_s": time.perf_counter() - start,
    }
    (args.output / "renders.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"6 cameras, 36 RGB frames in {report['elapsed_s']:.2f}s")


if __name__ == "__main__":
    main()
