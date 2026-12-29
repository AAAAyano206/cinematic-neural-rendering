"""Render a single traced wheel geometry and learned appearance on six RGB plates."""
import argparse
import hashlib
import json
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import cv2 as cv
import numpy as np

SEED = 11203
CHART_SIZE = 433
SUPERSAMPLE = 2
HUB_Z = -0.089
SPOKE, BEVEL, HUB, BARREL, ROTOR, CALIPER, CAVITY = range(1, 8)
MATERIAL_NAMES = ("spoke", "spoke-wall", "hub", "barrel", "rotor", "caliper", "cavity")


def sample(array, x, y, interpolation=cv.INTER_LINEAR):
    return cv.remap(array, x.astype(np.float32), y.astype(np.float32), interpolation,
                    borderMode=cv.BORDER_REPLICATE)


def multiply(left, right):
    # BLAS can leave floating-point status flags set on some environments.
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        product = left @ right
    if not np.isfinite(product).all():
        raise FloatingPointError("non-finite wheel appearance")
    return product


def smoothstep(a, b, value):
    unit = np.clip((value - a) / (b - a), 0, 1)
    return unit * unit * (3 - 2 * unit)


@dataclass
class Camera:
    view: str
    axle: str
    hub: tuple
    ellipse: tuple
    depth_sign: int

    def __post_init__(self):
        cx, cy, a, b, angle = self.ellipse
        c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
        basis = np.array([[c, -s], [s, c]], np.float32)
        self.center = np.array([cx, cy], np.float32)
        self.axes = (basis @ np.diag([a, b]) @ basis.T).astype(np.float32)
        self.inverse = np.linalg.inv(self.axes)
        cosine = min(a / b, 1.0)
        sine = np.sqrt(1 - cosine * cosine) * self.depth_sign
        self.depth = (self.inverse @ (basis[:, 0] * b * sine)).astype(np.float32)
        self.hub_shift = self.inverse @ (np.asarray(self.hub) - self.center) - self.depth * HUB_Z
        self.hub_shift = self.hub_shift.astype(np.float32)
        self.direction = np.array([sine * c, sine * s, cosine - 1], np.float32)

    @property
    def id(self):
        return f"{self.view}-{self.axle}"

    @property
    def bounds(self):
        extent = np.linalg.norm(self.axes, axis=1) + 2
        x0, y0 = np.floor(self.center - extent).astype(int)
        x1, y1 = np.ceil(self.center + extent).astype(int)
        return x0, y0, x1, y1

    def grid(self, supersample):
        x0, y0, x1, y1 = self.bounds
        width, height = (x1 - x0) * supersample, (y1 - y0) * supersample
        y, x = np.mgrid[:height, :width].astype(np.float32)
        return (np.stack((x, y), axis=-1) + .5) / supersample + [x0 - .5, y0 - .5]

    def rays(self, screen):
        q = ((screen - self.center) @ self.inverse.T).astype(np.float32)
        r = np.linalg.norm(q, axis=-1)
        return q - np.clip(1 - r * r, 0, 1)[..., None] * self.hub_shift, r

    def project(self, uv, depth):
        q = uv + depth[..., None] * self.depth
        for _ in range(3):
            radial = np.clip(1 - (q * q).sum(axis=-1), 0, 1)
            q = uv + depth[..., None] * self.depth + radial[..., None] * self.hub_shift
        return q @ self.axes.T + self.center


class Geometry:
    def __init__(self, trace, reference):
        # The traced crowns are the common object space. Outer image ellipses
        # only calibrate cameras. The geometry and phase never rotate per view.
        half = (CHART_SIZE - 1) / 2
        self.scale = half / 1.075
        origin = np.array(trace["origin"])
        self.spokes = np.zeros((CHART_SIZE, CHART_SIZE), np.uint8)
        for polygon in trace["polygons"]:
            chart = (np.array(polygon, np.float32) - origin) / trace["pixel_radius"]
            uv, _ = reference.rays(chart @ reference.axes.T + reference.center)
            cv.fillPoly(self.spokes, [np.rint(uv * self.scale + half).astype(np.int32)], 1)
        inside = cv.distanceTransform(self.spokes, cv.DIST_L2, cv.DIST_MASK_PRECISE)
        outside = cv.distanceTransform(1 - self.spokes, cv.DIST_L2, cv.DIST_MASK_PRECISE)
        self.distance = (inside - outside) / self.scale

    def spoke_distance(self, uv):
        coords = uv * self.scale + (CHART_SIZE - 1) / 2
        return sample(self.distance, coords[..., 0], coords[..., 1])

    @staticmethod
    def crown_profile(uv):
        radial = np.linalg.norm(uv, axis=-1)
        return np.float32(-.092) + np.float32(.088) * smoothstep(.22, 1, radial)

    def crown_intersect(self, camera, screen, flat=False):
        ray, _ = camera.rays(screen)
        tilt = np.zeros_like(camera.depth) if flat else camera.depth
        depth = self.crown_profile(ray)
        for _ in range(3):
            uv = ray - depth[..., None] * tilt
            depth = self.crown_profile(uv)
        return ray - depth[..., None] * tilt, depth

    def intersect(self, camera, screen, flat=False):
        ray, radius = camera.rays(screen)
        tilt = np.zeros_like(camera.depth) if flat else camera.depth
        depth = np.full(radius.shape, -0.44, np.float32)
        material = np.full(radius.shape, CAVITY, np.uint8)

        def uv_at(z):
            return ray - np.asarray(z)[..., None] * tilt

        def hit(cond, z, label):
            on_top = cond & (z > depth)
            depth[on_top] = np.broadcast_to(z, depth.shape)[on_top]
            material[on_top] = label

        # Closed backing disc and rounded caliper. The frontmost hit per ray
        # wins, so their colors cannot leak through a foreground spoke.
        z = np.float32(-.242)
        uv = uv_at(z)
        hit((uv * uv).sum(axis=-1) < .842 ** 2, z, ROTOR)
        z = np.float32(-.170)
        uv = uv_at(z)
        caliper = ((uv[..., 0] + .686) / .145) ** 4 + ((uv[..., 1] - .055) / .226) ** 4
        hit(caliper < 1, z, CALIPER)

        # Inner barrel surface is sampled along depth, including the rounded
        # lip. As azimuth changes it occludes a different part of the rotor.
        for z in np.linspace(-.32, -.016, 30, dtype=np.float32):
            r = np.linalg.norm(uv_at(z), axis=-1)
            lip = .929 + .052 * smoothstep(-.104, -.024, z)
            back = .021 * smoothstep(-.32, -.25, z)
            hit((r > lip + back) & (r < 1.014), z, BARREL)

        # Solve the shallow concave spoke crown followed by its chamfered
        # sidewalls. These support tests give the spokes actual thickness.
        crown = self.crown_profile(ray)
        for _ in range(3):
            crown = self.crown_profile(uv_at(crown))
        for offset in (.041, .031, .023, .015, .007, .0):
            z = crown - offset
            uv = uv_at(z)
            signed = self.spoke_distance(uv)
            chamfer = .013 * (offset / .041) ** 2
            r = np.linalg.norm(uv, axis=-1)
            hit((signed > chamfer) & (r < .993), z, SPOKE if offset == 0 else BEVEL)

        uv = uv_at(HUB_Z)
        r = np.linalg.norm(uv, axis=-1)
        hub_surface = HUB_Z + .032 * (1 - smoothstep(.085, .23, r))
        uv = uv_at(hub_surface)
        r = np.linalg.norm(uv, axis=-1)
        hit(r < .234, hub_surface, HUB)
        return uv_at(depth), depth, material, radius


class Appearance:
    """A shared random-feature neural field with trained linear readouts.

    Position, depth and material are inputs to its base color. Camera angle
    controls a bounded residual through a separate view-dependent readout.
    A reference texture residual supplies high frequencies at observed points.
    """

    def __init__(self, reference, image, geometry):
        rng = np.random.default_rng(SEED)
        self.ref = reference
        self.image = image
        self.pos_weights = rng.normal(0, 1.8, (13, 96)).astype(np.float32)
        self.pos_bias = rng.uniform(-np.pi, np.pi, 96).astype(np.float32)
        self.dir_weights = rng.normal(0, 1.2, (13, 36)).astype(np.float32)
        self.dir_bias = rng.uniform(-np.pi, np.pi, 36).astype(np.float32)
        self.direction_fit = np.zeros((111, 3), np.float32)

        screen = reference.grid(1)
        uv, depth, material, radius = geometry.intersect(reference, screen)
        self.origin = screen[0, 0]
        self.labels = material
        target = sample(image, screen[..., 0], screen[..., 1]).astype(np.float32)
        active = radius < .98
        inputs = self.positional_inputs(uv[active], depth[active], material[active])
        self.base_fit = self.ridge(self.encode(inputs), target[active], .8)
        self.atlases = self.material_atlases(target, active)

    def material_atlases(self, target, active):
        atlases = {}
        for material in range(1, 8):
            if material == BEVEL:
                continue
            source_mask = (self.labels == material) & active
            # Remove silhouette pixels and plausible foreground spill from
            # recess supervision. They must not become duplicate spokes.
            distance = cv.distanceTransform(source_mask.astype(np.uint8), cv.DIST_L2, 5)
            if material in (ROTOR, CALIPER, CAVITY):
                levels = target.max(axis=-1)
                clean = source_mask & (distance > 1.35)
                if clean.any():
                    limit = np.percentile(levels[clean], 95) + 9
                    source_mask &= (levels < limit) & (distance > .95)
            weight = source_mask.astype(np.float32)
            bright = target * weight[..., None]
            color = np.zeros_like(target)
            coverage = np.zeros_like(weight)
            for sigma in (1.4, 3.2, 7, 16, 32):
                denom = cv.GaussianBlur(weight, (0, 0), sigma)
                estimate = cv.GaussianBlur(bright, (0, 0), sigma) / np.maximum(denom[..., None], .001)
                reliability = smoothstep(.02, .15, denom)
                step = (1 - coverage) * reliability
                color += estimate * step[..., None]
                coverage += step
            safe = smoothstep(.15, 1.65, distance) * weight
            color = target * safe[..., None] + color * (1 - safe[..., None])
            confidence = safe + coverage * (1 - safe)
            atlases[material] = color / np.maximum(confidence[..., None], .01), confidence
        return atlases

    @staticmethod
    def positional_inputs(uv, depth, labels):
        x, y = uv.T
        r = np.linalg.norm(uv, axis=-1)
        materials = np.eye(7, dtype=np.float32)[labels - 1]
        return np.column_stack([x, y, r, depth * 3, x * y, x * x - y * y, materials])

    def encode(self, inputs):
        encoded = np.tanh(multiply(inputs, self.pos_weights) + self.pos_bias)
        return np.column_stack([np.ones(len(inputs), np.float32), inputs, encoded])

    def view_features(self, inputs, direction):
        hidden = np.tanh(multiply(inputs, self.dir_weights) + self.dir_bias)
        base = np.column_stack([np.ones(len(inputs), np.float32), hidden])
        return (base[..., None] * direction).reshape(len(inputs), -1)

    @staticmethod
    def ridge(design, colors, weight):
        d = design.astype(np.float64)
        normal = d.T @ d
        normal.flat[::len(normal) + 1] += weight
        return np.linalg.solve(normal, d.T @ colors).astype(np.float32)

    def direction_delta(self, uv, depth, labels, direction):
        inputs = self.positional_inputs(uv.reshape(-1, 2), depth.ravel(), labels.ravel())
        delta = multiply(self.view_features(inputs, direction), self.direction_fit)
        return np.clip(delta, -17, 17).reshape(*depth.shape, 3)

    def crown_color(self, uv, depth):
        xy = self.ref.project(uv, depth)
        return sample(self.image, xy[..., 0], xy[..., 1], cv.INTER_CUBIC).astype(np.float32)

    def colors(self, uv, depth, labels):
        shape = depth.shape
        uv = uv.reshape(-1, 2)
        depth = depth.reshape(-1)
        material = labels.reshape(-1)
        inputs = self.positional_inputs(uv, depth, material)
        prediction = np.clip(multiply(self.encode(inputs), self.base_fit), 0, 255)
        reference_xy = self.ref.project(uv, depth)
        map_x = reference_xy[:, 0].reshape(shape) - self.origin[0]
        map_y = reference_xy[:, 1].reshape(shape) - self.origin[1]
        rgb = prediction.copy()
        for label, (atlas, confidence_map) in self.atlases.items():
            selected = material == label
            if label == SPOKE:
                selected |= material == BEVEL
            if not np.any(selected):
                continue
            idx = selected.reshape(shape)
            tex = sample(atlas, map_x, map_y, cv.INTER_CUBIC)[idx]
            confidence = np.clip(sample(confidence_map, map_x, map_y)[idx], 0, 1)
            fallback = prediction[selected]
            fitted = fallback + confidence[:, None] * (tex - fallback)
            if label == SPOKE:
                wall = material[selected] == BEVEL
                fitted[wall] *= .66
            rgb[selected] = fitted
        rgb[material == CAVITY] = np.clip(rgb[material == CAVITY], 4, 58)
        return rgb.reshape(*shape, 3).astype(np.float32)

    def fit_view(self, geometry, others, images):
        records = []
        for camera in others:
            if camera.depth_sign == 0:
                continue
            screen = camera.grid(1)
            base, (_, depth, labels, radius) = wheel_radiance(geometry, self, camera, screen)
            uv, _ = camera.rays(screen)
            uv = uv - depth[..., None] * camera.depth
            image = sample(images[camera.view], screen[..., 0], screen[..., 1]).astype(np.float32)
            residual = cv.GaussianBlur(image - base, (0, 0), 4)
            w = (radius < .89) & (labels != BEVEL)
            inputs = self.positional_inputs(uv[w], depth[w], labels[w])
            features = self.view_features(inputs, camera.direction)
            records.append((camera.id, features, np.clip(residual[w], -24, 24)))

        features = np.concatenate([a[1] for a in records])
        targets = np.concatenate([a[2] for a in records])
        self.direction_fit = self.ridge(features, targets, 30)
        return {"fit_wheels": [a[0] for a in records], "samples": len(features)}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, data):
    if not cv.imwrite(str(path), data, [cv.IMWRITE_PNG_COMPRESSION, 3]):
        raise OSError(f"could not write {path.name}")


def wheel_radiance(geometry, appearance, camera, screen, flat=False):
    uv, z, material, radius = geometry.intersect(camera, screen, flat)
    crown_uv, crown_z = geometry.crown_intersect(camera, screen, flat)
    canvas = appearance.crown_color(crown_uv, crown_z)
    crown_r = np.linalg.norm(crown_uv, axis=-1)
    near_spoke = geometry.spoke_distance(crown_uv)
    deep = ((material == ROTOR) | (material == CALIPER) | (material == CAVITY) | (material == BARREL))
    # Allow depth-rendered color where the crown and z-buffer agree this is
    # a gap. A continuous radiance chart through the crown preserves the
    # measured edge, so trace uncertainty cannot create a second edge.
    gap = (1 - smoothstep(-.06, -.022, near_spoke)) * smoothstep(.27, .35, crown_r)
    gap *= deep * (1 - smoothstep(.80, .95, crown_r))
    layer = appearance.colors(uv, z, material)
    diff = np.clip(layer - canvas, -34, 34)
    rgb = canvas + .53 * gap[..., None] * diff
    return rgb, (uv, z, material, radius)


def update_patch(camera, geometry, appearance, image, flat=False, use_direction=True):
    screen = camera.grid(SUPERSAMPLE)
    rgb, (uv, z, material, radius) = wheel_radiance(geometry, appearance, camera, screen, flat)
    if use_direction:
        delta = appearance.direction_delta(uv, z, material, camera.direction)
        delta = cv.GaussianBlur(delta, (0, 0), 2.6)
        rgb += .73 * delta
    x0, y0, x1, y1 = camera.bounds
    size = (x1 - x0, y1 - y0)
    rgb = cv.resize(rgb, size, interpolation=cv.INTER_AREA)
    alpha = cv.resize(1 - smoothstep(.949, .984, radius), size, interpolation=cv.INTER_AREA)
    trim = rgb - cv.GaussianBlur(rgb, (0, 0), .63)
    rgb += .47 * np.clip(trim, -14, 14)
    base = image[y0:y1, x0:x1].astype(np.float32)
    # Fit a bounded offset to the illumination in the immediate region, leaving
    # fine detail exclusively in the shared canonical material.
    keep = alpha > .98
    exposure = np.clip(np.median((base - rgb)[keep], axis=0), -9, 9)
    rgb = np.clip(rgb + exposure, 0, 255)
    mask = np.rint(255 * alpha).astype(np.uint8)
    rgb = np.rint(base + (mask[..., None] / 255) * (rgb - base)).astype(np.uint8)
    if camera.id == appearance.ref.id:
        # The reference ray samples are already captured at this viewpoint.
        rgb = base.astype(np.uint8)
        mask.fill(0)
    return rgb, mask, z, material, radius, exposure


def load_run(base, calibration):
    config = json.loads(calibration.read_text())
    paths = {key: base / value for key, value in config["images"].items()}
    images = {key: cv.imread(str(path), cv.IMREAD_COLOR) for key, path in paths.items()}
    for key, image in images.items():
        if image is None or image.shape[:2] != tuple(config["size"][::-1]):
            raise ValueError(f"unexpected plate dimensions for {key}")
    cameras = [Camera(**item) for item in config["wheels"]]
    reference = next(camera for camera in cameras if camera.id == config["reference"])
    geometry = Geometry(config["trace"], reference)
    appearance = Appearance(reference, images[reference.view], geometry)
    fit = appearance.fit_view(geometry, cameras, images)
    return paths, images, cameras, geometry, appearance, fit


def run(base, calibration, dest):
    started = time.perf_counter()
    cv.setNumThreads(1)
    paths, images, cameras, geometry, appearance, fit = load_run(base, calibration)
    dest.mkdir(parents=True, exist_ok=True)
    for path in ("final", "masks", "compare"):
        (dest / path).mkdir(exist_ok=True)

    metrics = {
        "seed": SEED,
        "np": np.__version__,
        "cv": cv.__version__,
        "size": [1536, 1024],
        "sources": {key: {"file": str(path.relative_to(base)), "sha256": digest(path)}
                    for key, path in paths.items()},
        "calibration_sha256": digest(calibration),
        "fit": fit,
        "frames": {},
    }
    montage = []
    depth_montage = []
    for key, base_image in images.items():
        output = base_image.copy()
        support = np.zeros(base_image.shape[:2], np.uint8)
        entries = []
        panel = []
        layer_panel = []
        for camera in (item for item in cameras if item.view == key):
            x0, y0, x1, y1 = camera.bounds
            rgb, mask, depth, mat, radius, exposure = update_patch(
                camera, geometry, appearance, base_image)
            output[y0:y1, x0:x1] = rgb
            support[y0:y1, x0:x1] = mask
            source = base_image[y0:y1, x0:x1]
            old = cv.cvtColor(source, cv.COLOR_BGR2GRAY).astype(np.float32)
            new = cv.cvtColor(rgb, cv.COLOR_BGR2GRAY).astype(np.float32)
            region = mask > 248
            if camera.id == appearance.ref.id:
                region = cv.resize((radius < .95).astype(np.uint8), (x1 - x0, y1 - y0),
                                   interpolation=cv.INTER_AREA).astype(bool)
            old_hp = old - cv.GaussianBlur(old, (0, 0), 1.4)
            new_hp = new - cv.GaussianBlur(new, (0, 0), 1.4)
            flat, *_ = update_patch(camera, geometry, appearance, base_image, flat=True)
            no_dir, *_ = update_patch(camera, geometry, appearance, base_image, use_direction=False)
            entries.append({
                "id": camera.id, "bounds_xyxy": [int(p) for p in camera.bounds],
                "exposure_bgr": exposure.tolist(),
                "part_pixels_supersampled": {name: int(np.count_nonzero((mat == i) & (radius < .95)))
                                             for i, name in enumerate(MATERIAL_NAMES, 1)},
                "depth_percentiles_radii": np.percentile(depth[radius < .95], [5, 50, 95]).tolist(),
                "detail_energy_ratio": float(np.std(new_hp[region]) / np.std(old_hp[region])),
                "flat_rgb_mae": float(np.abs(rgb.astype(float) - flat)[region].mean()),
                "no_direction_rgb_mae": float(np.abs(rgb.astype(float) - no_dir)[region].mean()),
            })
            hx, hy = camera.hub
            for image in (base_image, output):
                panel.append(image[hy - 86:hy + 86, hx - 86:hx + 86].copy())
            palette = np.array([(0, 0, 0), (215, 186, 102), (166, 91, 52), (221, 238, 237),
                                (94, 90, 196), (75, 144, 68), (84, 167, 218), (28, 28, 28)], np.uint8)
            label = np.where((radius < .98)[..., None], palette[mat], 0)
            depth = np.where(radius < .98, np.clip((depth + .44) / .44, 0, 1) * 255, 0)
            depth = cv.cvtColor(depth.astype(np.uint8), cv.COLOR_GRAY2BGR)
            dims = (x1 - x0, y1 - y0)
            layer_panel.extend([cv.resize(p, dims, interpolation=cv.INTER_AREA) for p in (label, depth)])

        changed = np.any(base_image != output, axis=-1)
        assert not np.any(changed & (support == 0)), key
        path = dest / "final" / f"{key}.png"
        if entries:
            write(path, output)
            montage.append(np.hstack(panel))
            depth_tiles = [cv.copyMakeBorder(p, 0, 166 - p.shape[0], 0, 166 - p.shape[1],
                                             cv.BORDER_CONSTANT, value=0) for p in layer_panel]
            depth_montage.append(np.hstack(depth_tiles))
        else:
            shutil.copyfile(paths[key], path)
        write(dest / "masks" / f"{key}.png", support)
        metrics["frames"][key] = {"changed_pixels": int(changed.sum()), "outside_pixels": 0,
                                  "sha256": digest(path), "wheels": entries}
    write(dest / "compare" / "wheels-native.png", np.vstack(montage))
    write(dest / "compare" / "visibility-and-depth.png", np.vstack(depth_montage))
    metrics["elapsed_seconds"] = round(time.perf_counter() - started, 3)
    (dest / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.base, args.calibration, args.output)
