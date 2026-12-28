"""Audit wheel identity across cameras with calibrated local wheel planes."""
import argparse
from hashlib import file_digest
from itertools import combinations
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import cv2 as cv
import numpy as np

SAMPLES = 360
RADII = np.linspace(0.25, 0.89, 16)
ANGLE = np.arange(SAMPLES) * (2 * np.pi / SAMPLES)
RING = np.column_stack((np.cos(ANGLE), np.sin(ANGLE)))
BAND = slice(3, 19)
MIN_INCIDENCE = 0.30
MIN_MINOR_DIAMETER = 16.0
PERTURBATIONS = ((0.0, 0.0, 0.92), (0.0, 0.0, 1.08), (-0.08, 0.0, 1.0),
                 (0.08, 0.0, 1.0), (0.0, -0.08, 1.0), (0.0, 0.08, 1.0))
GROUPS = ("R99", "R100", "retake")


def digest(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def project(matrix, points):
    xy = points @ matrix[:, :2].T + matrix[:, 2]
    if np.any(xy[..., 2] <= 0):
        raise ValueError("Wheel plane has samples behind the camera")
    return xy[..., :2] / xy[..., 2, None]


def wheel_plane(view, hub, radius):
    k = np.asarray(view["intrinsics"], dtype=np.float64)
    pose = np.asarray(view["world_to_camera"], dtype=np.float64)
    rotation = pose[:3, :3]
    translation = pose[:3, 3]
    side = np.sign(hub[0])
    camera = -np.linalg.solve(rotation, translation)
    sight = camera - hub
    incidence = side * sight[0] / np.linalg.norm(sight)
    # Positive u points image-right when the camera faces this outer side.
    matrix = k @ np.column_stack((-side * radius * rotation[:, 2],
                                  radius * rotation[:, 1], rotation @ hub + translation))
    outline = project(matrix, RING)
    _, diameters, _ = cv.fitEllipse(outline.astype(np.float32))
    geometry = dict(incidence_cos=float(incidence), minor_diameter_px=min(diameters),
                    major_diameter_px=max(diameters), center_px=project(matrix, np.zeros(2)).tolist(),
                    local_to_pixel=matrix.tolist())
    return matrix, geometry


def coordinates(matrix, points, shape):
    xy = project(matrix, points)
    h, w = shape[:2]
    in_frame = (xy[..., 0] >= 0) & (xy[..., 0] < w - 1)
    in_frame &= (xy[..., 1] >= 0) & (xy[..., 1] < h - 1)
    return xy, in_frame


def sample(image, matrix, points):
    xy = project(matrix, points)
    return cv.remap(image, xy.astype(np.float32), None, cv.INTER_LINEAR,
                    borderMode=cv.BORDER_CONSTANT)


def polar(image, matrix, adjustment=(0.0, 0.0, 1.0)):
    u, v, scale = adjustment
    points = scale * RADII[:, None, None] * RING + [u, v]
    return sample(image, matrix, points)


def signature(polar_gray):
    coeff = np.fft.rfft(polar_gray, axis=-1)
    band = np.zeros_like(coeff)
    band[:, BAND] = coeff[:, BAND]
    norm = np.linalg.norm(band)
    if norm < 1e-10:
        raise ValueError("Wheel lacks measurable angular contrast")
    strength = float(np.sqrt(np.mean(np.fft.irfft(band, n=SAMPLES, axis=-1) ** 2)))
    return band / norm, strength


def compare(first, second):
    # One circular shift for all rings. Conjugation keeps relative radial phase.
    product = np.sum(first.conj() * second, axis=0)
    corr = np.fft.irfft(product, SAMPLES) * (SAMPLES / 2)
    best = int(np.argmax(corr))
    lag = (best + SAMPLES // 2) % SAMPLES - SAMPLES // 2
    magnitudes = np.abs(first) - np.abs(second)
    return dict(d_phase=float(np.clip(1 - corr[best], 0, 2)),
                d_magnitude=float(np.linalg.norm(magnitudes)),
                d_fixed=float(np.clip(1 - corr[0], 0, 2)),
                best_shift_deg=float(lag * 360 / SAMPLES))


def measurements(frame, matrix):
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY).astype(np.float32)
    base = polar(gray, matrix)
    descriptor, contrast = signature(base)
    nearby = [signature(polar(gray, matrix, setting))[0] for setting in PERTURBATIONS]
    return descriptor, nearby, contrast, base


def projection_control(observations):
    # Sample an analytic wheel on the projected integer-pixel lattice.
    # It uses no input image pixels and is never composited into a frame.
    reference = {}
    result = []
    for row in observations:
        group, view, wheel = row["key"]
        if group != "R99":
            continue
        matrix = row["matrix"]
        rim = project(matrix, RING)
        low = np.floor(rim.min(axis=0)).astype(int) - 3
        high = np.ceil(rim.max(axis=0)).astype(int) + 4
        x, y = np.meshgrid(np.arange(low[0], high[0]), np.arange(low[1], high[1]))
        source = np.stack((x, y), axis=-1)
        inverse = np.linalg.inv(matrix)
        homogeneous = source @ inverse[:, :2].T + inverse[:, 2]
        u, v = np.moveaxis(homogeneous[..., :2] / homogeneous[..., 2, None], -1, 0)
        phase = np.deg2rad(23 * int(view))
        radial = np.hypot(u, v)
        theta = np.arctan2(v, u) - phase - 0.72 * radial
        signal = (110 + 43 * np.cos(5*theta) + 16 * np.cos(10*theta + 0.6)).astype(np.float32)
        local_matrix = matrix.copy()
        local_matrix[:2] -= low[:, None] * matrix[2]
        descriptor = signature(polar(signal, local_matrix))[0]
        expected = ANGLE[None, :] - 0.72 * RADII[:, None]
        expected = 110 + 43 * np.cos(5*expected) + 16 * np.cos(10*expected + 0.6)
        analytic = signature(expected)[0]
        from_analytic = compare(analytic, descriptor)["d_phase"]
        if from_analytic > 0.04:
            raise AssertionError(f"Synthetic unprojection regression: {view}/{wheel}")
        result.append(dict(view=view, wheel=wheel, injected_phase_deg=float(np.rad2deg(phase)),
                           d_from_analytic=from_analytic,
                           d_from_first_view=compare(reference.setdefault(wheel, descriptor),
                                                     descriptor)["d_phase"]))
    return result


def sample_controls(real):
    def run_test(first, second):
        return compare(signature(first)[0], signature(second)[0])
    shifted = np.roll(real, 37, axis=-1)
    radius = RADII[:, None]
    theta = ANGLE[None, :]

    def spokes(count, split):
        # Synthetic annulus signal with a radius-dependent split.
        turn = np.maximum(radius - 0.44, 0) * 2.2
        ridge = np.exp(6 * (np.cos(count * (theta - turn)) - 1))
        branch = np.exp(6 * (np.cos(count * (theta - turn - 0.26)) - 1))
        return 80 + 80 * (ridge + split * branch * np.clip(5 * (radius - 0.45), 0, 1))

    template = spokes(5, 0.65)
    result = {
        "real_polar_37deg_rotation": run_test(real, shifted),
        "real_polar_linear_tone": run_test(real, shifted * 1.37 + 24),
        "synthetic_five_to_six": run_test(template, spokes(6, 0.65)),
        "synthetic_loss_of_outer_branch": run_test(template, spokes(5, 0)),
        "synthetic_mirror": run_test(template, template[:, ::-1]),
    }
    for key in ("real_polar_37deg_rotation", "real_polar_linear_tone"):
        if result[key]["d_phase"] > 1e-6 or result[key]["d_magnitude"] > 1e-6:
            raise AssertionError("Angular phase or affine intensity changed the invariant signature")
    if result["synthetic_five_to_six"]["d_phase"] < 0.9:
        raise AssertionError("Failed to detect changed spoke count in synthetic control")
    if result["synthetic_loss_of_outer_branch"]["d_phase"] < 0.03:
        raise AssertionError("Failed to detect a removed split in synthetic control")
    return result


def write_image(path, image):
    if not cv.imwrite(str(path), image):
        raise OSError(f"Could not write {path.name}")


def text(image, message, x, y, size=0.42, color=(246, 242, 232)):
    cv.putText(image, message, (x, y), cv.FONT_HERSHEY_SIMPLEX, size, color, 1, cv.LINE_AA)


def diagnostic_tiles(frame, matrix):
    center = project(matrix, np.zeros(2))
    origin = np.floor(center).astype(int) - 40
    crop = cv.getRectSubPix(frame, (80, 80), tuple(origin.astype(float) + 39.5))
    source = cv.resize(crop, (176, 176), interpolation=cv.INTER_CUBIC)
    outline = source.copy()
    for ring_radius, color in ((1.0, (120, 230, 75)), (RADII[-1], (210, 169, 40)),
                               (RADII[0], (210, 169, 40))):
        circle = 2.2 * (project(matrix, ring_radius * RING) - origin + .5) - .5
        cv.polylines(outline, [np.rint(circle).astype(np.int32)], True, color, 1, cv.LINE_AA)
    cv.drawMarker(outline, tuple(np.rint(2.2 * (center - origin + .5) - .5).astype(int)),
                  (125, 236, 115), cv.MARKER_CROSS, 9, 1, cv.LINE_AA)
    line = np.linspace(-1.07, 1.07, 176)
    a, b = np.meshgrid(line, -line)
    local = sample(frame, matrix, np.stack((a, b), axis=-1))
    local[a*a+b*b > 1.02**2] = (27, 25, 23)
    return source, outline, local


def write_review(output, observations, lookup, comparisons):
    by_observation = {(row["target"], row["reference"]): row for row in comparisons}
    panel_w, row_h = 184, 202
    written = []
    for group in ("R100", "retake"):
        selected = [row for row in observations if row["key"][0] == group]
        if not selected:
            continue
        cols = ("R99 crop", "R99 projection", "R99 wheel plane",
                f"{group} crop", f"{group} projection", f"{group} wheel plane")
        canvas = np.full((len(selected) * row_h + 50, len(cols) * panel_w, 3), (29, 26, 23), np.uint8)
        for j, label in enumerate(cols):
            text(canvas, label, j*panel_w+6, 21, 0.47)
        for i, row in enumerate(selected):
            target = row["key"]
            reference = ("R99", target[1], target[2])
            matrix = row["matrix"]
            tiles = (*diagnostic_tiles(lookup[reference[:2]], matrix),
                     *diagnostic_tiles(lookup[target[:2]], matrix))
            y = 50 + i*row_h
            scores = by_observation[(label_key(target), label_key(reference))]
            text(canvas, f'{target[1]} | {target[2]}   D {scores["d_phase"]:.3f}   shift '
                 f'{scores["best_shift_deg"]:+.0f} deg', 6, y-7, .46)
            for j, tile in enumerate(tiles):
                x = j*panel_w+4
                canvas[y:y+176, x:x+176] = tile
        name = f"wheels-{group.lower()}.png"
        write_image(output / name, canvas)
        written.append(name)

    for axle in ("front", "rear"):
        wheel = f"plus-x-{axle}"
        canvas = np.full((530, 782, 3), (29, 26, 23), np.uint8)
        text(canvas, "Disc: vehicle-aligned plane | Strip: phase aligned to 03 within row, inner radius at top",
             7, 20, .49)
        for i, group in enumerate(("R99", "R100")):
            anchor = next((o for o in observations if o["key"] == (group, "03", wheel)), None)
            if anchor is None:
                continue
            y = 52 + 246 * i
            for j, view in enumerate(("02", "03", "04")):
                key = (group, view, wheel)
                row = next((o for o in observations if o["key"] == key), None)
                if row is None:
                    continue
                x = 7 + 260*j
                score = compare(anchor["descriptor"], row["descriptor"])
                shift = int(round(score["best_shift_deg"] * SAMPLES / 360))
                text(canvas, f'{group} {view} {axle} | D {score["d_phase"]:.3f}', x, y-9, .5)
                frame = lookup[key[:2]]
                tile = diagnostic_tiles(frame, row["matrix"])[2]
                canvas[y:y+176, x:x+176] = tile
                aligned = np.roll(polar(frame, row["matrix"]), -shift, axis=1)
                unwrap = cv.resize(aligned, (245, 40), interpolation=cv.INTER_LINEAR)
                canvas[y+178:y+218, x:x+245] = unwrap
        name = f"cross-{axle}.png"
        write_image(output / name, canvas)
        written.append(name)
    return written


def label_key(key):
    return "/".join(key)


def pair(reason, target, reference):
    main = compare(reference["descriptor"], target["descriptor"])
    sensitivity = [compare(reference["descriptor"], desc)["d_phase"] for desc in target["nearby"]]
    return dict(kind=reason, target=label_key(target["key"]), reference=label_key(reference["key"]),
                **main, d_phase_target_sensitivity=[min([main["d_phase"], *sensitivity]),
                                                     max([main["d_phase"], *sensitivity])])


def make_pairs(observations):
    rows = {observation["key"]: observation for observation in observations}
    baseline_views = {}
    for group, view, wheel in rows:
        if group == "R99":
            baseline_views.setdefault(wheel, []).append(view)
    comparisons = []
    for key, observation in rows.items():
        group, view, wheel = key
        if group != "R99":
            comparisons.append(pair("matched-angle", observation, rows["R99", view, wheel]))
        for other in baseline_views[wheel]:
            checkpoint = ("R99", other, wheel)
            if other != view:
                comparisons.append(pair("leave-view-out-r99", observation, rows[checkpoint]))
    for group in ("R99", "R100"):
        for wheel, views in baseline_views.items():
            for i, j in combinations(views, 2):
                if (group, i, wheel) in rows and (group, j, wheel) in rows:
                    comparisons.append(pair("within-group", rows[group, j, wheel], rows[group, i, wheel]))
    for group in ("R99", "R100", "retake"):
        for axle in ("front", "rear"):
            left, right = (group, "03", f"plus-x-{axle}"), (group, "06", f"minus-x-{axle}")
            if left in rows and right in rows:
                comparisons.append(pair("opposite-wheel-exploratory", rows[right], rows[left]))
    return comparisons


def summarize(comparisons):
    fields = ("d_phase", "d_magnitude", "d_fixed")
    buckets = {}
    for row in comparisons:
        label = (row["kind"], row["target"].split("/")[0])
        buckets.setdefault(label, []).append(row)
    return {
        "/".join(label): dict(n=len(rows), **{field: median(row[field] for row in rows) for field in fields})
        for label, rows in sorted(buckets.items())
    }


def paired_retakes(comparisons):
    lookup = {(row["kind"], row["target"], row["reference"]): row for row in comparisons}
    result = {}
    for kind in ("matched-angle", "leave-view-out-r99"):
        paired = []
        for row in comparisons:
            group, view, wheel = row["target"].split("/")
            if row["kind"] != kind or group != "retake":
                continue
            initial = lookup[kind, label_key(("R100", view, wheel)), row["reference"]]
            paired.append(dict(target=row["target"], reference=row["reference"],
                               initial=initial["d_phase"], retake=row["d_phase"]))
        if paired:
            result[kind] = dict(n=len(paired), pairs=paired,
                                median_initial=median(row["initial"] for row in paired),
                                median_retake=median(row["retake"] for row in paired))
    return result


def read_observations(args, calibration):
    observations, lookup, frames, geometry = [], {}, [], {}
    size = tuple(calibration["image_wh"])
    radius = calibration["rim_radius_m"]
    dirs = {"R99": args.r99, "R100": args.r100, "retake": args.retake}
    for view, camera in calibration["views"].items():
        geometry[view] = {}
        plans = {}
        for wheel, hub in calibration["wheels"].items():
            matrix, geo = wheel_plane(camera, np.asarray(hub), radius)
            _, supported = coordinates(matrix, RING, size[::-1])
            geo["eligible"] = (geo["incidence_cos"] >= MIN_INCIDENCE and
                               geo["minor_diameter_px"] >= MIN_MINOR_DIAMETER and bool(supported.all()))
            geometry[view][wheel] = geo
            if geo["eligible"]:
                plans[wheel] = matrix
        for group in GROUPS:
            directory = dirs[group]
            if directory is None:
                continue
            path = directory / f"{view}.png"
            if group == "retake" and not path.is_file():
                continue
            patch = cv.imread(str(path), cv.IMREAD_COLOR)
            if patch is None:
                raise ValueError(f"Unreadable image: {group}/{view}.png")
            height, width = patch.shape[:2]
            if width * size[1] != height * size[0]:
                raise ValueError(f"Aspect mismatch: {group}/{view}.png")
            frames.append(dict(group=group, view=view, wh=[width, height], sha256=digest(path)))
            if not plans:
                continue
            frame = cv.resize(patch, size, interpolation=cv.INTER_AREA)
            lookup[group, view] = frame
            for wheel, matrix in plans.items():
                descriptor, nearby, contrast, base = measurements(frame, matrix)
                observations.append(dict(key=(group, view, wheel), matrix=matrix, descriptor=descriptor,
                                         nearby=nearby, contrast=contrast, polar=base))
    return observations, lookup, frames, geometry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", required=True, type=Path)
    parser.add_argument("--r99", required=True, type=Path)
    parser.add_argument("--r100", required=True, type=Path)
    parser.add_argument("--retake", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    cv.ocl.setUseOpenCL(False)
    started = perf_counter()
    calibration = json.loads(args.calibration.read_text())
    observations, lookup, frames, geometry = read_observations(args, calibration)
    comparisons = make_pairs(observations)
    if not observations:
        raise ValueError("No visible wheel planes")
    controls = sample_controls(observations[0]["polar"])
    controls["synthetic_projection_recovery"] = projection_control(observations)
    args.output.mkdir(parents=True, exist_ok=True)
    files = write_review(args.output, observations, lookup, comparisons)
    revision = {
        "software": dict(python=".".join(map(str, sys.version_info[:3])), numpy=np.__version__,
                         opencv=cv.__version__, opencv_threads=cv.getNumThreads(), opencl=cv.ocl.useOpenCL()),
        "calibration_sha256": digest(args.calibration),
        "code_sha256": digest(Path(__file__)),
        "parameters": dict(samples=SAMPLES, ring_radii=RADII.tolist(), harmonics=[3, 18],
                           min_incidence_cos=MIN_INCIDENCE, min_minor_diameter_px=MIN_MINOR_DIAMETER,
                           target_sensitivity_offset_uv_scale=PERTURBATIONS),
        "frames": frames, "geometry": geometry, "controls": controls,
        "observations": [dict(id=label_key(row["key"]), angular_band_rms_luma=row["contrast"])
                         for row in observations],
        "comparisons": comparisons, "summary": summarize(comparisons),
        "paired_retakes": paired_retakes(comparisons),
        "diagnostics_sha256": {name: digest(args.output / name) for name in files},
        "elapsed_seconds": perf_counter() - started,
    }
    (args.output / "results.json").write_text(json.dumps(revision, indent=2, allow_nan=False) + "\n")
    print(f"{len(observations)} wheel observations, {len(comparisons)} comparisons, "
          f"{revision['elapsed_seconds']:.3f}s CPU wall time")
    for label, summary in revision["summary"].items():
        print(f'{label}: n={summary["n"]} D={summary["d_phase"]:.3f} '
              f'M={summary["d_magnitude"]:.3f} Fixed={summary["d_fixed"]:.3f}')


if __name__ == "__main__":
    main()
