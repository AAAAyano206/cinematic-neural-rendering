"""Audit held-out analyzer angles in real DensePol v1.0 outdoor Bayer sweeps."""

import argparse
import hashlib
import json
from pathlib import Path
import tarfile

import cv2
import numpy as np


ANGLES = np.arange(180)
HOLDOUT = ANGLES[ANGLES % 5 == 2]
REFERENCE = ANGLES[ANGLES % 5 != 2]
SUBSETS = {4: ANGLES[::45], 12: ANGLES[::15], 36: ANGLES[::5], 144: REFERENCE}
FOUR_ANGLE_OFFSETS = np.arange(0, 45, 5)
LOW_DN = 8
HIGH_DN = 250
MODULATION_FLOOR = 0.05
FRAME_SHAPE = (1250, 1250)


def analyzer_design(degrees):
    phase = np.deg2rad(2.0 * np.asarray(degrees))
    return np.column_stack((np.ones(phase.shape), np.cos(phase), np.sin(phase)))


def fit_harmonic(degrees, values):
    design = analyzer_design(degrees)
    if np.linalg.matrix_rank(design) != 3:
        raise ValueError("Analyzer angles do not constrain three coefficients")
    return np.linalg.lstsq(design, values, rcond=None)[0]


def polarization(coefficients):
    mean, cosine, sine = coefficients
    amplitude = np.hypot(cosine, sine)
    degree = np.divide(amplitude, mean, out=np.full_like(mean, np.nan), where=mean > 0)
    angle = np.rad2deg(np.arctan2(sine, cosine)) * 0.5 % 180.0
    return degree, angle


def axial_error_degrees(first, second):
    return np.abs((first - second + 90.0) % 180.0 - 90.0)


def quantiles(values):
    if values.size == 0:
        return None
    return {k: round(float(v), 6) for k, v in zip(("p10", "p50", "p90"), np.percentile(values, (10, 50, 90)))}


def gray_sites(bounds, shape=FRAME_SHAPE):
    """Use green sensor sites of RGGB, including the original crop parity."""
    x0, y0, x1, y1 = bounds
    if not (0 <= x0 < x1 <= shape[1] and 0 <= y0 < y1 <= shape[0]):
        raise ValueError("Region lies outside the frame")
    y, x = np.ogrid[y0:y1, x0:x1]
    return (y + x) % 2 == 1


def check_training_range(training):
    finite = np.all(np.isfinite(training), axis=0)
    dark = training.min(axis=0) < LOW_DN
    bright = training.max(axis=0) > HIGH_DN
    return finite & ~dark & ~bright, dark, bright


def report_region(samples):
    valid, dark, bright = check_training_range(samples[REFERENCE])
    result = {
        "green_sites": samples.shape[1],
        "accepted_sites": int(valid.sum()),
        "dark_rejected": int(dark.sum()),
        "bright_rejected": int(bright.sum()),
    }
    if not valid.any():
        return result

    observations = samples[:, valid].astype(np.float64)
    truth = observations[HOLDOUT]
    reference_coefficients = fit_harmonic(REFERENCE, observations[REFERENCE])
    ref_degree, ref_angle = polarization(reference_coefficients)
    modulated = ref_degree >= MODULATION_FLOOR
    heldout_outside_range = (truth < LOW_DN) | (truth > HIGH_DN)
    constant_difference = truth - observations[SUBSETS[4]].mean(axis=0)
    result.update({
        "reference_mean_dn": quantiles(reference_coefficients[0]),
        "reference_dolp": quantiles(ref_degree),
        "aolp_supported_sites": int(modulated.sum()),
        "holdout_outside_training_dn_range": int(heldout_outside_range.sum()),
        "constant4_holdout_rmse_dn": quantiles(np.sqrt((constant_difference**2).mean(axis=0))),
    })

    test_design = analyzer_design(HOLDOUT)
    models = {}
    for count, subset in SUBSETS.items():
        coefficients = fit_harmonic(subset, observations[subset])
        degree, angle = polarization(coefficients)
        difference = truth - test_design @ coefficients
        rmse = np.sqrt((difference**2).mean(axis=0))
        models[str(count)] = {
            "holdout_rmse_dn": quantiles(rmse),
            "holdout_normalized_rmse_percent": quantiles(100 * rmse / reference_coefficients[0]),
            "dolp_absolute_difference": quantiles(np.abs(degree - ref_degree)),
            "aolp_axial_difference_deg": quantiles(axial_error_degrees(angle[modulated], ref_angle[modulated])),
            "aolp_supported_sites_predicted_dolp_below_floor": int((modulated & (degree < MODULATION_FLOOR)).sum()),
        }
    result["models"] = models
    phase_errors = {"0": models["4"]["holdout_rmse_dn"]["p50"]}
    for offset in FOUR_ANGLE_OFFSETS[1:]:
        subset = SUBSETS[4] + offset
        coefficients = fit_harmonic(subset, observations[subset])
        difference = truth - test_design @ coefficients
        phase_errors[str(offset)] = round(float(np.median(np.sqrt((difference**2).mean(axis=0)))), 6)
    result["four_angle_phase_holdout_rmse_dn_p50"] = phase_errors
    return result


def read_bytes(archive, key):
    member = archive.getmember(key)
    if not member.isfile() or member.size > 10_000_000:
        raise ValueError(f"Expected a regular file under 10 MB at {key}")
    with archive.extractfile(member) as stream:
        return stream.read()


def read_frame(archive, key, expected):
    data = read_bytes(archive, key)
    if len(data) != expected["bytes"] or hashlib.sha256(data).hexdigest() != expected["sha256"]:
        raise ValueError(f"Frame checksum mismatch at {key}")
    raw = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if raw is None or raw.shape != FRAME_SHAPE or raw.dtype != np.uint8:
        raise ValueError(f"Expected a {FRAME_SHAPE} uint8 Bayer frame at {key}")
    return raw


def audit_capture(root, capture):
    path = root / capture["archive"]
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != capture["sha256"]:
        raise ValueError(f"Release checksum mismatch for {capture['archive']}")

    sample = capture["sample"]
    region_masks = {name: gray_sites(bounds) for name, bounds in capture["regions"].items()}
    measurements = {
        name: np.empty((len(ANGLES), int(mask.sum())), dtype=np.uint8)
        for name, mask in region_masks.items()
    }
    with tarfile.open(path, "r:") as archive:
        inventory = json.loads(read_bytes(archive, f"{sample}/checksums.json"))
        checksums = {entry["path"]: entry for entry in inventory}
        for angle in ANGLES:
            frame_key = f"frames/{angle:03d}.png"
            raw = read_frame(archive, f"{sample}/{frame_key}", checksums[frame_key])
            for name, (x0, y0, x1, y1) in capture["regions"].items():
                measurements[name][angle] = raw[y0:y1, x0:x1][region_masks[name]]

    return {
        "sample": sample,
        "bytes": path.stat().st_size,
        "archive": capture["archive"],
        "sha256": digest,
        "frames_verified": len(ANGLES),
        "regions": {name: report_region(values) for name, values in measurements.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive_directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--manifest", type=Path, default=Path(__file__).with_name("sweeps.json"))
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    cv2.setNumThreads(1)
    output = {
        "release": manifest["release"],
        "license": manifest["license"],
        "frame_shape_yx": list(FRAME_SHAPE),
        "sampling": "nominal analyzer degrees; raw RGGB green sites, uint8 digital numbers",
        "reference_train_dn_range_inclusive": [LOW_DN, HIGH_DN],
        "aolp_reference_dolp_floor": MODULATION_FLOOR,
        "holdout_angles_deg": HOLDOUT.tolist(),
        "train_angles_deg": {str(count): angles.tolist() for count, angles in SUBSETS.items()},
        "captures": [audit_capture(args.archive_directory, capture) for capture in manifest["captures"]],
    }
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
