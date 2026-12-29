"""CPU evaluation of held-out orthogonal analyzer pairs in DensePol outdoor captures."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import platform
import tarfile
from time import perf_counter

import numpy as np
import PIL
from PIL import Image


FRAME_SIZE = (1250, 1250)
AXIS = np.arange(90)
ANGLES = np.deg2rad(2 * AXIS)
DESIGN = np.column_stack((np.cos(ANGLES), np.sin(ANGLES)))
DN_RANGE = (8, 250)
FOLD_COUNT = 3
MIN_GAIN = 0.10

REGION_CLASS = {
    "front-side-window": "window",
    "rear-side-window": "window",
    "door-paint": "paint",
    "wheel-region": "wheel",
    "roof-glare": "glare",
    "door-glare": "glare",
}


def read_member(tar, key):
    member = tar.getmember(key)
    if not member.isfile() or member.size > 10_000_000:
        raise ValueError(f"Invalid archive member: {key}")
    with tar.extractfile(member) as stream:
        return stream.read()


def green_mask(bounds):
    x0, y0, x1, y1 = bounds
    if not (0 <= x0 < x1 <= FRAME_SIZE[0] and 0 <= y0 < y1 <= FRAME_SIZE[1]):
        raise ValueError(f"Invalid region coordinates: {bounds}")
    row, column = np.ogrid[y0:y1, x0:x1]
    return (row + column) % 2 == 1


def read_capture(directory, capture):
    path = directory / capture["archive"]
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != capture["sha256"]:
        raise ValueError(f"Release checksum mismatch: {capture['archive']}")

    sample = capture["sample"]
    masks = {name: green_mask(bounds) for name, bounds in capture["regions"].items()}
    values = {
        name: np.empty((180, int(mask.sum())), dtype=np.uint8)
        for name, mask in masks.items()
    }
    with tarfile.open(path, "r:") as tar:
        inventory = json.loads(read_member(tar, f"{sample}/checksums.json"))
        checksums = {entry["path"]: entry for entry in inventory}
        for angle in range(180):
            key = f"frames/{angle:03d}.png"
            data = read_member(tar, f"{sample}/{key}")
            expected = checksums[key]
            if len(data) != expected["bytes"] or hashlib.sha256(data).hexdigest() != expected["sha256"]:
                raise ValueError(f"Frame checksum mismatch: {sample}/{key}")
            with Image.open(io.BytesIO(data)) as image:
                if image.mode != "L" or image.size != FRAME_SIZE:
                    raise ValueError(f"Expected uint8 Bayer frame: {sample}/{key}")
                frame = np.asarray(image)
            for name, (x0, y0, x1, y1) in capture["regions"].items():
                values[name][angle] = frame[y0:y1, x0:x1][masks[name]]

    return {
        "sample": sample,
        "archive": capture["archive"],
        "bytes": path.stat().st_size,
        "sha256": digest,
        "verified_frames": 180,
    }, {(sample, name): frames for name, frames in values.items()}


def pair_measurements(frames, sites, angles):
    first = frames[angles][:, sites].astype(np.float64)
    second = frames[angles + 90][:, sites].astype(np.float64)
    return (first - second) * 0.5, (first + second) * 0.5


def fit_region(frames, train):
    train_frames = frames[np.concatenate((train, train + 90))]
    sites = (train_frames.min(axis=0) >= DN_RANGE[0]) & (train_frames.max(axis=0) <= DN_RANGE[1])
    if not sites.any():
        raise ValueError("No green sites within the training range")
    difference, mean = pair_measurements(frames, sites, train)
    scale = mean.mean(axis=0)
    coefficients = np.linalg.pinv(DESIGN[train]) @ (difference / scale)
    return sites, scale, coefficients


def transfer_signature(target, signatures, same_class):
    donors = [
        key for key in signatures
        if key[0] != target[0]
        and (not same_class or REGION_CLASS[key[1]] == REGION_CLASS[target[1]])
    ]
    if not donors:
        return None, []
    coefficient = np.mean([signatures[key] for key in donors], axis=0)
    return coefficient, ["/".join(key) for key in donors]


def quantiles(values):
    return dict(zip(("p10", "p50", "p90"), np.percentile(values, (10, 50, 90)).tolist()))


def error_stats(error, scale):
    rmse = np.sqrt(np.mean(error**2, axis=0))
    return {"dn": quantiles(rmse), "pct_of_training_mean": quantiles(100 * rmse / scale)}


def evaluate_fold(regions, train, test):
    fits = {key: fit_region(frames, train) for key, frames in regions.items()}
    signatures = {key: np.median(fit[2], axis=1) for key, fit in fits.items()}
    scores = {}
    for key, frames in regions.items():
        sites, scale, local = fits[key]
        observed, midpoint = pair_measurements(frames, sites, test)
        design = DESIGN[test]
        models = {
            "zero": error_stats(observed, scale),
            "local": error_stats(design @ local * scale - observed, scale),
        }
        baseline = models["zero"]["pct_of_training_mean"]["p50"]
        transfers = {}
        for name, same_class in (("other_sweeps_pool", False), ("other_sweeps_same_class", True)):
            coefficient, donors = transfer_signature(key, signatures, same_class)
            if coefficient is not None:
                predicted = (design @ coefficient)[:, None] * scale
                transfers[name] = {"donors": donors, "normalized_coefficients": coefficient.tolist()}
                models[name] = error_stats(predicted - observed, scale)

        mean_error = error_stats(midpoint - scale, scale)
        modulation = np.linalg.norm(local, axis=0)
        amplitude = scale * modulation
        scores["/".join(key)] = {
            "green_sites": int(frames.shape[1]),
            "accepted_training_sites": int(sites.sum()),
            "normalized_local_signature": signatures[key].tolist(),
            "training_modulation_pct": quantiles(100 * modulation),
            "training_modulation_amplitude_dn": quantiles(amplitude),
            "training_unmodulated_floor_dn": quantiles(scale - amplitude),
            "training_fit_modulation_exceeds_mean": int((modulation > 1).sum()),
            "test_dn_outside_training_range": int(
                ((midpoint + observed < DN_RANGE[0]) | (midpoint + observed > DN_RANGE[1])).sum()
                + ((midpoint - observed < DN_RANGE[0]) | (midpoint - observed > DN_RANGE[1])).sum()
            ),
            "test_pair_mean_error": mean_error,
            "difference_models": models,
            "cross_sweep_transfers": transfers,
            "gain_pct_vs_zero": {
                model: 100 * (1 - metrics["pct_of_training_mean"]["p50"] / baseline)
                if baseline > 0 else None
                for model, metrics in models.items() if model != "zero"
            },
        }
    return scores


def median(values):
    return float(np.median(list(values)))


def summarize(folds):
    summary = {}
    for key in folds[0]["regions"]:
        rows = [fold["regions"][key] for fold in folds]
        model_names = rows[0]["difference_models"]
        normalized = {
            name: median(row["difference_models"][name]["pct_of_training_mean"]["p50"] for row in rows)
            for name in model_names
        }
        gains = {}
        for name in model_names:
            if name == "zero":
                continue
            per_fold = [row["gain_pct_vs_zero"][name] for row in rows]
            gains[name] = {
                "folds_pct": per_fold,
                "aggregate_pct": 100 * (1 - normalized[name] / normalized["zero"])
                if normalized["zero"] > 0 else None,
            }
        same = gains.get("other_sweeps_same_class")
        passed = None
        if same is not None:
            passed = (
                same["aggregate_pct"] is not None
                and same["aggregate_pct"] >= 100 * MIN_GAIN
                and all(gain is not None and gain >= 0 for gain in same["folds_pct"])
            )

        summary[key] = {
            "class": REGION_CLASS[key.split("/")[1]],
            "green_sites": rows[0]["green_sites"],
            "accepted_training_sites_range": [
                min(row["accepted_training_sites"] for row in rows),
                max(row["accepted_training_sites"] for row in rows),
            ],
            "training_modulation_pct_p50_median_fold": median(
                row["training_modulation_pct"]["p50"] for row in rows
            ),
            "test_pair_mean_error_pct_p50_median_fold": median(
                row["test_pair_mean_error"]["pct_of_training_mean"]["p50"] for row in rows
            ),
            "test_difference_error_pct_p50_median_fold": normalized,
            "test_difference_error_dn_p50_median_fold": {
                name: median(row["difference_models"][name]["dn"]["p50"] for row in rows)
                for name in model_names
            },
            "gain_pct_vs_zero": gains,
            "same_class_passed": passed,
        }
    return summary


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive_directory", type=Path)
    parser.add_argument("output_directory", type=Path)
    parser.add_argument("--manifest", type=Path, default=Path(__file__).with_name("sweeps.json"))
    args = parser.parse_args()
    args.output_directory.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    manifest = json.loads(args.manifest.read_text())
    archives = []
    regions = {}
    archive_seconds = []
    for capture in manifest["captures"]:
        archive_start = perf_counter()
        check, values = read_capture(args.archive_directory, capture)
        archives.append(check)
        regions.update(values)
        archive_seconds.append({"archive": check["archive"], "verify_decode_s": perf_counter() - archive_start})

    folds = []
    fold_seconds = []
    for test in np.array_split(AXIS, FOLD_COUNT):
        fold_start = perf_counter()
        train = np.setdiff1d(AXIS, test)
        folds.append({
            "test_first_angles_deg": test.tolist(),
            "training_first_angles_deg": train.tolist(),
            "regions": evaluate_fold(regions, train, test),
        })
        fold_seconds.append(perf_counter() - fold_start)

    summary = summarize(folds)
    is_eligible = [row["same_class_passed"] for row in summary.values() if row["same_class_passed"] is not None]
    write_json(args.output_directory / "results.json", {
        "release": manifest["release"],
        "license": manifest["license"],
        "frame_wh": list(FRAME_SIZE),
        "sampling": "nominal analyzer indices; all RGGB green sites in fixed boxes; uint8 DN",
        "training_dn_range_inclusive": list(DN_RANGE),
        "archives": archives,
        "folds": folds,
        "summary": summary,
        "same_class_gate": {
            "minimum_aggregate_gain_pct": 100 * MIN_GAIN,
            "maximum_worse_folds_per_region": 0,
            "passed_regions": sum(is_eligible),
            "eligible_regions": len(is_eligible),
            "all_eligible_passed": bool(is_eligible) and all(is_eligible),
        },
    })
    write_json(args.output_directory / "timing.json", {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pillow": PIL.__version__,
        "archive_seconds": archive_seconds,
        "fold_seconds": fold_seconds,
        "total_seconds": perf_counter() - started,
    })


if __name__ == "__main__":
    main()
