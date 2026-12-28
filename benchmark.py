"""Recompute the historical benchmark or score user-supplied PNG sequences."""

import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np

from temporal import CUTS, HIRES, jitter

EVIDENCE = Path(__file__).resolve().parent / "evidence"
METHODS = ("original_lanczos", "original_dlss", "matched_lanczos",
           "matched_dlss", "dlaa", "native")
BRANCHES = ("frames", "matched", "dlaa")
METRICS = ("psnr_to_native", "ssaa_psnr", "ssaa_ssim_y", "mae", "temporal_error")


def lum(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def ssim(x, y):
    x, y = lum(x).astype("f"), lum(y).astype("f")

    def blur(image):
        return cv2.GaussianBlur(image, (11, 11), 1.5)

    mx, my = blur(x), blur(y)
    vx, vy = blur(x * x) - mx * mx, blur(y * y) - my * my
    cov = blur(x * y) - mx * my
    return float(np.mean(
        ((2 * mx * my + 6.5025) * (2 * cov + 58.5225))
        / ((mx * mx + my * my + 6.5025) * (vx + vy + 58.5225))
    ))


def frame_metrics(image, native, previous_diff=None, ssaa=None):
    diff = lum(image).astype(np.int16) - lum(native).astype(np.int16)
    result = {"mae": float(np.abs(diff).mean())}
    if image is not native:
        result["psnr_to_native"] = float(cv2.PSNR(image, native))
    if ssaa is not None:
        result["ssaa_psnr"] = float(cv2.PSNR(image, ssaa))
        result["ssaa_ssim_y"] = ssim(image, ssaa)
    if previous_diff is not None:
        result["temporal_error"] = float(np.abs(diff - previous_diff).mean())
    return result, diff


def aggregate(rows):
    expected_indices = list(range(CUTS[-1]))
    if [row["i"] for row in rows] != expected_indices:
        raise ValueError("Expected 360 rows in chronological order")
    if [row["i"] for row in rows if row["shot_start"]] != list(CUTS[:-1]):
        raise ValueError("Shot-start flags disagree with the frozen cuts")
    for row in rows:
        for method in METHODS:
            keys = set(row[method])
            required = {"mae"}
            if method != "native":
                required.add("psnr_to_native")
            if row["i"] in HIRES:
                required.update(("ssaa_psnr", "ssaa_ssim_y"))
            if not row["shot_start"]:
                required.add("temporal_error")
            if keys != required or not all(math.isfinite(v) for v in row[method].values()):
                raise ValueError(f"Invalid metric fields at frame {row['i']}, {method}")

    report = {}
    for scene, frames in (("all", rows), ("harbor", rows[:168]), ("night", rows[168:])):
        report[scene] = {}
        for method in METHODS:
            report[scene][method] = {}
            for key in METRICS:
                values = [row[method][key] for row in frames if key in row[method]]
                if values:
                    report[scene][method][key] = round(float(np.mean(values)), 5)

    def wins(frames, key):
        return sum(row["matched_dlss"][key] > row["matched_lanczos"][key] for row in frames)

    report["improved_frames"] = wins(rows, "psnr_to_native")
    report["improved_ssaa"] = wins([rows[frame] for frame in HIRES], "ssaa_psnr")
    return report


def timing_summary():
    with (EVIDENCE / "ngx-timings.csv").open(newline="") as source:
        rows = list(csv.DictReader(source))
    if {row["branch"] for row in rows} != set(BRANCHES):
        raise ValueError("Expected all three NGX branches")
    result = {}
    for branch in BRANCHES:
        take = [row for row in rows if row["branch"] == branch]
        if [int(row["index"]) for row in take] != list(range(CUTS[-1])):
            raise ValueError(f"Invalid NGX frame sequence for {branch}")
        for frame, row in enumerate(take):
            projected_shift = [-x for x in jitter(frame)]
            logged_shift = [float(row["jitter_x"]), float(row["jitter_y"])]
            if (int(row["frame"]) != frame or row["status"] != "0x1"
                    or int(row["reset"]) != int(frame in CUTS[:-1])
                    or not np.allclose(logged_shift, projected_shift, atol=0.000501, rtol=0)):
                raise ValueError(f"Invalid NGX receipt at {branch} frame {frame}")
        times = np.array([float(row["gpu_wait_ms"]) for row in take])
        if not np.isfinite(times).all() or (times <= 0).any():
            raise ValueError(f"Invalid NGX timings for {branch}")
        result[branch] = {
            "success_frames": len(take),
            "ngx_median_ms": float(np.median(times)),
            "ngx_p95_ms": float(np.percentile(times, 95)),
            "ngx_sum_s": float(times.sum() / 1000),
        }
    return result


def historical():
    report = aggregate(json.loads((EVIDENCE / "metrics.json").read_text()))
    expected = json.loads((EVIDENCE / "summary.json").read_text())
    for key, values in report.items():
        if values != expected[key]:
            raise ValueError(f"Historical summary differs at {key}")
    report["runtime"] = timing_summary()
    for branch, values in report["runtime"].items():
        for key in ("ngx_median_ms", "ngx_p95_ms", "ngx_sum_s"):
            if not math.isclose(values[key], expected["runtime"][branch][key], rel_tol=1e-9):
                raise ValueError(f"Historical timing differs for {branch}: {key}")
    return report


def load_png(root, method, frame):
    path = root / method / f"{frame:03d}.png"
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    if image.shape != (960, 1920, 3):
        raise ValueError(f"{path} must be a 1920x960 image")
    return image


def evaluate_sequence(root):
    rows = []
    previous = {}
    for i in range(CUTS[-1]):
        start = i in CUTS[:-1]
        native = load_png(root, "native", i)
        ssaa = load_png(root, "ssaa", i) if i in HIRES else None
        row = {"i": i, "shot_start": start}
        for method in METHODS:
            image = native if method == "native" else load_png(root, method, i)
            previous_diff = None if start else previous[method]
            row[method], previous[method] = frame_metrics(image, native, previous_diff, ssaa)
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence", type=Path, help="Directory containing precomputed method PNGs")
    parser.add_argument("--metrics-out", type=Path, help="Save new per-frame metrics as JSON")
    args = parser.parse_args()
    if args.metrics_out and not args.sequence:
        parser.error("--metrics-out requires --sequence")
    if args.sequence:
        rows = evaluate_sequence(args.sequence)
        report = aggregate(rows)
        if args.metrics_out:
            args.metrics_out.write_text(json.dumps(rows, indent=2) + "\n")
    else:
        report = historical()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
