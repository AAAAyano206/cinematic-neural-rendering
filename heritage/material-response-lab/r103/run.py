"""Run R103 with authorized R98 tracks and RGB-D photos. Export aggregate statistics only."""

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import cv2
import numpy as np

from paint_response import (
    AZIMUTH_BINS, ELEVATION_BINS, F0, GAIN_MAX, LOBE_WIDTHS, LUMA,
    background_samples, build_probe, fit_response, photo_bins, reflect,
    to_display, track_means, unit, world_basis,
)


BLOCKS = (("high", 0, 45), ("middle", 46, 89), ("low", 90, 133))
EXCLUDED = (12, 13, 15, 27, 28, 33, 38, 63, 71, 75, 78, 90, 98, 102, 103, 118, 124)
BRANCHES = ("fixed", "mirror", "view", "rotated", "shuffled", "frozen_turn")
MIN_COVERAGE = 0.25
GATE_MARGIN = 0.5
SEED = 103


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def frame_split(obs, lo, hi, count):
    camera, tracks = obs["camera"], obs["tracks"]
    held = (camera >= lo) & (camera <= hi)
    votes = np.bincount(tracks[~held], minlength=count)
    supported = held & (votes[tracks] >= 3)
    views, counts = np.unique(camera[supported], return_counts=True)
    score = supported & np.isin(camera, views[counts >= 30])
    if len(np.unique(camera[score])) < 3:
        raise ValueError(f"fewer than three scorable photographs in block {lo}–{hi}")
    return ~held, score


def read_observations(path):
    shapes = {"rgb": (3,), "normal": (3,), "view": (3,), "tracks": (), "region": (),
              "camera": (), "dz": ()}
    with np.load(path, allow_pickle=False) as data:
        obs = {key: data[key] for key in shapes}
    size = len(obs["tracks"])
    if not size or any(obs[key].shape != (size, *shape) for key, shape in shapes.items()):
        raise ValueError("expected R98 observation arrays with matching row counts")
    if not all(np.isfinite(values).all() for values in obs.values()):
        raise ValueError("observations must be finite")
    for key in ("tracks", "region", "camera"):
        if obs[key].dtype.kind not in "iu" or np.min(obs[key]) < 0:
            raise ValueError("expected nonnegative integer track, region and camera IDs")
    if np.max(obs["camera"]) > 133 or np.any(np.isin(obs["camera"], EXCLUDED)):
        raise ValueError("observations include a camera outside the fixed eligible set")
    if np.any((obs["rgb"] < 0) | (obs["rgb"] > 1)) or np.any(obs["dz"] < 0):
        raise ValueError("expected display-linear RGB and nonnegative depth errors")
    return obs


def make_background(root, intrinsics, poses, depth, cameras, photo_hashes):
    center, basis = world_basis(poses[cameras])
    rasters, counts = [], []
    for camera in cameras:
        payload = (root / f"{camera:03d}.jpg").read_bytes()
        checksum = sha(payload)
        if camera in photo_hashes and photo_hashes[camera] != checksum:
            raise ValueError("a photograph changed during the run")
        photo_hashes[int(camera)] = checksum
        image = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None or image.shape != (720, 960, 3):
            raise ValueError(f"expected a 960x720 JPEG for camera {camera}")
        directions, rgb = background_samples(image[:, :, ::-1], depth[camera], intrinsics[camera],
                                              poses[camera], center)
        rasters.append(photo_bins(directions, rgb, basis))
        counts.append(len(directions))
    return build_probe(rasters, basis), basis[:, 1], counts


def shuffle_normals(obs):
    """Permute whole track normals within each door, retaining all within-track geometry."""
    _, rows, index = np.unique(obs["tracks"], return_index=True, return_inverse=True)
    normals = obs["normal"][rows]
    regions = obs["region"][rows]
    if not np.array_equal(regions[index], obs["region"]) or not np.allclose(normals[index], obs["normal"]):
        raise ValueError("every track must have a single region and a fixed normal")
    rng = np.random.default_rng(SEED)
    shuffled = normals.copy()
    for region in np.unique(regions):
        ids = np.flatnonzero(regions == region)
        shuffled[ids] = normals[rng.permutation(ids)]
    return shuffled[index]


def turn_half(directions, up):
    return 2 * (directions @ up)[:, None] * up - directions


def trained_branch(probe, directions, cosine, obs, train, score, w, track_count):
    fits = []
    for width in LOBE_WIDTHS:
        training_features, _ = probe.sample(directions[train], cosine[train], width)
        fit = fit_response(obs["tracks"][train], obs["rgb"][train], training_features, w, track_count)
        fits.append((width, fit))
    width, fit = min(fits, key=lambda choice: choice[1].train_mse)
    features, coverage = probe.sample(directions[score], cosine[score], width)
    return fit, width, features, coverage, {
        str(int(angle)): {"train_linear_mse": result.train_mse, "gain": result.gain}
        for angle, result in fits
    }


def frame_scores(truth, predicted, camera, covered):
    errors = {key: np.abs(to_display(value) - to_display(truth)).mean(axis=1)
              for key, value in predicted.items()}
    luma = to_display(truth) @ LUMA
    rows = []
    for view in np.unique(camera):
        on_frame = camera == view
        bright = on_frame & (luma >= np.quantile(luma[on_frame], 0.9))
        rows.append({
            "frame": int(view), "points": int(on_frame.sum()), "bright_points": int(bright.sum()),
            "common_direct_points": int((on_frame & covered).sum()),
            "mae_srgb8": {key: float(value[on_frame].mean()) for key, value in errors.items()},
            "bright_mae_srgb8": {key: float(value[bright].mean()) for key, value in errors.items()},
        })
    return rows, errors


def paired_changes(tracks, direction, truth, predicted):
    first, second, angles = [], [], []
    for track in np.unique(tracks):
        rows = np.flatnonzero(tracks == track)
        local = unit(direction[rows])
        dots = local @ local.T
        low = np.triu_indices(len(rows), k=1)
        if not len(low[0]):
            continue
        chosen = int(np.argmin(dots[low]))
        a, b = (ids[chosen] for ids in low)
        angle = np.rad2deg(np.arccos(np.clip(dots[a, b], -1, 1)))
        if angle >= 5.0:
            first.append(rows[a])
            second.append(rows[b])
            angles.append(angle)
    if not angles:
        return {"pairs": 0, "luma_diff_mae_linear": dict.fromkeys(predicted), "angle_deg_median": None}
    actual = (truth[second] - truth[first]) @ LUMA
    return {
        "pairs": len(angles),
        "angle_deg_median": float(np.median(angles)),
        "luma_diff_mae_linear": {
            key: float(np.mean(np.abs((value[second] - value[first]) @ LUMA - actual)))
            for key, value in predicted.items()
        },
    }


def describe_folds(first, second):
    ids = np.intersect1d(first["tested_tracks"], second["tested_tracks"])
    if not len(ids):
        return {"common_tested_tracks": 0}
    delta = {}
    for branch in ("fixed", "mirror"):
        a, b = (record["intercepts"][branch][ids] for record in (first, second))
        error = np.abs(to_display(a) - to_display(b)).mean(axis=1)
        delta[branch] = {"median_srgb8": float(np.median(error)), "p90_srgb8": float(np.quantile(error, 0.9))}
    return {"common_tested_tracks": len(ids), "fixed_item_drift": delta}


def summarize(rows, field):
    return {name: float(np.mean([row[field][name] for row in rows])) for name in BRANCHES}


def run_fold(label, lo, hi, obs, gaze, capture, photo_hashes):
    root, intrinsics, poses, depth = capture
    started = time.perf_counter()
    track_count = int(obs["tracks"].max()) + 1
    train, score = frame_split(obs, lo, hi, track_count)
    cameras = np.array([i for i in range(len(poses)) if i not in EXCLUDED and not lo <= i <= hi])
    if np.setdiff1d(obs["camera"][train], cameras).size or np.isin(obs["camera"][score], cameras).any():
        raise ValueError("background and track training must both exclude the reserved lap")
    probe, up, sample_counts = make_background(root, intrinsics, poses, depth, cameras, photo_hashes)
    probe_done = time.perf_counter()
    mirror, cosine = reflect(obs["normal"], gaze)
    shuffled, shuffled_cosine = reflect(shuffle_normals(obs), gaze)
    rotated = turn_half(mirror, up)
    forms = {"mirror": (mirror, cosine), "view": (gaze, cosine),
             "rotated": (rotated, cosine), "shuffled": (shuffled, shuffled_cosine)}
    first_ids, target_ids = obs["tracks"][train], obs["tracks"][score]
    weights = 1 / (1 + (obs["dz"][train] / 0.02)**2)
    weights /= np.bincount(first_ids, weights, minlength=track_count)[first_ids]
    base = track_means(obs["rgb"][train], first_ids, weights, track_count)
    truth, target_cameras = obs["rgb"][score], obs["camera"][score]
    predictions, settings, coverage = {"fixed": base[target_ids]}, {}, {}
    for name, (directions, cosines) in forms.items():
        fit, width, features, direct, trials = trained_branch(probe, directions, cosines,
                                                              obs, train, score, weights, track_count)
        intercept, reflection = fit.components(target_ids, features)
        predictions[name] = intercept + reflection
        coverage[name] = direct
        settings[name] = {
            "width_deg": width, "gain": fit.gain, "train_linear_mse": fit.train_mse, "trials": trials,
            "direct_weight_median": float(np.median(direct)),
            "points_at_least_25pct_direct": int((direct >= MIN_COVERAGE).sum()),
            "mean_srgb8_contribution": float(np.abs(to_display(predictions[name]) - to_display(intercept)).mean()),
        }
        if name == "mirror":
            mirror_fit = fit
            modified_features, direct_turn = probe.sample(rotated[score], cosine[score], width)
            predictions["frozen_turn"] = intercept + fit.gain * modified_features
            coverage["frozen_turn"] = direct_turn
    common = np.logical_and.reduce([mask >= MIN_COVERAGE for mask in coverage.values()])
    rows, errors = frame_scores(truth, predictions, target_cameras, common)
    stats = {
        "held_lap": label, "held_range": [lo, hi], "probe_source_camera_count": len(cameras),
        "probe_source_cameras": cameras.tolist(), "training_track_observations": int(train.sum()),
        "background_returns": int(sum(sample_counts)), "background_cameras_with_returns": sum(n > 0 for n in sample_counts),
        "observed_direction_cells": int(probe.observed.sum()),
        "observed_solid_angle_fraction": float(probe.area[probe.observed].sum() / probe.area.sum()),
        "probe_display_linear_mean_luma_before_normalization": probe.mean_luma,
        "observed_cell_count_by_elevation": probe.observed.reshape(ELEVATION_BINS, AZIMUTH_BINS).sum(axis=1).tolist(),
        "tested_observations": int(score.sum()), "tested_frames": len(rows), "frame_scores": rows,
        "frame_mean_mae_srgb8": summarize(rows, "mae_srgb8"),
        "frame_mean_bright_mae_srgb8": summarize(rows, "bright_mae_srgb8"),
        "refitted": settings,
        "common_direct_support": {
            "points": int(common.sum()), "frames": int(len(np.unique(target_cameras[common]))),
            "point_mean_mae_srgb8": {name: float(errors[name][common].mean()) if common.any() else None
                                     for name in BRANCHES},
        },
        "paired_change": paired_changes(target_ids, mirror[score], truth, predictions),
        "mean_frozen_turn_delta_srgb8": float(np.mean(np.abs(to_display(predictions["mirror"]) -
                                                           to_display(predictions["frozen_turn"])))),
        "mean_abs_fixed_term_change_srgb8": float(np.mean(np.abs(to_display(mirror_fit.base[target_ids]) -
                                                               to_display(base[target_ids])))),
    }
    stats["runtime"] = {"probe_seconds": round(probe_done - started, 4),
                        "fit_score_seconds": round(time.perf_counter() - probe_done, 4)}
    return stats, {"tested_tracks": np.unique(target_ids), "intercepts": {"mirror": mirror_fit.base, "fixed": base}}


def run(observations, capture):
    started = time.perf_counter()
    obs = read_observations(observations)
    scan = capture / "scan.npz"
    with np.load(scan, allow_pickle=False) as data:
        intrinsics, poses, depth = [data[key] for key in ("K", "pose", "z")]
    if (intrinsics.shape, poses.shape, depth.shape) != ((134, 3, 3), (134, 4, 4), (134, 192, 256)):
        raise ValueError("expected the 134-view R98 RGB-D calibration")
    photo_hashes = {}
    results = [run_fold(label, lo, hi, obs, unit(obs["view"]), (capture, intrinsics, poses, depth), photo_hashes)
               for label, lo, hi in BLOCKS]
    folds = [stats for stats, _ in results]
    frames = [row for fold in folds for row in fold["frame_scores"]]
    means = summarize(frames, "mae_srgb8")
    controls = ("fixed", "view", "rotated", "shuffled")
    return {
        "run_id": "r103-background-probe",
        "input": {
            "observations_sha256": sha(observations.read_bytes()), "scan_sha256": sha(scan.read_bytes()),
            "jpeg_hash_manifest_sha256": sha(json.dumps(photo_hashes, sort_keys=True).encode()),
            "jpeg_count": len(photo_hashes), "observation_count": len(obs["rgb"]),
            "track_count": int(len(np.unique(obs["tracks"]))),
        },
        "protocol": {
            "angular_cells_yaw_pitch": [AZIMUTH_BINS, ELEVATION_BINS], "widths_deg": LOBE_WIDTHS,
            "minimum_cell_views": 2, "background_exclusion_m": 3.2, "depth_stride": 2,
            "background_depth_range_m": [0.5, 25.0], "response_gain_range": [0.0, GAIN_MAX], "f0": F0,
            "shuffled_normals_seed": SEED, "direct_weight_floor": MIN_COVERAGE, "pooled_mae_margin": GATE_MARGIN,
        },
        "folds": folds, "tested_frames": len(frames), "tested_observations": sum(row["points"] for row in frames),
        "frame_mean_mae_srgb8": means, "bright_frame_mean_mae_srgb8": summarize(frames, "bright_mae_srgb8"),
        "paired_change_count": sum(fold["paired_change"]["pairs"] for fold in folds),
        "pooled_gain_vs_controls_srgb8": {key: means[key] - means["mirror"] for key in controls},
        "direction_gate_pass": (
            all(fold["frame_mean_mae_srgb8"]["mirror"] < fold["frame_mean_mae_srgb8"][key]
                for fold in folds for key in controls)
            and all(means[key] - means["mirror"] >= GATE_MARGIN for key in controls)
        ),
        "cross_fold_fixed_component": {
            f"{folds[i]['held_lap']}-{folds[j]['held_lap']}": describe_folds(results[i][1], results[j][1])
            for i, j in ((0, 1), (0, 2), (1, 2))
        },
        "runtime": {"analysis_seconds": round(time.perf_counter() - started, 4),
                    "python": platform.python_version(), "numpy": np.__version__, "opencv": cv2.__version__},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", type=Path)
    parser.add_argument("capture", type=Path, help="folder containing scan.npz and numbered authorized JPEGs")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    stats = run(args.observations, args.capture)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "holdout.json").write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: stats[key] for key in ("run_id", "tested_frames", "tested_observations",
                                                 "frame_mean_mae_srgb8", "direction_gate_pass", "runtime")}, indent=2))


if __name__ == "__main__":
    main()
