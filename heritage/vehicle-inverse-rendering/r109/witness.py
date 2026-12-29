"""Audit same-car angle holdouts without publishing photographs or sensor rays."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import map_coordinates

from geometry import IOR, mirror, surface, unit, window_transport
from render import LUMA, camera, linear, sha

# Historical R43 capture-to-vehicle transform. It is shared by the old scene.
AXES = np.array([[.9615205, .0033704, .27471253],
                 [-.00546595, .99996151, .00686303],
                 [-.27467883, -.00810051, .96150191]])
ORIGIN = np.array([.10010123, -.39010137, .15853648])
PART_NAMES = ("door", "glass")
PART_REFERENCE_VIEWS = (38, 98)
RGB_WH = np.array([960, 720])
MIN_RAYS = 50


def xyz_in_car(xyz):
    return (xyz - ORIGIN) @ AXES.T


def project(xyz, intr, pose):
    local = (xyz - pose[:3, 3]) @ pose[:3, :3]
    projected = local @ intr.T
    return projected[:, :2] / projected[:, 2:3], local[:, 2]


def unproject(xy, depth, intrinsics, pose):
    vector = np.c_[xy, np.ones(len(xy))] @ np.linalg.inv(intrinsics).T
    return (vector * depth[:, None]) @ pose[:3, :3].T + pose[:3, 3]


def depth_gate(xyz, xy, reference_xy, reference, view, intr, poses, depths):
    projected, source_z = project(xyz, intr[view], poses[view])
    if not np.allclose(projected, xy, atol=.002):
        raise ValueError("stored query no longer agrees with camera projection")
    depth = depths[view]
    cell = np.floor(projected / RGB_WH * depth.shape[::-1]).astype(int)
    inside = ((cell >= 0) & (cell < depth.shape[::-1])).all(axis=1)
    safe_cell = cell.clip([0, 0], np.array(depth.shape[::-1]) - 1)
    seen_z = depth[safe_cell[:, 1], safe_cell[:, 0]] / 1000.
    point = unproject(projected, seen_z, intr[view], poses[view])
    back, back_z = project(point, intr[reference], poses[reference])
    closure = np.linalg.norm(back - reference_xy, axis=1)
    passed = inside & (source_z > 0) & (seen_z > 0) & (back_z > 0)
    passed &= (np.abs(source_z - seen_z) <= .04) & (closure <= 6)
    return passed, point


def basis(kind, side, rays):
    rays = unit(rays @ AXES.T)
    normal = unit(np.array([(.90 if kind == "glass" else .99) * side,
                            .43 if kind == "glass" else .13, 0.]))
    normal = np.broadcast_to(normal, rays.shape)
    if kind == "glass":
        _, coefficient, _, _ = window_transport(-rays, normal, np.zeros_like(rays))
    else:
        _, incidence = mirror(-rays, normal)
        coefficient = .038 + .962 * (1 - incidence) ** 5
    # The second basis is a nuisance control for varying exposure with elevation.
    return np.stack((coefficient, rays[:, 1]), axis=-1)


def fit(tracks, x, y):
    """Fit a shared angular term after eliminating each track's fixed intercept."""
    count = np.bincount(tracks)
    mean_y = np.bincount(tracks, weights=y) / np.maximum(count, 1)
    mean_x = np.stack([np.bincount(tracks, weights=col) / np.maximum(count, 1)
                       for col in x.T], axis=1)
    dx = x - mean_x[tracks]
    dy = y - mean_y[tracks]
    weight = 1 / count[tracks]
    slope = np.sum(dx * (dy * weight)[:, None], axis=0)
    slope /= np.maximum(np.sum(dx ** 2 * weight[:, None], axis=0), 1e-12)
    slope[0] = np.clip(slope[0], 0, 1)
    slope[1] = np.clip(slope[1], -1, 1)
    return mean_x, mean_y, slope


def sample_luma(path, xy):
    with Image.open(path) as photo:
        if photo.size != tuple(RGB_WH):
            raise ValueError("unexpected capture image dimensions")
        rgb = np.asarray(photo.convert("RGB"))
    values = linear(rgb) @ LUMA
    return map_coordinates(values, (xy - .5).T[::-1], order=1, mode="mirror")


def evaluate(prepared, capture):
    with np.load(capture / "scan.npz", allow_pickle=False) as scan:
        intrinsics, poses, depths = (scan[key] for key in ("K", "pose", "z"))
    totals = []
    aligned = {}
    for fold in range(1, 5):
        directory = prepared / f"fold-{fold}"
        # Materialize arrays once. The queries contain geometry and training-only
        # color baselines. Held-out RGB is opened only after fitting every term.
        with np.load(directory / "train.npz", allow_pickle=False) as f:
            train = dict(f)
        with np.load(directory / "query.npz", allow_pickle=False) as f:
            query = dict(f)
        with np.load(directory / "tracks.npz", allow_pickle=False) as f:
            track = dict(f)
        split = json.loads((directory / "split.json").read_text())
        held = set(split["holdout"])
        used = set(train["view"])
        if held & used or set(query["view"]) != held:
            raise ValueError("training and holdout views overlap")
        reference = PART_REFERENCE_VIEWS[(fold - 1) // 2]
        side = 1 if reference == 38 else -1
        xyz = train["xyz"]
        if not np.array_equal(xyz, query["xyz"]) or not np.array_equal(xyz, track["xyz"]):
            raise ValueError("inconsistent source geometry")
        output = {"fold": fold, "reference": reference, "training_views": len(used),
                  "holdout_views": len(held), "parts": {}}
        for part_id, part in enumerate(PART_NAMES):
            which = track["region"] == (0 if side > 0 else 3) + part_id
            seen = which[train["track"]]
            test = which[query["track"]]
            angular_input = basis(part, side, train["direction"][seen])
            train_y = linear(train["rgb"][seen]) @ LUMA
            means, centers, slope = fit(train["track"][seen], angular_input, train_y)

            file_scores = []
            for view in sorted(held):
                idx = np.flatnonzero(test & (query["view"] == view))
                track_id = query["track"][idx]
                xy = query["xy"][idx]
                passes, measured_xyz = depth_gate(
                    xyz[track_id], xy, track["reference_xy"][track_id],
                    reference, view, intrinsics, poses, depths)
                track_id = track_id[passes]
                count = len(track_id)
                score = {"view": view, "query_rays": len(passes), "passed_rays": count}
                if count:
                    aligned.setdefault((side, part), set()).update(track_id.tolist())
                    capture_xyz = xyz_in_car(measured_xyz[passes])
                    capture_camera = xyz_in_car(poses[view, :3, 3])
                    camera_ray = unit(capture_xyz - capture_camera)
                    front_facing = (camera_ray[:, 0] * side < -.15)
                    if front_facing.any():
                        surface_name = "side-front" if part == "glass" else "door"
                        proxy, _ = surface(surface_name, side, capture_camera, camera_ray[front_facing])
                        discrepancy = np.linalg.norm(proxy - capture_xyz[front_facing], axis=1)
                        score["proxy_depth_rays"] = int(front_facing.sum())
                        score["proxy_depth_abs_median_m"] = float(np.median(discrepancy))
                        score["proxy_depth_le_40mm"] = int(np.count_nonzero(discrepancy <= .04))
                    actual_y = sample_luma(capture / f"{view:03}.jpg", xy[passes])
                    nearest = linear(query["nearest"][idx[passes]]) @ LUMA
                    median = linear(query["median"][track_id]) @ LUMA
                    phi = basis(part, side, query["direction"][idx[passes]])
                    predicted = (phi - means[track_id]) * slope + centers[track_id, None]
                    compare = {"track_median": median, "nearest_training_ray": nearest,
                               "fresnel_proxy": predicted[:, 0], "elevation_control": predicted[:, 1]}
                    score["linear_luma_mae"] = {
                        k: float(np.abs(np.clip(y, 0, 1) - actual_y).mean()) for k, y in compare.items()}
                file_scores.append(score)
            eligible = [item for item in file_scores if item["passed_rays"] >= MIN_RAYS]
            averages = {key: float(np.mean([item["linear_luma_mae"][key] for item in eligible]))
                        for key in eligible[0]["linear_luma_mae"]} if eligible else {}
            output["parts"][part] = {
                "query_rays": sum(item["query_rays"] for item in file_scores),
                "passed_rays": sum(item["passed_rays"] for item in file_scores),
                "proxy_depth_le_40mm": sum(item.get("proxy_depth_le_40mm", 0) for item in file_scores),
                "proxy_depth_rays": sum(item.get("proxy_depth_rays", 0) for item in file_scores),
                "rays_per_view_minimum": MIN_RAYS, "eligible_views": len(eligible),
                "passes_fold_coverage": len(eligible) >= 3, "coefficient": slope.tolist(),
                "eligible_views_equal_weight_mae": averages, "views": file_scores}
        totals.append(output)
    return totals, aligned, xyz_in_car(xyz)


def validate_alignment(aligned, xyz, cameras, supports):
    """Place canonical source tracks in the target frame without warping R106f."""
    rows = []
    for view in range(1, 7):
        location, rotation, k = camera(cameras[str(view)])
        side = np.sign(location[0])
        if abs(location[0]) < 2:
            continue  # No valid source patches defined on front or rear glass.
        label = np.array(Image.open(supports / f"{view:02}.png"))
        row = {"view": view, "source_side_sign": int(side)}
        for kind, code in (("glass", 1), ("door", 2)):
            tracks = np.asarray(sorted(aligned.get((side, kind), [])), dtype=int)
            ray = (xyz[tracks] - location) @ rotation.T
            q = ray @ k.T
            coords = np.floor(q[:, :2] / q[:, 2:]).astype(int)
            inside = ((coords >= 0) & (coords < label.shape[::-1])).all(axis=1) & (ray[:, 2] > 0)
            coords = coords[inside]
            target_labels = label[coords[:, 1], coords[:, 0]]
            row[kind] = {"supported_source_tracks": len(tracks), "in_frame": len(coords),
                         "in_expected_edit_region": int(np.count_nonzero(target_labels == code)),
                         "in_other_edit_region": int(np.count_nonzero(
                             (target_labels != code) & (target_labels != 0)))}
        rows.append(row)
    return rows


def verify_wheels(guards, baseline, renders):
    rows = []
    for i in range(1, 7):
        key = f"{i:02}"
        with np.load(guards / f"lane-{key}.npz", allow_pickle=False) as asset:
            wheel = asset["wheel"] > 0
        before = np.array(Image.open(baseline / f"shared-{key}.png"))
        after = np.array(Image.open(renders / "final" / f"{key}.png"))
        changed = np.any(before != after, axis=2)
        rows.append({"view": key, "wheel_pixels": int(wheel.sum()),
                     "changed_wheel_pixels": int(np.count_nonzero(changed & wheel))})
    if any(x["changed_wheel_pixels"] for x in rows):
        raise ValueError("old wheel guard detects a changed pixel")
    return rows


def chart(report, output):
    image = Image.new("RGB", (1120, 465), "#131d26")
    font = ImageFont.load_default(size=19)
    small = ImageFont.load_default(size=15)
    draw = ImageDraw.Draw(image)
    draw.text((27, 20), "Same-car RGB-D angular holdout", fill="#f1f5f9", font=font)
    draw.text((27, 54), "Depth gate 40 mm / 6 px   |   Coverage >= 3 views x 50 rays   |   4 reused R98 folds",
              fill="#b7cedd", font=small)
    for column, title in enumerate(("Fold", "Region", "Matched / queries", "Eligible views",
                                    "Median color MAE", "Fresnel proxy MAE")):
        draw.text((27 + (0, 89, 196, 398, 567, 798)[column], 104), title,
                  fill="#b7cedd", font=small)
    for i, fold in enumerate(report["folds"]):
        for j, (kind, data) in enumerate(fold["parts"].items()):
            start = 143 + (i * 2 + j) * 36
            if j == 0:
                draw.line((27, start - 10, 1093, start - 10), fill="#344452")
            draw.text((27, start), str(fold["fold"]), fill="#e0e7eb", font=small)
            draw.text((116, start), kind, fill="#e0e7eb", font=small)
            draw.text((223, start), f"{data['passed_rays']:,} / {data['query_rays']:,}",
                      fill="#e0e7eb", font=small)
            draw.text((425, start), f"{data['eligible_views']} / {fold['holdout_views']}",
                      fill="#8ec6ab" if data["passes_fold_coverage"] else "#f0aa81", font=small)
            scores = data["eligible_views_equal_weight_mae"]
            for x, metric in ((594, "track_median"), (825, "fresnel_proxy")):
                label = f"{scores[metric]:.5f}" if scores else "—"
                draw.text((x, start), label, fill="#e0e7eb", font=small)
    glass_folds = sum(fold["parts"]["glass"]["passes_fold_coverage"] for fold in report["folds"])
    draw.text((27, 439),
              f"MAE in display-linear luma. Glass coverage gate: {glass_folds} / {len(report['folds'])} folds.",
              fill="#b7cedd", font=small)
    image.save(output)


def main():
    start = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("prepared", type=Path)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("renders", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--old-wheel-guards", type=Path)
    args = parser.parse_args()
    if bool(args.baseline) != bool(args.old_wheel_guards):
        parser.error("supply both --baseline and --old-wheel-guards")
    folds, aligned, xyz = evaluate(args.prepared, args.capture)
    calibration = json.loads(args.calibration.read_text())
    report = {"task_id": "r109-same-car-witness-cpu", "folds": folds,
              "reference_rgb_size": RGB_WH.tolist(), "original_depth_size": [256, 192],
              "depth_gate_m": .04, "roundtrip_px": 6,
              "capture_scan_sha256": sha(args.capture / "scan.npz"),
              "target_projection": validate_alignment(
                  aligned, xyz, calibration, args.renders / "support")}
    if args.old_wheel_guards:
        report["old_wheel_guards"] = verify_wheels(
            args.old_wheel_guards, args.baseline, args.renders)
    args.output.mkdir(parents=True, exist_ok=True)
    chart(report, args.output / "depth-witness.png")
    report["elapsed_s"] = time.perf_counter() - start
    (args.output / "witness.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"4 RGB-D holdouts in {report['elapsed_s']:.2f}s")


if __name__ == "__main__":
    main()
