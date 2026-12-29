"""Render and score pose-held-out queries after fitting.

Project fixed RGB-D points into each calibrated camera. Private sheets show both the
projection before depth validation and the common depth-validated scoring support.
"""
import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import cv2
import numpy as np

from fit import INPUTS, cells_of, load_inputs, read_npz, sha256

METHODS = ("median", "nearest", "angular", "no_geometry", "geometry")
LABELS = ("Median", "Nearest ray", "Angular kernel", "MLP w/o geometry", "Geometry MLP")
PARTS = ("door", "glass", "wheel")
ANCHORS = (38, 98)
RGB_WH = np.array((960, 720))
LUMA = np.array((0.2126, 0.7152, 0.0722), dtype=np.float32)
FOLD_RANGES = ((-32, -12), (12, 32), (-32, -12), (12, 32))
HARD_EXCLUSIONS = {12, 13, 15, 27, 28, 33, 63, 71, 75, 78, 90, 102, 103, 118, 124}
HISTORICAL_VIEWS = {1, 14, 24, 34, 40, 74}


def project(points, k, pose):
    transform = np.linalg.inv(pose)
    points = points @ transform[:3, :3].T + transform[:3, 3]
    screen = points @ k.T
    with np.errstate(divide="ignore", invalid="ignore"):
        return screen[:, :2] / screen[:, 2, None], points[:, 2]


def decode(capture, view):
    image = cv2.imread(str(capture / f"{view:03d}.jpg"))
    if image is None or image.shape != (720, 960, 3):
        raise ValueError("missing or malformed reference image")
    return image


def audit(train, query, grid, split, poses, digests, fold):
    center = np.stack([grid["xyz"][grid["region"] == r].mean(axis=0) for r in (0, 3)]).mean(axis=0)
    offsets = poses[:, :3, 3] - center
    azimuth = np.rad2deg(np.arctan2(offsets[:, 0], offsets[:, 2]))
    delta = (azimuth - azimuth[ANCHORS[(fold - 1) // 2]] + 180) % 360 - 180
    available = np.array(sorted(set(range(len(poses))) - HARD_EXCLUSIONS - HISTORICAL_VIEWS))
    lo, hi = FOLD_RANGES[fold - 1]
    test = available[(delta[available] >= lo) & (delta[available] <= hi)]
    allowed = available[(delta[available] < lo - 10) | (delta[available] > hi + 10)]
    guard = np.setdiff1d(available, np.r_[allowed, test])
    if (split["fold"] != fold - 1
            or any(split[key] != values.tolist() for key, values in
                   (("train", allowed), ("holdout", test), ("guard", guard)))
            or not np.array_equal(allowed, train["allowed_views"])
            or not np.isin(query["view"], test).all()):
        raise ValueError("stored split disagrees with calibrated camera angles")
    active = np.unique(train["view"])
    duplicates = len({digests[v] for v in active} & {digests[v] for v in test})
    if duplicates:
        raise ValueError("training and test share decoded photo pixels")
    for block in (train, query):
        vectors = poses[block["view"], :3, 3] - grid["xyz"][block["track"]]
        directions = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
        if not np.allclose(directions, block["direction"], atol=1e-6):
            raise ValueError("poses disagree with stored directions")
    gap = np.abs((azimuth[allowed, None] - azimuth[test][None, :] + 180) % 360 - 180).min()
    return {"test_views": len(test), "guard_views": len(guard), "active_train_views": len(active),
            "camera_overlap": int(np.intersect1d(active, test).size),
            "exact_rgb_duplicates": duplicates, "min_camera_gap_deg": float(gap)}


def depth_visible(ref_xy, xy, predicted_z, depth, target_k, target_pose, ref_k, ref_pose):
    cell = np.floor(xy * (np.array(depth.shape[::-1]) / RGB_WH)).astype(int)
    observed_z = depth[cell[:, 1], cell[:, 0]].astype(np.float32) / 1000
    rays = np.column_stack((xy, np.ones(len(xy)))) @ np.linalg.inv(target_k).T
    observed_world = (rays * observed_z[:, None]) @ target_pose[:3, :3].T + target_pose[:3, 3]
    back, back_z = project(observed_world, ref_k, ref_pose)
    return ((predicted_z > 0) & (observed_z > 0) & (back_z > 0)
            & (np.abs(predicted_z - observed_z) <= 0.04)
            & (np.linalg.norm(back - ref_xy, axis=1) <= 6))


def sample_rgb(image, xy):
    if not len(xy):
        return np.empty((0, 3), np.float32)
    x, y = (xy - 0.5).astype(np.float32).T
    return cv2.remap(image[..., ::-1].astype(np.float32), x[:, None], y[:, None],
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)[:, 0]


def errors(known, estimated, ref_xy):
    if not len(known):
        return {}, {}, 0
    cells = cells_of(ref_xy)
    index = {tuple(cell): i for i, cell in enumerate(cells)}
    edges = [(i, index[neighbor]) for (x, y), i in index.items()
             for neighbor in ((x + 1, y), (x, y + 1)) if neighbor in index]
    rgb = {name: float(np.abs(value - known).mean()) for name, value in estimated.items()}
    luma = {}
    if edges:
        a, b = np.asarray(edges).T
        luma = {name: float(np.abs(((value[b] - value[a]) - (known[b] - known[a])) @ LUMA).mean())
                for name, value in estimated.items()}
    return rgb, luma, len(edges)


def splat(xy, depth, colors, origin, shape, radius):
    """Rasterize depth-sorted discs in RGB using the sealed geometry and color predictions."""
    output = np.full((*shape, 3), 28, dtype=np.uint8)
    mask = np.zeros(shape, dtype=np.uint8)
    if len(xy):
        centers = np.rint(xy - origin - 0.5).astype(int)
        for i in np.argsort(-depth, kind="stable"):
            pixel = tuple(centers[i])
            cv2.circle(output, pixel, radius, np.clip(colors[i], 0, 255).tolist(), -1)
            cv2.circle(mask, pixel, radius, 1, -1)
    return output[..., ::-1].copy(), mask


def label(canvas, value, x, y, scale=0.48, color=(38, 37, 31)):
    cv2.putText(canvas, value, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def save_sheet(parts, target, filename, title):
    cell_w, cell_h = 218, 132
    frame_w = 6 * cell_w
    image = np.full((49 + len(parts) * (2 * cell_h + 39), frame_w, 3), 245, np.uint8)
    label(image, title, 10, 21, 0.60)
    label(image, "Top of each pair: fixed-geometry render without target depth. Bottom: common depth-validated scoring support.", 10, 40)
    for number, part in enumerate(parts):
        dy = 49 + number * (2 * cell_h + 39)
        xy, z, truth, valid, predicted = part["render"]
        name = part["part"]
        label(image, f"{name.upper()}   {part['scored']} / {part['queries']} scoring rays", 10, dy + 16, 0.49)
        if not len(xy):
            label(image, "No projected geometry in this view.", 12, dy + 46)
            continue
        lo = np.maximum(0, np.floor(xy.min(axis=0) - 4)).astype(int)
        hi = np.minimum(RGB_WH, np.ceil(xy.max(axis=0) + 4)).astype(int)
        shape = tuple((hi - lo)[::-1])
        crop = target[lo[1]:hi[1], lo[0]:hi[0]]
        top = [crop]
        bottom = [splat(xy[valid], z[valid], truth, lo, shape, 2)[0]]
        for method in METHODS:
            rendered, mask = splat(xy, z, predicted[method], lo, shape, 3)
            part["rendered_pixels"] = int(mask.sum())
            top.append(rendered)
            bottom.append(splat(xy[valid], z[valid], predicted[method][valid], lo, shape, 2)[0])
        for ix, title in enumerate(("Target crop / sampled RGB", *LABELS)):
            dx = ix * cell_w
            label(image, title, dx + 8, dy + 36, 0.44)
            for iy, cells in enumerate((top, bottom)):
                tile = cells[ix]
                h, w = tile.shape[:2]
                scale = min((cell_w - 14) / w, (cell_h - 8) / h)
                resized = cv2.resize(tile, (max(1, round(w * scale)), max(1, round(h * scale))),
                                     interpolation=cv2.INTER_AREA if scale <= 1 else cv2.INTER_NEAREST)
                y = dy + 40 + iy * cell_h
                x = dx + (cell_w - resized.shape[1]) // 2
                image[y:y+resized.shape[0], x:x+resized.shape[1]] = resized
    if not cv2.imwrite(str(filename), image, [cv2.IMWRITE_JPEG_QUALITY, 94]):
        raise OSError("could not write private comparison sheet")


def evaluate_fold(capture, directory, fitted, review, fold, calibration, digests):
    local = directory / f"fold-{fold}"
    result = fitted / f"result-{fold}"
    split = json.loads((local / "split.json").read_text())
    train, query, grid = load_inputs(local)
    receipt = json.loads((result / "receipt.json").read_text())
    npz = result / "predictions.npz"
    if ({name: sha256(local / name) for name in INPUTS} != receipt["input_sha256"]
            or sha256(npz) != receipt["prediction_sha256"]):
        raise ValueError("results do not match the sealed inputs or prediction artifact")
    values = read_npz(npz, set(METHODS))
    if any(v.shape != (len(query["track"]), 3) or not np.isfinite(v).all() for v in values.values()):
        raise ValueError("invalid predicted colors")
    intr, poses, depths = calibration
    verified = audit(train, query, grid, split, poses, digests, fold)
    side = (fold - 1) // 2
    anchor = ANCHORS[side]
    rows_by_region = grid["region"][query["track"]]
    views = []
    for ordinal, view in enumerate(split["holdout"], 1):
        target = decode(capture, view)
        parts = []
        for offset, name in enumerate(PARTS):
            rows = np.flatnonzero((query["view"] == view) & (rows_by_region == side * len(PARTS) + offset))
            track = query["track"][rows]
            points = grid["xyz"][track]
            xy, z = project(points, intr[view], poses[view])
            if not np.allclose(xy, query["xy"][rows], atol=0.0001):
                raise ValueError("sealed query coordinates disagree with target camera projection")
            valid = depth_visible(grid["reference_xy"][track], xy, z, depths[view],
                                  intr[view], poses[view], intr[anchor], poses[anchor])
            truth = sample_rgb(target, xy[valid])
            predicted = {method: values[method][rows] for method in METHODS}
            rgb, luma, pairs = errors(truth, {m: pred[valid] for m, pred in predicted.items()},
                                      grid["reference_xy"][track][valid])
            parts.append({"part": name, "queries": len(rows), "scored": int(valid.sum()),
                          "rendered_pixels": 0, "mae": rgb, "luma_edge_mae": luma,
                          "neighbor_pairs": pairs, "render": (xy, z, truth, valid, predicted)})
        name = f"fold-{fold}-view-{ordinal}.jpg"
        sheet = review / name
        save_sheet(parts, target, sheet, f"R104   Fold {fold}   Held-out view {ordinal}")
        frame_dir = review / "renders" / sheet.stem
        frame_dir.mkdir(parents=True)
        frame_xy = np.concatenate([part["render"][0] for part in parts])
        frame_z = np.concatenate([part["render"][1] for part in parts])
        for method in METHODS:
            colors = np.concatenate([part["render"][4][method] for part in parts])
            pixels, mask = splat(frame_xy, frame_z, colors, np.zeros(2), tuple(RGB_WH[::-1]), 3)
            png = np.dstack((pixels, mask * 255))
            if not cv2.imwrite(str(frame_dir / f"{method}.png"), png):
                raise OSError("could not write private transparent PNG")
        for part in parts:
            del part["render"]
        views.append({"view": ordinal, "parts": parts, "render_sha256": sha256(sheet)})
    return {"fold": fold, "side": "AB"[side], "audit": verified, "training": receipt, "views": views}


def summarize(folds):
    output = {}
    for part in PARTS:
        entries = []
        for fold in folds:
            rows = [region for view in fold["views"] for region in view["parts"] if region["part"] == part]
            accepted = [row for row in rows if row["scored"] >= 50]
            edge_rows = [row for row in accepted if row["neighbor_pairs"] > 0]
            entries.append({"fold": fold["fold"], "views_ge_50": len(accepted),
                            "queries": sum(row["queries"] for row in rows),
                            "scored": sum(row["scored"] for row in rows),
                            "mean_mae": {m: float(np.mean([row["mae"][m] for row in accepted]))
                                         for m in METHODS} if accepted else {},
                            "mean_luma_edge_mae": {m: float(np.mean([row["luma_edge_mae"][m] for row in edge_rows]))
                                                   for m in METHODS} if edge_rows else {}})
        qualified = [row["mean_mae"] for row in entries if row["views_ge_50"] >= 3]
        macro = {m: float(np.mean([row[m] for row in qualified])) for m in METHODS} if qualified else {}
        all_wins = sum(all(row["geometry"] < row[m] for m in METHODS[:-1]) for row in qualified)
        passed = len(qualified) == len(folds) and all_wins >= 3 and all(
            macro[m] - macro["geometry"] >= 1 for m in METHODS[:-1])
        output[part] = {"folds": entries, "qualified_folds": len(qualified),
                        "qualified_fold_mae": macro, "folds_beating_all_comparators": all_wins,
                        "numeric_gate_passed": passed}
    return output


def public_chart(summary, path):
    canvas = np.full((806, 1180, 3), (245, 246, 249), dtype=np.uint8)
    label(canvas, "R104   |   Vehicle-part appearance at held-out camera angles", 32, 45, 0.95)
    label(canvas, "View-equal RGB mean absolute error, 8-bit levels. Lower is better.", 33, 74, 0.59)
    colors = [(127, 115, 101), (154, 117, 60), (118, 137, 61), (132, 78, 145), (86, 116, 18)]
    for i, (name, color) in enumerate(zip(LABELS, colors)):
        x = 34 + 226 * i
        cv2.rectangle(canvas, (x, 103), (x + 21, 117), color, -1)
        label(canvas, name, x + 28, 115, 0.45)
    max_mae = max((v for record in summary.values() for row in record["folds"]
                   for v in row["mean_mae"].values()), default=1.0)
    pixels_per_level = 293 / max(1.0, max_mae)
    for ip, (part, record) in enumerate(summary.items()):
        x0 = 26 + 387 * ip
        label(canvas, part.upper(), x0 + 10, 162, 0.68)
        for j, row in enumerate(record["folds"]):
            y = 174 + j * 145
            cv2.rectangle(canvas, (x0, y), (x0 + 365, y + 132), (255, 255, 255), -1)
            label(canvas, f"Fold {row['fold']}   {row['views_ge_50']} qualifying views", x0 + 10, y + 20)
            label(canvas, f"{row['scored']} / {row['queries']} depth-validated rays", x0 + 10, y + 39, 0.43)
            if not row["mean_mae"]:
                label(canvas, "Below 50 rays in every view", x0 + 10, y + 73, 0.43)
            for im, (method, color) in enumerate(zip(METHODS, colors)):
                if method not in row["mean_mae"]:
                    continue
                value = row["mean_mae"][method]
                top = y + 47 + im * 16
                width = max(1, round(value * pixels_per_level))
                cv2.rectangle(canvas, (x0 + 10, top), (x0 + 10 + width, top + 9), color, -1)
                label(canvas, f"{value:.2f}", x0 + 17 + width, top + 9, 0.39)
    label(canvas, "A qualifying view has at least 50 scored rays. A qualifying fold requires at least 3 such views.",
          33, 780, 0.48)
    if not cv2.imwrite(str(path), canvas):
        raise OSError("could not write metrics chart")


def run(capture, directory, fitted, review, metrics, chart):
    started = time.perf_counter()
    cv2.setNumThreads(1)
    review.mkdir(parents=True, mode=0o700, exist_ok=False)
    scan_file = capture / "scan.npz"
    with np.load(scan_file, allow_pickle=False) as scan:
        calibration = tuple(scan[key] for key in ("K", "pose", "z"))
    photos = set()
    for fold in range(1, 5):
        split = json.loads((directory / f"fold-{fold}" / "split.json").read_text())
        photos.update(split["train"] + split["holdout"])
    digests = {view: hashlib.sha256(decode(capture, view).tobytes()).hexdigest() for view in photos}
    folds = [evaluate_fold(capture, directory, fitted, review, fold, calibration, digests)
             for fold in range(1, 5)]
    summary = summarize(folds)
    public_chart(summary, chart)
    data = {"capture_scan_sha256": sha256(scan_file), "folds": folds, "summary": summary,
            "evaluate_and_render_s": time.perf_counter() - started,
            "runtime": {"python": platform.python_version(), "opencv": cv2.__version__, "numpy": np.__version__}}
    metrics.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "prepared", "fitted", "private_review", "metrics", "chart"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    run(args.capture, args.prepared, args.fitted, args.private_review, args.metrics, args.chart)
