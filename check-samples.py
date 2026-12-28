"""Measure the local research samples without returning restricted media."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import time
import zipfile

import cv2
import numpy as np
from PIL import Image, ImageDraw


# Fixed contours and plate boxes marked during executor review of the
# bounding-box matches. Coordinates refer to each 194px-tall review crop.
STEREO_REGIONS = (
    (
        ([(25, 193), (33, 160), (67, 117), (112, 90), (153, 45), (197, 23),
          (260, 28), (282, 53), (283, 156), (250, 193)], (70, 158, 171, 190)),
        ([(9, 193), (20, 145), (53, 121), (101, 90), (140, 46), (188, 25),
          (271, 27), (291, 56), (292, 159), (239, 193)], (50, 155, 145, 192)),
    ),
    (
        ([(29, 193), (34, 120), (69, 69), (124, 40), (187, 27), (236, 42),
          (270, 66), (301, 101), (324, 150), (325, 193)], (191, 134, 263, 170)),
        ([(21, 193), (26, 110), (59, 68), (107, 40), (152, 27), (201, 43),
          (231, 64), (259, 101), (274, 153), (276, 193)], (148, 134, 217, 170)),
    ),
    (
        ([(36, 106), (53, 65), (81, 43), (126, 32), (172, 36), (213, 58),
          (254, 66), (281, 85), (306, 113), (314, 154), (303, 176), (233, 177),
          (159, 163), (120, 154), (59, 138)], (177, 92, 239, 122)),
        ([(29, 107), (43, 66), (66, 44), (109, 32), (146, 37), (190, 60),
          (217, 67), (244, 87), (271, 112), (284, 150), (270, 176), (205, 178),
          (135, 164), (99, 156), (49, 138)], (137, 92, 201, 122)),
    ),
)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inspect_driveact(path):
    with zipfile.ZipFile(path) as package:
        if package.testzip() is not None:
            raise ValueError("Drive&Act archive CRC failure")
        content = [package.read(info) for info in package.infolist() if info.filename.endswith(".json")]
    unique = set(content)
    shapes = [item for data in unique for item in json.loads(data)]
    camera_markers = [
        item for item in shapes if item["type"] == "Point" and
        item["id"].startswith(("ids_", "kinect_"))
    ]
    return {
        "bytes": path.stat().st_size, "sha256": digest(path), "json_files": len(content),
        "unique_json_files": len(unique), "primitive_counts": dict(Counter(item["type"] for item in shapes)),
        "camera_pose_marker_count": len(camera_markers),
        "camera_translation_count": len({tuple(item["translation"]) for item in camera_markers}),
        "field_keys": sorted(shapes[0]),
    }


def load_icsens_pair(root, frame):
    stem = f"{frame:06d}"
    paths = [root / f"img_{side}" / (stem + ".png") for side in ("left", "right")]
    images = [cv2.imread(str(p), cv2.IMREAD_COLOR) for p in paths]
    if any(im is None for im in images) or images[0].shape != images[1].shape:
        raise ValueError("invalid or mismatched stereo image dimensions")
    projection_path = root / "calib" / (stem + ".txt")
    projection = np.loadtxt(projection_path, usecols=tuple(range(1, 13))).reshape(2, 3, 4)
    label_path = root / "label" / (stem + ".txt")
    label = np.loadtxt(label_path, ndmin=2)[0]
    model_path = root / "CADmodels" / f"{int(label[-1]):03d}.obj"
    if not model_path.is_file():
        raise ValueError("label references a missing fitted CAD")
    return images, projection, label, {
        "photos_sha256": [digest(p) for p in paths],
        "calibration_sha256": digest(projection_path), "label_sha256": digest(label_path),
        "fitted_cad_sha256": digest(model_path), "fitted_cad_id": int(label[-1]),
    }


def vehicle_matches(images, box):
    xmin, xmax, ymin, ymax = box.astype(int)
    sift = cv2.SIFT_create(nfeatures=4000, contrastThreshold=0.012)
    points, descriptions = [], []
    for i, image in enumerate(images):
        mask = np.zeros(image.shape[:2], np.uint8)
        lo = xmin if i == 0 else max(0, xmin - 200)
        mask[ymin:ymax, lo:xmax] = 255
        keypoints, descriptors = sift.detectAndCompute(image, mask)
        points.append(np.array([p.pt for p in keypoints]))
        descriptions.append(descriptors)
    if any(d is None for d in descriptions):
        raise ValueError("insufficient vehicle feature descriptors")
    matcher = cv2.BFMatcher()
    forward, reverse = [matcher.knnMatch(descriptions[k], descriptions[1 - k], k=2) for k in (0, 1)]
    reverse_best = {m.queryIdx: m.trainIdx for m, n in reverse if m.distance < 0.75 * n.distance}
    matches = [(m.queryIdx, m.trainIdx) for m, n in forward
               if m.distance < 0.75 * n.distance and reverse_best.get(m.trainIdx) == m.queryIdx]
    xy = [points[k][[match[k] for match in matches]] for k in (0, 1)]
    # Gate only on vertical epipolar residual. Horizontal disparity sign
    # remains available to test the projection convention.
    vertical = np.abs(xy[0][:, 1] - xy[1][:, 1])
    keep = vertical <= 2
    if keep.sum() < 8:
        raise ValueError("fewer than eight usable vehicle correspondences")
    return [p[keep] for p in xy], len(matches)


def match_crop(image, points):
    lo = np.maximum(np.floor(points.min(axis=0)).astype(int) - 32, 0)
    hi = np.minimum(np.ceil(points.max(axis=0)).astype(int) + 33, image.shape[1::-1])
    width, height = hi - lo
    return lo, hi, min(1, 435 / width, 194 / height)


def prune_matches(images, xy, regions):
    keep = np.ones(len(xy[0]), dtype=bool)
    for side, (contour, plate) in enumerate(regions):
        lo, _, scale = match_crop(images[side], xy[side])
        poly = np.array(contour, dtype=np.float32)
        projected = (xy[side] - lo) * scale
        x, y = projected.T
        xmin, ymin, xmax, ymax = plate
        outside_plate = (x < xmin) | (x > xmax) | (y < ymin) | (y > ymax)
        inside_body = np.array([cv2.pointPolygonTest(poly, tuple(p), False) >= 0 for p in projected])
        keep &= outside_plate & inside_body
    rounded_left = np.round(xy[0][keep], 1)
    _, indices = np.unique(rounded_left, axis=0, return_index=True)
    kept = np.flatnonzero(keep)[np.sort(indices)]
    return [p[kept] for p in xy]


def inspect_icsens(root, private):
    pairs = []
    board = Image.new("RGB", (880, 654), "#192334")
    draw = ImageDraw.Draw(board)
    for frame in range(3):
        images, projection, label, hashes = load_icsens_pair(root, frame)
        bbox_xy, candidates = vehicle_matches(images, label[:4])
        xy = prune_matches(images, bbox_xy, STEREO_REGIONS[frame])
        baseline = np.linalg.norm(
            np.linalg.solve(projection[0, :3, :3], projection[0, :, 3])
            - np.linalg.solve(projection[1, :3, :3], projection[1, :, 3])
        )
        # Reversing the right camera translation is the sign-error control.
        wrong = projection[1].copy()
        wrong[:, 3] *= -1
        depths = {}
        for key, right in (("baseline_sign_reversed", wrong), ("published_projection", projection[1])):
            homogeneous = cv2.triangulatePoints(projection[0], right, xy[0].T, xy[1].T)
            depth = homogeneous[2] / homogeneous[3]
            depths[key] = {
                "positive_depth": int(np.sum(depth > 0)),
                "median_depth_m": float(np.median(depth)),
            }
        pairs.append({
            "frame": frame, "size_px": list(images[0].shape[1::-1]), **hashes,
            "symmetric_feature_matches": candidates,
            "bbox_matches_vertical_le_2px": len(bbox_xy[0]),
            "body_matches_after_review": len(xy[0]),
            "median_vertical_error_px": float(np.median(np.abs(xy[0][:, 1] - xy[1][:, 1]))),
            "median_left_minus_right_disparity_px": float(np.median(xy[0][:, 0] - xy[1][:, 0])),
            "baseline_m": float(baseline), "fitted_cad_center_depth_m": float(label[6]), **depths,
        })
        for j, img in enumerate(images):
            x, y = j * 440, frame * 218
            lo, hi, _ = match_crop(img, bbox_xy[j])
            window = img[lo[1]:hi[1], lo[0]:hi[0]].copy()
            for p in np.round(bbox_xy[j] - lo).astype(int):
                cv2.circle(window, tuple(p), 2, (80, 115, 240), 1, cv2.LINE_AA)
            for p in np.round(xy[j] - lo).astype(int):
                cv2.circle(window, tuple(p), 2, (100, 255, 40), 1, cv2.LINE_AA)
            crop = Image.fromarray(cv2.cvtColor(window, cv2.COLOR_BGR2RGB))
            crop.thumbnail((435, 194))
            board.paste(crop, (x, y))
            draw.text((x + 10, y + 196), f"{frame}  {('left', 'right')[j]}  {len(xy[j])} matches", fill="white")
    board.save(private / "icsens-matches.jpg", quality=93)
    return pairs


def inspect_buggy(path, private):
    with zipfile.ZipFile(path) as archive:
        license_text = archive.read("license.txt").decode("utf-8", errors="replace")
        with archive.open("Buggy.ply") as mesh:
            header = []
            for _ in range(64):
                header.append(mesh.readline().strip().decode("ascii"))
                if header[-1] == "end_header":
                    break
            if header[-1] != "end_header" or header[1] != "format binary_little_endian 1.0":
                raise ValueError("unexpected PLY header")
            vertex_count = int(next(line for line in header if line.startswith("element vertex")).split()[-1])
            face_count = int(next(line for line in header if line.startswith("element face")).split()[-1])
            properties = [line for line in header if line.startswith("property float ")]
            if properties != [f"property float {axis}" for axis in "xyz"]:
                raise ValueError("unexpected PLY vertex properties")
            xyz = np.frombuffer(mesh.read(vertex_count * 12), dtype="<f4").reshape(-1, 3)
            # The rest of the mesh is streamed so the archive checks the PLY CRC.
            while mesh.read(1024 * 1024):
                pass
    plot = Image.new("RGB", (900, 624), "#101b29")
    draw = ImageDraw.Draw(plot)
    stride = 11
    sampled = xyz[::stride]
    for i, (axes, reverse) in enumerate([((0, 2, 1), False), ((0, 2, 1), True),
                                        ((0, 1, 2), False), ((2, 1, 0), False)]):
        xx, yy, depth = axes
        bbox = np.ptp(sampled[:, [xx, yy]], axis=0)
        scale = min(400 / bbox[0], 275 / bbox[1])
        pts = sampled[:, [xx, yy]] - sampled[:, [xx, yy]].min(axis=0)
        pts[:, 1] = bbox[1] - pts[:, 1]
        pts = np.round(pts * scale).astype(int)
        order = np.argsort(sampled[:, depth])
        if reverse:
            order = order[::-1]
        shade = np.round(175 * (
            sampled[:, depth] - sampled[:, depth].min()) / np.ptp(sampled[:, depth])).astype(int)
        if reverse:
            shade = 175 - shade
        view = np.full((285, 420), 18, np.uint8)
        view[pts[order, 1], pts[order, 0]] = 55 + shade[order]
        x, y = (i % 2) * 450, (i // 2) * 312
        plot.paste(Image.fromarray(view).convert("RGB"), (x + 12, y))
        draw.text((x + 14, y + 286), f"Artec Buggy | axes {'XYZ'[xx]}{'XYZ'[yy]} | reverse={reverse}", fill="white")
    plot.save(private / "buggy-geometry.jpg", quality=94)
    return {
        "bytes": path.stat().st_size, "sha256": digest(path), "vertices": vertex_count, "faces": face_count,
        "finite_vertices": int(np.isfinite(xyz).all(axis=1).sum()), "bbox_extent_file_units": np.ptp(xyz, axis=0).tolist(),
        "license_in_archive": "CC BY 3.0 Unported" if "Attribution 3.0 Unported" in license_text else "unrecognized",
        "license_on_source_page": "Creative Commons v4",
        "vertex_properties": properties, "archive_members": ["Buggy.ply", "license.txt"],
        "private_render_stride": stride,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("private", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    cv2.setRNGSeed(0)
    private = args.private
    demo = private / "icsens-demo.rar"
    if not (private / "demo").exists():
        subprocess.run(["bsdtar", "xf", demo, "-C", private], check=True)
    result = {"opencv_version": cv2.__version__, "opencv_seed": 0}
    for name, fn in {
        "driveact": lambda: inspect_driveact(private / "driveact-interior.zip"),
        "icsens": lambda: {"archive_sha256": digest(demo), "bytes": demo.stat().st_size,
                          "pairs": inspect_icsens(private / "demo" / "data", private)},
        "artec_buggy": lambda: inspect_buggy(private / "buggy-ply.zip", private),
    }.items():
        start = time.perf_counter()
        result[name] = fn()
        result[name]["elapsed_s"] = time.perf_counter() - start
    args.report.write_text(json.dumps(result, indent=2) + "\n")
    print("stereo corrected positive 3D depths", [row["published_projection"]
          for row in result["icsens"]["pairs"]])
    print("buggy vertices/faces", result["artec_buggy"]["vertices"], result["artec_buggy"]["faces"])


if __name__ == "__main__":
    main()
