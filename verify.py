"""Recompute Switchyard margins and A-camera coverage without rendering."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

import numpy as np

import district

EVIDENCE = Path(__file__).resolve().parent / "evidence"
ROUTE = np.array([
    [0, -120], [0, 300], [340, 300], [340, 640], [430, 640],
], dtype=np.float32)


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def segment_distance(points: np.ndarray, route: np.ndarray) -> np.ndarray:
    best = np.full(len(points), np.inf, dtype=np.float32)
    for start, end in zip(route[:-1], route[1:]):
        edge = end - start
        amount = np.clip(((points - start) @ edge) / (edge @ edge), 0.0, 1.0)
        closest = start + amount[:, None] * edge
        best = np.minimum(best, np.linalg.norm(points - closest, axis=1))
    return best


def projected_count(points: np.ndarray, values: dict[str, np.ndarray]) -> int:
    homogeneous = np.column_stack((points, np.ones(len(points), dtype=np.float32)))
    camera = homogeneous @ values["view"].T
    depth = camera[:, 2]
    intrinsics = values["K"]
    with np.errstate(divide="ignore", invalid="ignore"):
        x = camera[:, 0] * intrinsics[0, 0] / depth + intrinsics[0, 2]
        y = camera[:, 1] * intrinsics[1, 1] / depth + intrinsics[1, 2]
    visible = (
        (depth > 0.5)
        & (depth < 1100.0)
        & (x >= 0.0)
        & (x < int(values["width"]))
        & (y >= 0.0)
        & (y < int(values["height"]))
    )
    return int(visible.sum())


def read(name):
    return json.loads((EVIDENCE / name).read_text(encoding="utf-8"))


def coverage_summary(counts):
    return {
        "views_at_least_10000": sum(count >= 10_000 for count in counts),
        "median_centers_in_frustum": int(median(counts)),
    }


def historical():
    validation = read("switchyard-validation.json")
    views = validation["a_camera_projection_samples"]
    result = coverage_summary([record["gaussians_in_frustum"] for record in views.values()])
    if result != {
        "views_at_least_10000": validation["a_camera_samples_at_least_10000"],
        "median_centers_in_frustum": validation["a_camera_median_gaussians_in_frustum"],
    }:
        raise ValueError("Historical coverage summary differs from its recorded samples")

    before, after = (read(name)["contacts"] for name in ("night-before.json", "night-measures.json"))
    if [row["event"] for row in before] != [row["event"] for row in after]:
        raise ValueError("Contact samples do not correspond")
    if [row["other"] for row in before] != [row["other"] for row in after]:
        raise ValueError("Contact types do not correspond")
    result["road_contacts"] = sum(row["other"] == "road" for row in before)
    before = [row for row in before if row["other"] != "road"]
    after = [row for row in after if row["other"] != "road"]
    result["vehicle_contacts"] = len(before)
    result["contact_median_before_cm"] = round(100 * median(row["nearest_m"] for row in before), 2)
    result["contact_median_after_cm"] = round(100 * median(row["nearest_m"] for row in after), 2)
    result["placed_points"] = sum(validation["placed_components"].values())
    if result["placed_points"] != validation["placed_gaussians"]:
        raise ValueError("Placed components do not add up")
    return result


def verify_assets(asset, street_root):
    validation = read("switchyard-validation.json")
    sources = read("switchyard-manifest.json")["sources"]
    paths = [asset, street_root / "019.npz", street_root / "024.npz"]
    for entry, path in zip(sources, paths):
        if digest(path) != entry["sha256"]:
            raise ValueError(f"Source archive digest mismatch: {path.name}")

    arrays = district.load_placed_numpy(asset, street_root=street_root)
    points = arrays["p"]
    placement = district.DEFAULT_PLACEMENT
    if len(points) != validation["placed_gaussians"]:
        raise ValueError("Placed Gaussian count differs from the historical run")
    if not all(np.isfinite(value).all() for value in arrays.values()):
        raise ValueError("Placed asset contains non-finite values")
    if not district._valid(points, arrays["scale"], placement).all():
        raise ValueError("Placed asset violates the protected area, elevation or scale bounds")
    q_error = float(np.abs(np.linalg.norm(arrays["q"].astype(np.float32), axis=1) - 1).max())
    clearance = float(segment_distance(points[:, :2], ROUTE).min())
    if q_error > 0.002 or clearance < 180:
        raise ValueError("Quaternion or route-clearance threshold failed")

    counts = {}
    for frame, camera in read("a-camera.json").items():
        for key in ("view", "K"):
            camera[key] = np.asarray(camera[key], dtype=np.float32)
        counts[frame] = projected_count(points, camera)
    expected = {
        frame: values["gaussians_in_frustum"]
        for frame, values in validation["a_camera_projection_samples"].items()
    }
    if counts != expected:
        raise ValueError(f"A-camera coverage differs: {counts}")
    return {
        **coverage_summary(list(counts.values())),
        "counts_by_frame": counts,
        "placed_points": len(points),
        "route_clearance_m": round(clearance, 3),
        "max_quaternion_norm_error": round(q_error, 7),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--district", type=Path, help="Authorized Helsinki district.npz")
    parser.add_argument("--street-root", type=Path, help="Authorized 019/024 archives and calibration JSON files")
    args = parser.parse_args()
    if bool(args.district) != bool(args.street_root):
        parser.error("--district and --street-root must be supplied together")
    result = verify_assets(args.district, args.street_root) if args.district else historical()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
