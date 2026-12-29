"""Check encoded wheel plates and measure registered angular appearance."""
import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from render import Camera, Geometry, digest, sample, write

RING_COUNT = 12
ANGLE_COUNT = 360


def profile(image, camera):
    theta = np.arange(ANGLE_COUNT) * (2 * np.pi / ANGLE_COUNT)
    radii = np.linspace(.34, .9, RING_COUNT)[:, None]
    uv = (radii[..., None] * np.stack([np.cos(theta), np.sin(theta)], axis=-1)).astype(np.float32)
    xy = camera.project(uv, Geometry.crown_profile(uv))
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY).astype(np.float32)
    rings = sample(gray, xy[..., 0], xy[..., 1], cv.INTER_CUBIC)
    background = np.mean([np.roll(rings, i, axis=1) for i in range(-18, 19)], axis=0)
    shape = rings - background
    shape /= np.maximum(np.linalg.norm(shape, axis=1, keepdims=True), 1)
    return shape


def angular_dist(reference, observed):
    search = range(-35, 36)
    correlations = [np.sum(reference * np.roll(observed, phase, axis=1)) / RING_COUNT
                    for phase in search]
    best = int(np.argmax(correlations))
    return {
        "fixed_correlation": round(float(correlations[35]), 5),
        "closest_shift_degrees": -search[best],
        "closest_correlation": round(float(correlations[best]), 5),
    }


def audit(plates, calibration, result):
    config = json.loads(calibration.read_text())
    cameras = [Camera(**record) for record in config["wheels"]]
    paths = {key: plates / path for key, path in config["images"].items()}
    before = {key: cv.imread(str(path)) for key, path in paths.items()}
    after = {key: cv.imread(str(result / "final" / f"{key}.png")) for key in paths}
    anchor = next(camera for camera in cameras if camera.id == config["reference"])
    reference = profile(before[anchor.view], anchor)
    audit_frames = {}

    for view, source in before.items():
        path = result / "final" / f"{view}.png"
        output = after[view]
        shape = tuple(config["size"][::-1])
        assert source.shape == output.shape == (*shape, 3), view
        mask = cv.imread(str(result / "masks" / f"{view}.png"), cv.IMREAD_GRAYSCALE) > 0
        changed = np.any(source != output, axis=-1)
        assert not np.any(changed & ~mask), view
        allowed = np.zeros(shape, bool)
        report = []
        for camera in (camera for camera in cameras if camera.view == view):
            x0, y0, x1, y1 = camera.bounds
            y, x = np.mgrid[y0:y1, x0:x1]
            xy = np.stack([x, y], axis=-1)
            q = (xy - camera.center) @ camera.inverse.T
            allowed[y0:y1, x0:x1] |= (q * q).sum(axis=-1) < .995 ** 2
            angular_before = angular_dist(reference, profile(source, camera))
            angular_after = angular_dist(reference, profile(output, camera))
            report.append({"wheel": camera.id, "before": angular_before, "after": angular_after})
        exterior = int(np.count_nonzero(changed & ~allowed))
        assert exterior == 0, view
        if view in {"01", "05"}:
            assert paths[view].read_bytes() == path.read_bytes(), view
        audit_frames[view] = {
            "before_sha256": digest(paths[view]), "after_sha256": digest(path),
            "edited": int(changed.sum()), "outside_support": 0, "outside_rim": exterior,
            "angular_appearance": report,
        }

    report = {"reference": anchor.id, "views": audit_frames}
    (result / "audit.json").write_text(json.dumps(report, indent=2) + "\n")
    tiles = {}
    for view, img in after.items():
        tile = cv.resize(img, (560, 373), interpolation=cv.INTER_AREA)
        tile = cv.copyMakeBorder(tile, 0, 16, 0, 0, cv.BORDER_CONSTANT, value=(19, 19, 19))
        cv.putText(tile, view, (9, 384), cv.FONT_HERSHEY_SIMPLEX, .39, (214, 214, 214), 1, cv.LINE_AA)
        tiles[view] = tile
    summary = np.vstack([np.hstack([tiles[f"{i:02d}"] for i in pair]) for pair in ((1, 2), (3, 4), (5, 6))])
    write(result / "compare" / "six.png", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plates", type=Path)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("result", type=Path)
    args = parser.parse_args()
    audit(args.plates, args.calibration, args.result)
