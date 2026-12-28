"""Apply the R92, R93 or R95 core to six explicitly calibrated 800×600 BGR views."""
import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

import fuse
from grounding import fuse_view
from matte import mask
from projection import Projector, VIEWS
import r92
import r93
import register


def fuse_views(bundle, settings, projector, mode="r93"):
    k = bundle["intrinsics"]
    poses = bundle["poses"]
    hubs = bundle["hubs"]
    plates = bundle["plates"]
    frozen = bundle["frozen"]
    baseline = bundle["baseline"]
    if k.shape != (3, 3) or poses.shape != (VIEWS, 4, 4):
        raise ValueError("intrinsics must be (3,3) and poses (6,4,4)")
    for frames in (plates, frozen, baseline):
        if frames.dtype != np.uint8 or frames.shape != (VIEWS, 600, 800, 3):
            raise ValueError("plates, frozen and baseline must be uint8 (6,600,800,3)")
    projection = k @ poses[:, :3, :]
    cache = projector.project(bundle["xyz"], projection)
    shots = settings["shots"]
    if len(shots) != VIEWS:
        raise ValueError("Exactly six shot settings are required")
    targets = settings["target"]
    strength = settings.get("strength", .82 if mode == "r92" else 1.0)
    if not 0 <= strength <= 1:
        raise ValueError("strength must be between 0 and 1")
    mattes = [mask(base, plate, shot, density) for base, plate, shot, density in
              zip(frozen, plates, shots, cache[2], strict=True)]
    if mode == "r93":
        panels = np.stack(list(r93.split(bundle["sheet"])))
        source_photo = bundle["source_photo"]
        registrations, diagnostics, masks = [], [], []
        for photo, panel, shot, matte in zip(source_photo, panels, shots, mattes, strict=True):
            matrix, diag = register.estimate(photo, panel, shot["box"])
            allowed = r93.permitted_source(panel, matte, matrix)
            registrations.append(matrix)
            diagnostics.append(diag)
            masks.append(np.repeat((255 * allowed)[..., None], 3, axis=-1))
        surfaces, weight = projector.render(cache, panels, registrations)
        source_mask, _ = projector.render(cache, np.stack(masks), registrations)
        support = (weight >= .07) & (source_mask.min(-1) >= 253.5)

    frames, rows = [], []
    for i, (base, plate, shot, matte, frame, pose) in enumerate(
        zip(frozen, plates, shots, mattes, baseline, poses, strict=True)
    ):
        outline = shot["window"]
        if mode == "r92":
            def detail(frame, corrected, shot, geo, target):
                return r92.photometric_detail(frame, corrected, shot, geo, target,
                                               outline, strength)

            rng = np.random.default_rng(fuse.SEED + settings.get("seed_offset", 0) + i + 1)
            corrected, _, row = fuse.fit_view(frame, base, plate, shot, (matte, k, pose, hubs),
                                              targets, "residual", rng, surface_filter=detail)
        elif mode == "r95":
            variants, row = fuse_view(frame, plate, base, matte, k, pose, hubs, shot, targets)
            corrected = variants["joint"]
        else:
            corrected, row = r93.combine(frame, plate, surfaces[i], support[i], shot, matte,
                                         k, pose, hubs, outline, shot["protected_lamps"],
                                         targets, strength)
            row["registration"] = diagnostics[i]
        frames.append(corrected)
        rows.append(dict(row, view=i + 1, angle_deg=shot["angle"]))
    return np.stack(frames), rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("settings", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--mode", choices=["r92", "r93", "r95"], default="r93")
    args = parser.parse_args()
    cv.setNumThreads(2)
    cv.setRNGSeed(9301)
    settings = json.loads(args.settings.read_text())
    with np.load(args.input, allow_pickle=False) as bundle:
        frames, rows = fuse_views(bundle, settings, Projector(args.library), args.mode)
    args.output.mkdir(parents=True, exist_ok=True)
    for i, frame in enumerate(frames, 1):
        if not cv.imwrite(str(args.output / f"{i:02}.png"), frame):
            raise OSError(f"Unable to write frame {i}")
    (args.output / "metrics.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
