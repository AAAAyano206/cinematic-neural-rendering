"""Verify original RGB, protection, exact replay, and single-layer interventions."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from render import SHAPE, audit_change, sha, wheels


def rgb(path):
    with Image.open(path) as frame:
        if frame.size != SHAPE[::-1] or frame.mode != "RGB":
            raise ValueError(f"invalid RGB file {path.name}")
        return np.array(frame)


def plane(path):
    with Image.open(path) as frame:
        if frame.size != SHAPE[::-1] or frame.mode != "L":
            raise ValueError(f"invalid mask {path.name}")
        return np.array(frame)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("public", type=Path)
    parser.add_argument("replay", type=Path)
    args = parser.parse_args()
    config = json.loads((Path(__file__).resolve().parent / "regions.json").read_text())
    records = json.loads((args.public / "renders.json").read_text())["frames"]
    if [str(i).zfill(2) for i in range(1, 7)] != [row["view"] for row in records]:
        raise ValueError("render manifest must contain exactly six ordered cameras")
    totals = dict(images=0, lossless_replays=0, baseline_changes=0, protected_outside=0,
                  protected_wheels=0, verified_interventions=0)
    for record in records:
        key = record["view"]
        name = key + ".png"
        baseline_path = args.baseline / f"shared-{name}"
        baseline = rgb(baseline_path)
        if sha(baseline_path) != record["baseline_sha256"]:
            raise ValueError("incorrect R106f base")
        labels = plane(args.public / "support" / name)
        foreground = plane(args.public / "foreground" / name) > 0
        wheel = wheels(config[key])
        if not np.isin(labels, [0, 1, 2]).all():
            raise ValueError("undefined edit-mask label")
        if np.any((labels != 0) & (~foreground | wheel)):
            raise ValueError("edit mask includes protected pixels")
        final_path = args.public / "final" / name
        if sha(final_path) != record["outputs"]["final"]:
            raise ValueError("incorrect final PNG")
        final = rgb(final_path)
        changed = np.any(final != baseline, axis=2)
        if np.any(changed & ((labels == 0) | ~foreground | wheel)):
            raise ValueError("R106f protected pixel changed")
        if not np.array_equal(plane(args.replay / "support" / name), labels):
            raise ValueError("replayed edit mask differs")
        for group, digest in record["outputs"].items():
            path = args.replay / group / name
            variant = rgb(path)
            if sha(path) != digest:
                raise ValueError(f"{key} {group} did not replay byte for byte")
            if group == "final" and not np.array_equal(final, variant):
                raise ValueError("replayed final RGB differs")
            if group in ("off-reflection", "off-transmission", "off-paint"):
                label = 2 if group == "off-paint" else 1
                change = audit_change(final, variant, labels == label)
                if change["changed_outside_domain"] or not change["changed_pixels"]:
                    raise ValueError(f"{key} {group} failed support isolation")
                totals["verified_interventions"] += 1
            totals["lossless_replays"] += 1
        totals["images"] += 1
        totals["baseline_changes"] += int(changed.sum())
        totals["protected_outside"] += int(np.count_nonzero(~foreground))
        totals["protected_wheels"] += int(wheel.sum())
    print(json.dumps(totals, indent=2))


if __name__ == "__main__":
    main()
