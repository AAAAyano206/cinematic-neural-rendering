"""Render a public figure from the published aggregate holdout JSON alone."""

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np


INK = (44, 37, 29)
MUTED = (106, 96, 84)
RULE = (224, 218, 210)
WHITE = (255, 255, 255)
COLORS = {
    "fixed": (112, 102, 92), "mirror": (182, 86, 26), "view": (102, 131, 62),
    "rotated": (32, 95, 218), "shuffled": (147, 86, 131),
}
LABELS = {"fixed": "Fixed color", "mirror": "Aligned mirror", "view": "Camera view",
          "rotated": "180 deg refit", "shuffled": "Shuffled normals"}


def draw(stats, path):
    canvas = np.full((840, 1440, 3), (247, 244, 239), dtype=np.uint8)

    def label(value, x, y, size=0.55, color=INK, thickness=1):
        cv2.putText(canvas, value, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, thickness, cv2.LINE_AA)

    def panel(x, y, width, height):
        cv2.rectangle(canvas, (x, y), (x + width, y + height), WHITE, -1)
        cv2.rectangle(canvas, (x, y), (x + width, y + height), RULE, 1)

    label("R103  |  Can a background probe explain real paint reflections?", 40, 53, 0.95, INK, 2)
    count = stats["tested_observations"]
    frames = stats["tested_frames"]
    label(f"Three whole-lap holdouts   /   {frames} photos   /   {count} matched paint readings", 42, 86, 0.62, MUTED)
    panel(40, 113, 1360, 83)
    pooled = stats["frame_mean_mae_srgb8"]
    for i, key in enumerate(LABELS):
        x = 62 + i * 268
        label(LABELS[key], x, 144, 0.58, COLORS[key], 1)
        label(f"{pooled[key]:.3f}", x, 178, 0.91, INK, 2)
    label("8-bit RGB MAE", 1234, 179, 0.46, MUTED)

    panel(40, 215, 694, 433)
    label("A   Held-out color error by lap", 62, 252, 0.71, INK, 2)
    label("Change in 8-bit RGB MAE versus fixed color. Lower is better.", 62, 280, 0.50, MUTED)
    key_order = ("mirror", "view", "rotated", "shuffled")
    folds = stats["folds"]
    delta = [
        {key: fold["frame_mean_mae_srgb8"][key] - fold["frame_mean_mae_srgb8"]["fixed"] for key in key_order}
        for fold in (*folds, stats)
    ]
    tick_values = [n for entry in delta for n in entry.values()]
    lo, hi = min(-1, math.floor(min(tick_values))), max(1, math.ceil(max(tick_values)))

    def mapped_x(value):
        return int(round(169 + (value - lo) / (hi - lo) * 530))

    for tick in range(lo, hi + 1):
        x = mapped_x(tick)
        cv2.line(canvas, (x, 313), (x, 609), MUTED if tick == 0 else RULE, 1, cv2.LINE_AA)
        label(str(tick), x - 7, 301, 0.45, MUTED)
    for i, (name, entry) in enumerate(zip(("High", "Middle", "Low", "All photos"), delta)):
        y = 345 + i * 74
        label(name, 62, y + 4, 0.54)
        for j, key in enumerate(key_order):
            dy = y - 22 + j * 13
            cv2.line(canvas, (mapped_x(0), dy), (mapped_x(entry[key]), dy), COLORS[key], 5, cv2.LINE_AA)
            cv2.circle(canvas, (mapped_x(entry[key]), dy), 4, COLORS[key], -1, cv2.LINE_AA)
    for i, key in enumerate(key_order):
        x = 63 + i * 163
        cv2.circle(canvas, (x + 4, 628), 4, COLORS[key], -1, cv2.LINE_AA)
        label(LABELS[key], x + 14, 632, 0.45)

    panel(752, 215, 648, 433)
    label("B   Same-point brightness change", 775, 252, 0.71, INK, 2)
    label("Display-linear luminance difference error, x 1,000.", 775, 280, 0.50, MUTED)
    label("Two geometric endpoints per track. Lower is better.", 775, 302, 0.50, MUTED)
    paired_keys = ("fixed", "mirror", "rotated")
    maximum = max(fold["paired_change"]["luma_diff_mae_linear"][key] or 0
                  for fold in folds for key in paired_keys)
    for i, fold in enumerate(folds):
        y = 344 + i * 88
        pair = fold["paired_change"]
        label(f"{fold['held_lap'].title()}", 775, y, 0.54)
        label(f"{pair['pairs']} pairs", 775, y + 23, 0.46, MUTED)
        for j, key in enumerate(paired_keys):
            value = pair["luma_diff_mae_linear"][key]
            if value is None:
                continue
            dy = y - 14 + j * 18
            x = 866 + round(397 * value / maximum)
            cv2.line(canvas, (866, dy), (x, dy), COLORS[key], 6, cv2.LINE_AA)
            label(f"{value * 1000:.2f}", x + 9, dy + 4, 0.43)
    for i, key in enumerate(paired_keys):
        x = 776 + i * 168
        cv2.circle(canvas, (x + 4, 628), 4, COLORS[key], -1, cv2.LINE_AA)
        label(LABELS[key], x + 14, 632, 0.45)

    panel(40, 667, 1360, 132)
    worst = max((row for fold in folds for row in fold["frame_scores"]),
                key=lambda row: row["mae_srgb8"]["mirror"] - row["mae_srgb8"]["fixed"])
    number = worst["frame"]
    count = worst["points"]
    solid_angles = [fold["observed_solid_angle_fraction"] * 100 for fold in folds]
    label(f"Failure example  |  Held-out view {number:03d}, {count} door measurements", 62, 703, 0.63, INK, 2)
    label(
        "8-bit RGB MAE   " + "     ".join(f"{LABELS[key]} {worst['mae_srgb8'][key]:.2f}" for key in paired_keys),
        62, 738, 0.54,
    )
    label(f"Background solid angle measured per lap: {min(solid_angles):.1f}% to {max(solid_angles):.1f}%.",
          62, 773, 0.53, MUTED)
    if not cv2.imwrite(str(path), canvas):
        raise OSError(f"could not write {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("holdout", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    draw(json.loads(args.holdout.read_text()), args.output)


if __name__ == "__main__":
    main()
