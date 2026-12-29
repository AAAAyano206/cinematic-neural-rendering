"""Measure held-out illumination changes in two WildRelight captures on CPU."""

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import subprocess

import matplotlib
import numpy as np
import OpenEXR

matplotlib.use("Agg")
from matplotlib import pyplot as plt

REPOSITORY = "https://huggingface.co/datasets/Lez/wildrelight"
REVISION = "90ab579145da9f3ea998d706c8defd0d4b87641f"
TRAIN = (0, 2, 4)
SCENES = {
    "parking": {
        "frames": 7,
        "roi": {
            "White side paint": [882, 488, 935, 516],
            "Windshield": [763, 484, 790, 499],
            "Side glass": [814, 498, 846, 509],
            "Front wheel": [775, 560, 792, 580],
            "Pavement": [803, 590, 901, 600],
        },
    },
    "foodtruck": {
        "frames": 6,
        "roi": {
            "Trailer side": [225, 89, 263, 118],
            "Trailer front": [552, 109, 620, 156],
            "Wheel": [299, 242, 323, 270],
            "Metal box": [653, 204, 691, 240],
        },
    },
}
WEIGHTS = np.array([0.2126, 0.7152, 0.0722])


def filenames(count):
    return ["meta.json"] + [
        f"{kind}/time{index}_{suffix}.exr"
        for index in range(count)
        for kind, suffix in (("photo", "hdr"), ("envmap", "envmap"))
    ]


def ensure_files(root, scene, count, fetch):
    files = filenames(count)
    for name in files:
        path = root / name
        if not path.is_file() and fetch:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".partial")
            url = f"{REPOSITORY}/resolve/{REVISION}/small-aligned/{scene}/{name}"
            subprocess.run(
                ["curl", "-fsSL", "--retry", "1", "--max-time", "70",
                 "--max-filesize", "12000000", "-o", str(tmp), url], check=True
            )
            tmp.replace(path)
        if not path.is_file():
            raise FileNotFoundError(path)
    return files


def checksum(path):
    with path.open("rb") as stream:
        return {"bytes": path.stat().st_size, "sha256": hashlib.file_digest(stream, "sha256").hexdigest()}


def load_luma(path):
    with OpenEXR.File(str(path)) as image:
        pixels = image.channels()["RGB"].pixels
        luma = pixels @ WEIGHTS
    if luma.ndim != 2 or not np.isfinite(luma).all() or np.any(luma < 0):
        raise ValueError(f"Invalid RGB luminance values in {path.name}")
    return luma


def spherical_mean(panorama):
    rows = panorama.shape[0]
    row_weight = np.sin(np.pi * (np.arange(rows) + 0.5) / rows)
    return float(np.average(panorama.mean(axis=1), weights=row_weight))


def timing(metadata, count):
    def parse(series):
        return {int(str(row["time"]).removeprefix("time")):
                datetime.strptime(row["shooting_time"], "%Y:%m:%d %H:%M:%S")
                for row in metadata[series]}

    photos = parse("photos")
    probes = parse("envmaps")
    return {
        "photo_elapsed_seconds": [(photos[i] - photos[0]).total_seconds() for i in range(count)],
        "probe_minus_photo_seconds": [(probes[i] - photos[i]).total_seconds() for i in range(count)],
    }


def score(values, energy, elapsed_seconds, train):
    target = np.log2(np.asarray(values))
    probe = np.log2(np.asarray(energy))
    if not (np.isfinite(target).all() and np.isfinite(probe).all()):
        raise ValueError("Holdout model requires strictly positive regional medians and probe means")
    test = np.array([i for i in range(len(target)) if i not in train])
    train = np.asarray(train)
    elapsed = np.asarray(elapsed_seconds)
    frozen = np.full(len(target), np.median(target[train]))
    time_prediction = np.interp(elapsed, elapsed[train], target[train])
    last, previous = train[-1], train[-2]
    future = elapsed > elapsed[last]
    last_slope = (target[last] - target[previous]) / (elapsed[last] - elapsed[previous])
    time_prediction[future] += last_slope * (elapsed[future] - elapsed[last])
    response = probe + np.median(target[train] - probe[train])
    reversed_pair = response.copy()
    reversed_pair[test] = response[test[::-1]]
    reference = target[0]

    def summarize(prediction):
        signed = prediction[test] - target[test]
        return {"mae_stops": float(np.mean(abs(signed))), "held_out_error_stops": signed.tolist(),
                "prediction_relative_to_time0_stops": (prediction - reference).tolist()}

    return {
        "target_relative_to_time0_stops": (target - reference).tolist(),
        "constant": summarize(frozen),
        "elapsed_time": summarize(time_prediction),
        "measured_probe": summarize(response),
        "reversed_probe_on_test": summarize(reversed_pair),
    }


def audit(root, scene, config, fetch):
    count = config["frames"]
    files = ensure_files(root, scene, count, fetch)
    metadata = json.loads((root / "meta.json").read_text())
    clock = timing(metadata, count)
    values = {name: [] for name in config["roi"]}
    photo_shapes, env_shapes, energy = set(), set(), []
    for index in range(count):
        photo = load_luma(root / f"photo/time{index}_hdr.exr")
        panorama = load_luma(root / f"envmap/time{index}_envmap.exr")
        photo_shapes.add(photo.shape[::-1])
        env_shapes.add(panorama.shape[::-1])
        energy.append(spherical_mean(panorama))
        for name, (x0, y0, x1, y1) in config["roi"].items():
            if not (0 <= x0 < x1 <= photo.shape[1] and 0 <= y0 < y1 <= photo.shape[0]):
                raise ValueError(f"Out-of-frame measurement box: {name}")
            values[name].append(float(np.median(photo[y0:y1, x0:x1])))

    changed = {}
    for name, samples in values.items():
        changed[name] = {
            "box_xyxy_exclusive": config["roi"][name],
            "luminance_proxy_median": samples,
            **score(samples, energy, clock["photo_elapsed_seconds"], TRAIN),
        }
    return {
        "file_integrity": {name: checksum(root / name) for name in files},
        "photo_shapes_wh": sorted(photo_shapes),
        "envmap_shapes_wh": sorted(env_shapes),
        "hdr_merge": metadata["hdr_method"],
        "alignment": metadata["alignment_method"],
        "reference_shutter": metadata["ref_shutter_fraction"],
        **clock,
        "train_time_indices": list(TRAIN),
        "held_out_time_indices": [i for i in range(count) if i not in TRAIN],
        "whole_sphere_luminance_proxy": energy,
        "regions": changed,
    }


def plot(data, path):
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8), layout="constrained")
    for row, (scene, series) in enumerate(data.items()):
        first, second = axes[row]
        times = np.arange(len(series["whole_sphere_luminance_proxy"]))
        energy = np.log2(np.asarray(series["whole_sphere_luminance_proxy"]))
        held = series["held_out_time_indices"]
        for index in held:
            first.axvspan(index - 0.22, index + 0.22, color="#e8ebf1", zorder=0)
        for name, region in series["regions"].items():
            first.plot(times, region["target_relative_to_time0_stops"], marker="o",
                       markersize=3, label=name)
        first.plot(times, energy - energy[0], color="#383838", linestyle="--", marker=".",
                   linewidth=1.8, label="Measured probe")
        first.set_title(f"{scene} · aligned HDR change", loc="left", fontweight="bold")
        first.set_xticks(times)
        first.set_xlabel("Capture index · shaded = held out")
        first.set_ylabel("Stops relative to time 0")
        first.grid(alpha=0.22)
        first.legend(ncols=2, fontsize=8, loc="lower left")
        regions = series["regions"]
        y = np.arange(len(regions))
        for offset, key, label, color in (
            (-0.30, "constant", "Constant", "#b6bac1"),
            (-0.10, "elapsed_time", "Elapsed time", "#637093"),
            (0.10, "measured_probe", "Paired probe", "#237f70"),
            (0.30, "reversed_probe_on_test", "Reversed test pairs", "#c66c49"),
        ):
            second.barh(y + offset, [record[key]["mae_stops"] for record in regions.values()],
                        height=0.18, color=color, label=label)
        second.set_yticks(y, list(regions))
        second.set_xlabel("Held-out mean absolute error (stops)")
        second.set_title(f"{scene} · regional brightness prediction", loc="left", fontweight="bold")
        second.grid(axis="x", alpha=0.25)
        if row == 0:
            second.legend(fontsize=8, loc="lower right")
    fig.suptitle("WildRelight — real lighting pairs on a parked van and a trailer",
                 fontsize=15, fontweight="bold")
    fig.savefig(path, dpi=145)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Parent directory containing parking/ and foodtruck/")
    parser.add_argument("output", type=Path)
    parser.add_argument("--fetch", action="store_true", help="Download any missing files")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    result = {scene: audit(args.data / scene, scene, config, args.fetch)
              for scene, config in SCENES.items()}
    (args.output / "lighting.json").write_text(
        json.dumps({"revision": REVISION, "linear_rgb_weights": WEIGHTS.tolist(),
                    "scenes": result}, indent=2) + "\n"
    )
    plot(result, args.output / "lighting-review.png")


if __name__ == "__main__":
    main()
