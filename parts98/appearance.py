"""Fit coordinate-based appearance residuals from per-track training observations."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

MODES = ("part_direction", "shared_direction", "part_static")
TRAIN_KEYS = {"xyz", "part", "track", "view", "direction", "rgb", "median", "allowed_views"}
QUERY_KEYS = {"xyz", "part", "track", "view", "direction", "xy", "median", "nearest", "angle"}
SEED = 98017
FEATURE_FREQS = (1, 2, 4, 8)
WIDTH, BATCH, STEPS = 64, 2048, 900
LEARNING_RATE, MAX_RESIDUAL = 0.003, 0.35


class AppearanceField(nn.Module):
    def __init__(self, part_count, mode):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"unknown mode: {mode}")
        self.mode = mode
        self.part_count = part_count
        self.register_buffer("frequencies", torch.tensor(FEATURE_FREQS) * torch.pi)
        xyz_dims = 3 * (1 + 2 * len(FEATURE_FREQS))
        self.net = nn.Sequential(
            nn.Linear(xyz_dims + 6 + part_count, WIDTH), nn.SiLU(),
            nn.Linear(WIDTH, WIDTH), nn.SiLU(), nn.Linear(WIDTH, 3),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, xyz, direction, part, median):
        phase = xyz[..., None] * self.frequencies
        fields = (xyz, phase.sin().flatten(1), phase.cos().flatten(1))
        direction_features = torch.cat((direction, direction.square()), dim=-1)
        part_features = F.one_hot(part, self.part_count).to(dtype=xyz.dtype)
        if self.mode == "part_static":
            direction_features = torch.zeros_like(direction_features)
        if self.mode == "shared_direction":
            part_features = torch.zeros_like(part_features)
        residual = MAX_RESIDUAL * self.net(torch.cat((*fields, direction_features, part_features), dim=1)).tanh()
        return (median + residual).clamp(0, 1)


def load_arrays(path, expected):
    with np.load(path, allow_pickle=False) as values:
        if set(values.files) != expected:
            raise ValueError(f"unexpected fields in {path.name}")
        return dict(values)


def validate_split(train, query):
    train_views, query_views = train["view"], query["view"]
    if len(train_views) == 0 or len(query_views) == 0:
        raise ValueError("empty train or query split")
    if np.intersect1d(train["allowed_views"], query_views).size:
        raise ValueError("overlap of allowed training and query camera IDs")
    if not np.isin(train_views, train["allowed_views"]).all():
        raise ValueError("training row has an unapproved camera ID")
    num_tracks = len(train["xyz"])
    for block, label in ((train, "train"), (query, "query")):
        indices = block["track"]
        if len(indices) != len(block["view"]) or np.any((indices < 0) | (indices >= num_tracks)):
            raise ValueError(f"invalid {label} track mapping")
        if not np.isfinite(block["direction"]).all() or block["direction"].shape != (len(indices), 3):
            raise ValueError(f"invalid {label} direction array")
        if not all(np.array_equal(train[key], block[key]) for key in ("xyz", "part", "median")):
            raise ValueError(f"{label} differs from training track geometry or anchors")
    if not np.isin(query["track"], train["track"]).all():
        raise ValueError("query has tracks outside the training geometry")
    if not np.isfinite(train["rgb"]).all() or not np.isfinite(query["nearest"]).all():
        raise ValueError("nonfinite color samples")


def features(block, origin, scale, device):
    track = block["track"]
    point = (block["xyz"][track] - origin) / scale
    return (
        torch.as_tensor(point, dtype=torch.float32, device=device),
        torch.as_tensor(block["direction"], dtype=torch.float32, device=device),
        torch.as_tensor(block["part"][track], dtype=torch.long, device=device),
        torch.as_tensor(block["median"][track] / 255, dtype=torch.float32, device=device),
    )


def fit(train, train_features, query_features, part_count, mode, device, steps=STEPS):
    torch.manual_seed(SEED)
    estimator = AppearanceField(part_count, mode).to(device)
    rgb = torch.as_tensor(train["rgb"] / 255, dtype=torch.float32, device=device)
    generator = torch.Generator(device=device).manual_seed(SEED)
    optimizer = torch.optim.AdamW(estimator.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    started = time.perf_counter()
    for step in range(steps):
        if step == int(0.7 * steps):
            optimizer.param_groups[0]["lr"] = LEARNING_RATE * 0.35
        idx = torch.randint(len(rgb), (BATCH,), generator=generator, device=device)
        color = estimator(*(value[idx] for value in train_features))
        loss = F.smooth_l1_loss(color, rgb[idx], beta=0.04)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    with torch.inference_mode():
        prediction = estimator(*query_features).cpu().numpy() * 255
    return prediction, {
        "seconds": time.perf_counter() - started,
        "last_batch_smooth_l1": float(loss.detach().cpu()),
        "parameters": sum(p.numel() for p in estimator.parameters()),
    }


def run(train_path, query_path, output, device_name, steps):
    train, query = load_arrays(train_path, TRAIN_KEYS), load_arrays(query_path, QUERY_KEYS)
    validate_split(train, query)
    device = torch.device(device_name)
    torch.set_num_threads(1)
    coords = train["xyz"][np.unique(train["track"])]
    origin = coords.mean(axis=0)
    scale = float(np.abs(coords - origin).max())
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("training coordinates must have nonzero finite extent")
    train_features = features(train, origin, scale, device)
    query_features = features(query, origin, scale, device)
    part_count = int(train["part"].max() + 1)
    prediction, timing = {}, {}
    for mode in MODES:
        prediction[mode], timing[mode] = fit(
            train, train_features, query_features, part_count, mode, device, steps
        )
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / "predictions.npz", **prediction)
    summary = {
        "torch": torch.__version__, "numpy": np.__version__,
        "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "training_rows": len(train["track"]), "query_rows": len(query["track"]),
        "training_cameras": len(np.unique(train["view"])), "query_cameras": len(np.unique(query["view"])),
        "seed": SEED, "steps": steps, "batch": BATCH, "learning_rate": LEARNING_RATE,
        "input_sha256": [hashlib.sha256(path.read_bytes()).hexdigest() for path in (train_path, query_path)],
        "modes": timing,
    }
    (output / "receipt.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"{len(train['track'])} train / {len(query['track'])} query; "
          f"model compute {sum(row['seconds'] for row in timing.values()):.2f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("queries", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--steps", type=int, default=STEPS)
    options = parser.parse_args()
    if options.steps < 1:
        parser.error("--steps must be positive")
    run(options.train, options.queries, options.output, options.device, options.steps)
