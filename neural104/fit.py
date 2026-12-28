"""Fit and query a bounded appearance field on existing RGB-D surface tracks."""
import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

SEED, STEPS, BATCH = 104017, 700, 1024
LEARNING_RATE = 0.003
GRID_PX = 3.75
CAPS = np.array([0.16, 0.085, 0.045], dtype=np.float32)
MODES = ("no_geometry", "geometry")
INPUTS = ("train.npz", "query.npz", "tracks.npz")
TRAIN = {"xyz", "part", "track", "view", "direction", "rgb", "median", "allowed_views"}
QUERY = {"xyz", "part", "track", "view", "direction", "xy", "median", "nearest", "angle"}
TRACKS = {"xyz", "region", "reference_xy"}


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_npz(path, fields):
    with np.load(path, allow_pickle=False) as data:
        if set(data.files) != fields:
            raise ValueError(f"unexpected fields in {path.name}")
        return dict(data)


def load_inputs(directory):
    train, query, tracks = (
        read_npz(directory / name, fields) for name, fields in zip(INPUTS, (TRAIN, QUERY, TRACKS))
    )
    if (not len(train["track"]) or not len(query["track"])
            or np.intersect1d(train["allowed_views"], query["view"]).size
            or not np.isin(train["view"], train["allowed_views"]).all()):
        raise ValueError("invalid or overlapping camera partitions")
    for block in (train, query):
        count = len(block["track"])
        if (np.any((block["track"] < 0) | (block["track"] >= len(train["xyz"])))
                or block["view"].shape != (count,)
                or len(np.unique(np.stack((block["track"], block["view"]), axis=1), axis=0)) != count
                or block["direction"].shape != (count, 3)
                or not np.allclose(np.linalg.norm(block["direction"], axis=1), 1, atol=1e-5)
                or not all(np.isfinite(value).all() for value in block.values())):
            raise ValueError("invalid, duplicate, or nonfinite ray")
    if (not all(np.array_equal(train[key], query[key]) for key in ("xyz", "part", "median"))
            or not np.array_equal(train["xyz"], tracks["xyz"])
            or not np.array_equal(train["part"], tracks["region"] % len(CAPS))
            or not np.isin(query["track"], train["track"]).all()
            or not np.isfinite(tracks["reference_xy"]).all()
            or train["rgb"].shape != (len(train["track"]), 3)
            or np.any((train["rgb"] < 0) | (train["rgb"] > 255))):
        raise ValueError("invalid track geometry or color anchors")
    return train, query, tracks


def cells_of(xy):
    return np.floor(xy / GRID_PX).astype(int)


def estimate_normals(train, tracks):
    xyz, region = tracks["xyz"], tracks["region"]
    cells = cells_of(tracks["reference_xy"])
    lookup = {(int(r), x, y): i for i, (r, (x, y)) in enumerate(zip(region, cells))}
    toward_cameras = np.zeros_like(xyz)
    np.add.at(toward_cameras, train["track"], train["direction"])
    normals = np.zeros_like(xyz)
    offsets = [(dx, dy) for dx in range(-2, 3) for dy in range(-2, 3)]
    for i in np.unique(train["track"]):
        x, y = cells[i]
        near = [lookup.get((int(region[i]), x + dx, y + dy)) for dx, dy in offsets]
        pts = xyz[[index for index in near if index is not None]]
        pts = pts[np.linalg.norm(pts - xyz[i], axis=1) <= 0.08]
        if len(pts) < 5:
            continue
        pts = pts - pts.mean(axis=0)
        value, basis = np.linalg.eigh(pts.T @ pts)
        if value[2] <= 1e-10 or value[1] < 0.08 * value[2] or value[0] > 0.30 * value[1]:
            continue
        normal = basis[:, 0]
        normals[i] = normal if normal @ toward_cameras[i] > 0 else -normal
    return normals


def track_rows(values):
    order = np.argsort(values, kind="stable")
    cuts = np.flatnonzero(np.diff(values[order])) + 1
    return {int(values[group[0]]): group for group in np.split(order, cuts)}


def angle_prior(train, target, training):
    """Use a stable angular kernel and exclude a training row's own camera."""
    count = len(target["track"])
    blended = np.zeros((count, 3), dtype=np.float32)
    nearest = np.zeros_like(blended)
    angle = np.zeros(count, dtype=np.float32)
    reference = track_rows(train["track"])
    for track, rows in track_rows(target["track"]).items():
        same = reference[track]
        if len(same) < 3:
            raise ValueError("a track has fewer than three distinct training cameras")
        samples = train["rgb"][same]
        if not np.array_equal(train["median"][track], np.median(samples, axis=0)):
            raise ValueError("supplied median differs from training RGB")
        dot = target["direction"][rows] @ train["direction"][same].T
        degrees = np.rad2deg(np.arccos(np.clip(dot, -1, 1)))
        if training:
            degrees[target["view"][rows, None] == train["view"][same][None, :]] = np.inf
        selected = degrees.argmin(axis=1)
        best = degrees[np.arange(len(rows)), selected]
        weights = np.exp(-(degrees ** 2 - best[:, None] ** 2) / (2 * 12.0 ** 2))
        blended[rows] = (weights @ samples) / weights.sum(axis=1, keepdims=True)
        nearest[rows] = samples[selected]
        angle[rows] = best
    return blended, nearest, angle


def encoded(block, normals, origin, scale, angular_gap):
    track = block["track"]
    xyz = (block["xyz"][track] - origin) / scale
    part = block["part"][track]
    direction = block["direction"]
    normal = normals[track]
    incidence = np.einsum("ij,ij->i", direction, normal)[:, None]
    reflected = 2 * incidence * normal - direction
    reflected[~normal.any(axis=1)] = 0
    geometry = np.concatenate((normal, reflected, incidence), axis=1)
    phase = xyz[:, :, None] * (np.pi * np.array([1, 2, 4, 8], dtype=np.float32))
    appearance = np.column_stack((xyz, np.sin(phase).reshape(len(xyz), -1),
                                  np.cos(phase).reshape(len(xyz), -1), direction, direction ** 2,
                                  np.eye(len(CAPS), dtype=np.float32)[part]))
    cap = CAPS[part] * np.exp(-angular_gap / 32.0)
    return np.column_stack((appearance, geometry)), cap[:, None]


class Field(nn.Module):
    def __init__(self, dims):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(dims, 64), nn.SiLU(), nn.Linear(64, 64),
                                    nn.SiLU(), nn.Linear(64, 3))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, features, base, cap):
        residual = cap * self.layers(features).tanh()
        return (base + residual).clamp(0, 1), residual


def fit(train_pack, query_pack, mode, device, steps):
    started = time.perf_counter()
    features, base, cap, truth = [torch.from_numpy(array).to(device) for array in train_pack]
    queries, query_base, query_cap = [torch.from_numpy(array).to(device) for array in query_pack]
    if mode == "no_geometry":
        features[:, -7:] = 0
        queries[:, -7:] = 0
    torch.manual_seed(SEED)
    sampler = torch.Generator(device=device).manual_seed(SEED)
    field = Field(features.shape[1]).to(device)
    optimizer = torch.optim.AdamW(field.parameters(), lr=LEARNING_RATE)
    milestones = {0, steps // 2, steps - 1}
    trace = []
    for step in range(steps):
        if step == int(steps * 0.7):
            optimizer.param_groups[0]["lr"] *= 0.35
        rows = torch.randint(len(features), (BATCH,), generator=sampler, device=device)
        output, residual = field(features[rows], base[rows], cap[rows])
        photometric = F.smooth_l1_loss(output, truth[rows], beta=0.04)
        loss = photometric + 0.015 * residual.abs().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step in milestones:
            trace.append({"step": step + 1, "loss": float(loss.detach().cpu())})
    with torch.inference_mode():
        result, _ = field(queries, query_base, query_cap)
        colors = result.cpu().numpy() * 255.0
    return colors, {
        "fit_and_predict_s": time.perf_counter() - started,
        "training_trace": trace,
        "parameters": sum(p.numel() for p in field.parameters()),
    }


def run(directory, output, device_name, steps):
    started = time.perf_counter()
    train, query, tracks = load_inputs(directory)
    train_base, _, train_gap = angle_prior(train, train, training=True)
    query_base, nearest, query_gap = angle_prior(train, query, training=False)
    if (np.any(query_gap < 7.999) or not np.allclose(query_gap, query["angle"], atol=0.001)
            or not np.array_equal(nearest, query["nearest"])):
        raise ValueError("query angular support disagrees with the train-only re-computation")
    normals = estimate_normals(train, tracks)
    support = np.unique(train["track"])
    positions = train["xyz"][support]
    center = positions.mean(axis=0)
    scale = np.abs(positions - center).max()
    if not scale > 0:
        raise ValueError("training coordinates have no spatial extent")
    tf, tcap = encoded(train, normals, center, scale, train_gap)
    qf, qcap = encoded(query, normals, center, scale, query_gap)
    training = tf, train_base / 255, tcap, train["rgb"] / 255
    targets = qf, query_base / 255, qcap
    device = torch.device(device_name)
    torch.set_num_threads(1)
    rows = query["track"]
    predictions = {"median": train["median"][rows], "nearest": nearest, "angular": query_base}
    profile = {}
    prepare_s = time.perf_counter() - started
    for mode in MODES:
        # Tensor transfers on CPU alias NumPy storage, so preserve the shared feature arrays.
        tr = (tf.copy(), *training[1:])
        qa = (qf.copy(), *targets[1:])
        predictions[mode], profile[mode] = fit(tr, qa, mode, device, steps)
    output.mkdir(parents=True, exist_ok=False)
    result = output / "predictions.npz"
    np.savez_compressed(result, **predictions)
    receipt = {
        "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "python": platform.python_version(), "torch": str(torch.__version__), "numpy": np.__version__,
        "seed": SEED, "steps": steps, "batch": BATCH, "lr": LEARNING_RATE,
        "input_sha256": {name: sha256(directory / name) for name in INPUTS},
        "prediction_sha256": sha256(result),
        "train_rays": len(train["track"]), "target_rays": len(query["track"]),
        "train_views": len(np.unique(train["view"])), "query_views": len(np.unique(query["view"])),
        "train_tracks": len(support), "tracks_with_normals": int(normals.any(axis=1).sum()),
        "min_gap_deg": float(query_gap.min()),
        "prepare_s": prepare_s, "modes": profile, "total_s": time.perf_counter() - started,
    }
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: receipt[k] for k in ("hardware", "steps", "train_rays", "target_rays", "total_s")}))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("prepared_fold", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--device", default="cpu")
    cli.add_argument("--steps", type=int, default=STEPS)
    args = cli.parse_args()
    if args.steps < 1:
        cli.error("--steps must be positive")
    run(args.prepared_fold, args.output, args.device, args.steps)
