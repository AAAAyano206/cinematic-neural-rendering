"""Fit the R79/R91 core on an explicit array bundle and run a lighting control."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import r79
import r91


def fit_bundle(bundle, mode, steps, device):
    def array(key, dtype=torch.float32):
        return torch.as_tensor(bundle[key], dtype=dtype, device=device)

    positions = array("xyz")
    normal = array("normal")
    material = array("part", torch.long)
    obs = array("obs")
    valid = array("valid", torch.bool)
    dirs = array("directions")
    view = array("view")
    env = np.asarray(bundle["probe"], dtype=np.float32)
    rotation = array("world_to_probe")
    ids = torch.where(((material == 1) | (material == 2)) & (valid.sum(1) >= 6))[0]
    if not len(ids):
        raise ValueError("At least one paint/glass point must have six valid observations")
    if env.ndim != 3 or env.shape[-1] != 3 or min(env.shape[:2]) < 2:
        raise ValueError("probe must be an H × W × 3 RGB environment image")
    rows = positions[ids], normal[ids], material[ids], obs[ids], valid[ids], dirs[ids]
    if mode == "r79":
        model, trace = r79.fit(*rows[3:], *rows[1:3], rows[0], steps=steps or 900)
        with torch.no_grad():
            body, source, rays, gain = model.components(torch.arange(len(ids), device=device), view[ids])
            flip = rays.new_tensor([-1, 1, -1])
            exposure = .18 / max(1e-5, r91.sky_average(env))
            novel = (body + gain * exposure * r91.incident(env, rays @ rotation.T)).clamp(0, 1)
            turn = (body + gain * exposure * r91.incident(env, (rays * flip) @ rotation.T)).clamp(0, 1)
            old = body + source
    else:
        spatial = mode in ("r91-b", "r91-d")
        if spatial:
            model = r91.SpatialOptics(*rows, positions, normal, material, ids)
            ids = torch.where((material == 1) | (material == 2))[0]
            query_ids = ids
        else:
            model = r91.Optics(*rows)
            query_ids = torch.arange(len(ids), device=device)
        model.fit(steps=steps or 520)
        trace = model.trace
        with torch.no_grad():
            base, weight = None, None
            if mode == "r91-d":
                base = array("frozen_rgb")[ids]
                weight = r91.paint_reliability(normal[ids], model.mean_normal[ids],
                                               valid[ids].sum(1), material[ids])
            body, novel, turn = r91.compare_rotation(model, query_ids, view[ids], env,
                                                     rotation, base, weight)
            if spatial:
                fitted, source, *_ = model.view_terms(view[ids], ids)
            else:
                source, *_ = model.components(query_ids, view[ids])
                fitted = model.body[query_ids]
            old = fitted + source
            if base is not None:
                old = r91.bounded_material(base, old, weight)
    values = dict(point_ids=ids, body=body, reconstructed=old, novel=novel, turn=turn)
    metrics = {
        "mode": mode,
        "query_points": len(ids),
        "body_to_novel_linear_mae": float((body - novel).abs().mean()),
        "novel_to_turn_linear_mae": float((novel - turn).abs().mean()),
        "trace": trace,
    }
    return {key: value.detach().cpu().numpy() for key, value in values.items()}, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mode", choices=["r79", "r91-a", "r91-b", "r91-d"], default="r91-d")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--steps", type=int)
    args = parser.parse_args()
    if args.steps is not None and args.steps < 1:
        parser.error("--steps must be positive")
    with np.load(args.input, allow_pickle=False) as bundle:
        arrays, metrics = fit_bundle(bundle, args.mode, args.steps, args.device)
    with args.output.open("wb") as output:
        np.savez_compressed(output, **arrays)
    report = args.output.with_suffix(args.output.suffix + ".json")
    report.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
