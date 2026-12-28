"""Fit wheel-local appearance with depth-sorted 3D Gaussians."""
from argparse import ArgumentParser
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import json
import time

import gsplat
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

RIM = .239
SIZE = (800, 600)
SEED = 10801
VIEWS = (2, 3, 4, 6)
MODES = ("full", "static", "flat")


def gpu(array):
    return torch.as_tensor(array, device="cuda", dtype=torch.float32)


def digest(path):
    with path.open("rb") as stream:
        return sha256(stream.read()).hexdigest()


def load_rgb(path, resize=False):
    with Image.open(path) as image:
        image = image.convert("RGB")
        if resize:
            image = image.resize(SIZE, Image.Resampling.LANCZOS)
        return np.array(image)


def seed():
    torch.manual_seed(SEED)
    torch.set_num_threads(1)


def brake(hub):
    """Inferred rotor and caliper where the capture has no component labels."""
    side = np.sign(hub[0])
    pitch = .008
    u, v = np.meshgrid(np.arange(-.194, .195, pitch), np.arange(-.194, .195, pitch))
    radius = np.hypot(u, v)
    rotor = (radius < .185) & (radius > .062)
    caliper = ((u + .135)**2 / .042**2 + (v - .036)**2 / .051**2) < 1
    use = rotor | caliper
    caliper = caliper[use]
    gray = .16 + .025 * np.cos(radius[use] * 485)
    rgb = np.repeat(gray[:, None], 3, axis=1)
    rgb[caliper] = [.132, .116, .103]
    xyz = np.column_stack((np.where(caliper, -.056, -.098) * side, v[use], -side * u[use]))
    scale = np.tile([.0028, pitch * .72, pitch * .72], (len(xyz), 1))
    quat = np.tile([1., 0., 0., 0.], (len(xyz), 1))
    return xyz + hub, scale, quat, np.full(len(xyz), .68), rgb


def flattened(xyz, scale, quat, hub):
    """Keep in-plane covariance and collapse out-of-plane centers and covariance."""
    points = xyz.clone()
    points[:, 0] = hub[0]
    w, x, y, z = F.normalize(quat, dim=-1).unbind(1)
    dy = torch.stack((2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)), 1) * scale
    dz = torch.stack((2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)), 1) * scale
    yy, zz, yz = dy.square().sum(1), dz.square().sum(1), (dy*dz).sum(1)
    angle = .5 * torch.atan2(2*yz, yy-zz)
    gap = torch.hypot(yy-zz, 2*yz)
    major = ((yy+zz+gap)/2).clamp_min(1e-8).sqrt()
    minor = ((yy+zz-gap)/2).clamp_min(1e-8).sqrt()
    zero = torch.zeros_like(angle)
    rotation = torch.stack((torch.cos(angle/2), torch.sin(angle/2), zero, zero), 1)
    return points, torch.stack((torch.full_like(major, .0006), major, minor), 1), rotation


@dataclass
class Wheel:
    hub: torch.Tensor
    geometry: tuple
    flat: tuple
    opacity: torch.Tensor
    prior: torch.Tensor
    features: torch.Tensor
    old_direction: torch.Tensor
    captured_count: int


def create_wheels(model, hubs):
    with np.load(model) as archive:
        data = {key: archive[key] for key in ("x", "r", "quat", "opacity", "dc", "sh")}
    wheels = []
    for number, hub in enumerate(hubs):
        delta = data["x"] - hub
        side = np.sign(hub[0])
        depth = delta[:, 0] * side
        radius = np.linalg.norm(delta[:, 1:], axis=1)
        use = (radius < .252) & (depth > -.12) & (depth < .093) & (data["opacity"] > .06)
        count = int(use.sum())
        if count < 300:
            raise ValueError(f"Insufficient wheel geometry for wheel {number}: {count}")
        dc = 1 / (1 + np.exp(-np.clip(data["dc"][use], -12, 12)))
        dc = np.minimum(dc * .83, .65)
        base = [data["x"][use], data["r"][use], data["quat"][use], data["opacity"][use], dc]
        xyz, scale, quat, opacity, prior = [
            gpu(np.concatenate((a, b))) for a, b in zip(base, brake(hub))
        ]
        scale = scale.clamp_max(.028)
        tensor_hub = gpu(hub)
        local_delta = (xyz - tensor_hub) / RIM
        local = torch.stack((side*local_delta[:, 0], local_delta[:, 1], -side*local_delta[:, 2]), 1)
        phase = local[:, :, None] * gpu([np.pi, 3*np.pi])
        identity = F.one_hot(torch.full((len(xyz),), number, device="cuda"), 4).float()
        is_brake = (torch.arange(len(xyz), device="cuda") >= count)[:, None]
        features = torch.cat((local, phase.sin().flatten(1), phase.cos().flatten(1),
                              identity, prior, is_brake), 1)
        direction = gpu(np.concatenate((data["sh"][:, use], np.zeros((3, len(xyz)-count, 3))), axis=1))
        wheels.append(Wheel(tensor_hub, (xyz, scale, quat), flattened(xyz, scale, quat, tensor_hub),
                            opacity, prior, features, direction, count))
    return wheels


@dataclass
class Shot:
    view: int
    wheel: int
    pose: torch.Tensor
    k: torch.Tensor
    center: torch.Tensor
    box: tuple
    support: torch.Tensor
    core: torch.Tensor
    unit: torch.Tensor


def shot(view, index, pose, k, wheel, size=SIZE, min_px=16):
    center = torch.linalg.solve(pose[:3, :3], -pose[:3, 3])
    side = float(wheel.hub[0].sign())
    to_camera = F.normalize(center-wheel.hub, dim=0)
    if float(side*to_camera[0]) < .30:
        return None
    theta = torch.linspace(0, 2*torch.pi, 128, device="cuda")
    ring = torch.stack((torch.zeros_like(theta), theta.sin(), -side*theta.cos()), 1)
    cam = (wheel.hub + RIM*ring) @ pose[:3, :3].T + pose[:3, 3]
    uv = cam @ k.T
    outline = uv[:, :2] / uv[:, 2:]
    minor = 2*torch.linalg.svdvals(outline-outline.mean(0))[-1] / np.sqrt(len(theta)/2)
    if float(minor) < min_px:
        return None
    x0, y0 = (outline.amin(0).floor().int()-2).tolist()
    x1, y1 = (outline.amax(0).ceil().int()+3).tolist()
    if x0 < 0 or y0 < 0 or x1 > size[0] or y1 > size[1]:
        return None
    kk = k.clone()
    kk[0, 2] -= x0
    kk[1, 2] -= y0
    yy, xx = torch.meshgrid(torch.arange(y1-y0, device="cuda"),
                            torch.arange(x1-x0, device="cuda"), indexing="ij")
    xyz = torch.stack((xx+.5, yy+.5, torch.ones_like(xx)), 2)
    rays = (xyz @ torch.linalg.inv(kk).T) @ pose[:3, :3]
    intersect = center + rays * ((wheel.hub[0]-center[0]) / rays[..., :1])
    unit = (intersect[..., 1:]-wheel.hub[1:]) / RIM
    unit = torch.stack((-side*unit[..., 1], unit[..., 0]), 2)
    radius = unit.norm(dim=2)
    fade = ((.99-radius)/.12).clamp(0, 1)
    support = fade.square() * (3-2*fade)
    return Shot(view, index, pose, kk, center, (x0, y0, x1, y1), support, radius <= .84, unit)


class Radiance(nn.Module):
    def __init__(self):
        super().__init__()
        self.base = nn.Sequential(nn.Linear(23, 48), nn.SiLU(), nn.Linear(48, 32),
                                  nn.SiLU(), nn.Linear(32, 3))
        self.angular = nn.Sequential(nn.Linear(29, 40), nn.SiLU(), nn.Linear(40, 24),
                                     nn.SiLU(), nn.Linear(24, 3))
        for net in (self.base, self.angular):
            nn.init.zeros_(net[-1].weight)
            nn.init.zeros_(net[-1].bias)

    def forward(self, wheel, center, mode, disable_direction=False):
        features = wheel.features
        base = wheel.prior + self.base(features).tanh()*.19
        if mode == "static" or disable_direction:
            return base.clamp(.008, .76)
        sight = F.normalize(center-wheel.geometry[0], dim=1)
        normal = torch.zeros_like(sight)
        normal[:, 0] = wheel.hub[0].sign()
        reference = torch.cat((features, normal, normal.square()), 1)
        query = torch.cat((features, sight, sight.square()), 1)
        angular = (self.angular(query)-self.angular(reference)).tanh()*.085
        inherited = ((sight-normal).T[:, :, None]*wheel.old_direction).sum(0).tanh()*.035
        return (base+angular+inherited).clamp(.008, .76)


def splat(wheel, item, colors, mode, depth=False, selected=slice(None)):
    xyz, scale, quat = wheel.flat if mode == "flat" else wheel.geometry
    x0, y0, x1, y1 = item.box
    rgb, alpha, _ = gsplat.rasterization(
        xyz[selected].contiguous(), quat[selected].contiguous(), scale[selected].contiguous(),
        wheel.opacity[selected].contiguous(), colors[selected].contiguous(),
        item.pose[None].contiguous(), item.k[None].contiguous(),
        width=x1-x0, height=y1-y0, packed=False, near_plane=.1, far_plane=25.,
        render_mode="RGB+ED" if depth else "RGB", rasterize_mode="antialiased")
    return rgb[0], alpha[0, ..., 0]


def crop(array, item):
    x0, y0, x1, y1 = item.box
    return array[y0:y1, x0:x1]


def fit(wheels, shots, source, mode, steps):
    seed()
    model = Radiance().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.006)
    targets = [crop(gpu(source[item.view])/255, item) for item in shots]
    order = np.random.default_rng(SEED)
    loss_trace = []
    start = time.monotonic()
    for step in range(steps):
        if step % len(shots) == 0:
            sequence = order.permutation(len(shots))
        i = int(sequence[step % len(shots)])
        item, target = shots[i], targets[i]
        wheel = wheels[item.wheel]
        colors = model(wheel, item.center, mode)
        rgb, alpha = splat(wheel, item, colors, mode)
        pred = rgb + (1-alpha[..., None])*.058
        photo = (pred-target).abs()[item.support > .72].mean()
        prior = (wheel.prior-colors).abs().mean()
        loss = photo + .21*prior
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step == int(.7*steps):
            optimizer.param_groups[0]["lr"] *= .35
        if step == 0 or step + 1 == steps:
            loss_trace.append([step+1, float(loss.detach())])
    torch.cuda.synchronize()
    return model.eval(), dict(loss=loss_trace, seconds=time.monotonic()-start,
                              shots=[[item.view, item.wheel] for item in shots])


def as_byte(value):
    return (value.clamp(0, 1)*255).round().byte().cpu().numpy()


@torch.no_grad()
def display(wheels, shots, images, supervision, model, mode, out, diagnostic=False):
    dest = out / mode
    dest.mkdir()
    rows = []
    for i in range(1, 7):
        base = images[i]
        result = base.copy()
        support = np.zeros(base.shape[:2], dtype=bool)
        for item in [entry for entry in shots if entry.view == i]:
            wheel = wheels[item.wheel]
            colors = model(wheel, item.center, mode)
            rgb, alpha = splat(wheel, item, colors, mode, depth=True)
            rendered = rgb[..., :3] + (1-alpha[..., None])*.058
            old = crop(gpu(base)/255, item)
            target = crop(gpu(supervision[i])/255, item)
            mix = old.lerp(rendered, item.support[..., None])
            changed = as_byte(mix)
            crop(result, item)[:] = changed
            crop(support, item)[:] |= item.support.cpu().numpy() > 0
            flags = item.core
            row = dict(wheel=item.wheel, pixels=int(flags.sum()), alpha=float(alpha[flags].mean()),
                       mae_r106f=float((old-target).abs()[flags].mean()*255),
                       mae=float((mix-target).abs()[flags].mean()*255))
            if diagnostic:
                code = torch.zeros_like(colors)
                code[:wheel.captured_count, 0] = 1
                code[wheel.captured_count:, 2] = 1
                layer, _ = splat(wheel, item, code, mode)
                rotor_only, _ = splat(wheel, item, code, mode, selected=slice(wheel.captured_count, None))
                depth_ref = (item.pose[:3, :3] @ wheel.hub + item.pose[:3, 3])[2]
                depth_delta = (rgb[..., 3]-depth_ref)*1000
                qualified = flags & (alpha > .65)
                row.update(
                    brake_visible_px=int(((layer[..., 2] > .14) & flags).sum()),
                    brake_occluded_px=int(((rotor_only[..., 2] > .35) & (layer[..., 2] < .09) & flags).sum()),
                    depth_mm_q10_q90=torch.quantile(depth_delta[qualified], gpu([.1,.9])).cpu().tolist())
                depth_panel = (depth_delta/240+.5).clamp(0, 1)
                depth_panel = depth_panel[..., None].expand(-1,-1,3) * (item.support > 0)[..., None]
                neutral = model(wheel, item.center, mode, disable_direction=True)
                neutral_rgb, _ = splat(wheel, item, neutral, mode)
                angular_delta = (rgb[..., :3]-neutral_rgb)*255
                row["directional_delta_abs_rgb"] = float(angular_delta[flags].abs().mean())
                name = f"{i:02}-{item.wheel}"
                panel = np.hstack((as_byte(old), changed, as_byte(depth_panel), as_byte(layer)))
                Image.fromarray(panel).save(dest / f"layers-{name}.png")
                np.savez_compressed(dest / f"query-{name}.npz", local=item.unit.cpu().numpy(),
                                    angular=angular_delta.cpu().numpy())
            rows.append(dict(view=i, **row))
        assert np.array_equal(result[~support], base[~support])
        name = f"{i:02}.png"
        Image.fromarray(result).save(dest / name)
        Image.fromarray(support.astype(np.uint8)*255).save(dest / f"mask-{name}")
        rows.append(dict(view=i, changed_pixels=int(np.any(result != base, axis=2).sum()),
                         mask_pixels=int(support.sum()), outside_changed=0, output_sha256=digest(dest/name)))
    return rows


@torch.no_grad()
def capture_depth(wheels, scan_path, points_path):
    """Compare prediction against saved capture depth on historical R43 test cameras."""
    with np.load(points_path) as data:
        ids = data["test"].tolist()
        assert not set(ids).intersection(data["train"].tolist())
        pose, intrinsics, indices = data["pose"], data["K"], data["idx"]
    result = []
    with np.load(scan_path) as data:
        depth = data["z"]
        if not np.array_equal(indices, data["idx"]):
            raise ValueError("Capture depth and reconstructed camera order differ")
        if depth.shape[1:] != (192, 256):
            raise ValueError("Expected 192x256 R43 depth grid")
        for view in ids:
            pose_gpu = gpu(np.linalg.inv(pose[view]))
            k = gpu(intrinsics[view].copy())
            k[:2] *= .4
            for index, wheel in enumerate(wheels):
                item = shot(view, index, pose_gpu, k, wheel, (256, 192), min_px=12)
                if item is None:
                    continue
                measured = crop(gpu(depth[view])/1000, item)
                valid = item.core & (measured > .05) & (measured < 15.)
                predictions = {}
                for mode in ("full", "flat"):
                    rgb, alpha = splat(wheel, item, wheel.prior, mode, depth=True)
                    predictions[mode] = (rgb[..., 3], alpha)
                common = valid & (predictions["full"][1] > .65) & (predictions["flat"][1] > .65)
                row = dict(view=view, wheel=index, valid=int(valid.sum()), common=int(common.sum()))
                for mode, (d, alpha) in predictions.items():
                    error = (d[common]-measured[common]).abs()*1000
                    row[mode] = dict(support=int((valid & (alpha > .65)).sum()),
                                     absolute_mm_q50=float(error.median()) if common.any() else None,
                                     absolute_mm_mean=float(error.mean()) if common.any() else None)
                result.append(row)
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("cameras", "baseline", "observed", "geometry", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--scan", type=Path)
    parser.add_argument("--capture-points", type=Path)
    parser.add_argument("--hold", type=int, choices=(0,*VIEWS), default=0)
    parser.add_argument("--steps", type=int, default=320)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    args = parser.parse_args()
    started = time.monotonic()
    seed()
    args.out.mkdir(parents=True)
    cal = json.loads(args.cameras.read_text())
    baseline_files = {i: args.baseline / f"shared-{i:02}.png" for i in range(1,7)}
    source_files = {i: args.observed / f"{i:02}.png" for i in range(1,7)}
    baseline = {i: load_rgb(file) for i,file in baseline_files.items()}
    source = {i: load_rgb(file, True) for i,file in source_files.items() if i != args.hold}
    wheels = create_wheels(args.geometry, np.asarray(cal["3"]["hubs"]))
    shots = []
    for i in range(1,7):
        camera = cal[str(i)]
        if not np.allclose(camera["hubs"], cal["3"]["hubs"], atol=1e-6):
            raise ValueError("Expected static wheel hubs")
        for j,wheel in enumerate(wheels):
            item = shot(i, j, gpu(camera["world_to_camera"]), gpu(camera["intrinsics"]), wheel)
            if item is not None:
                shots.append(item)
    assert {item.view for item in shots} == set(VIEWS)
    training = [item for item in shots if item.view != args.hold]
    models = {}
    for mode in args.modes:
        models[mode] = fit(wheels, training, source, mode, args.steps)
        print(mode, models[mode][1], flush=True)
    if args.hold:
        source[args.hold] = load_rgb(source_files[args.hold], True)
    report = dict(seed=SEED, steps=args.steps, hold=args.hold, gpu=torch.cuda.get_device_name(),
                  torch=str(torch.__version__), gsplat=gsplat.__version__, numpy=np.__version__,
                  geometry_sha256=digest(args.geometry), camera_sha256=digest(args.cameras),
                  baseline={i:digest(file) for i,file in baseline_files.items()},
                  observed={i:digest(file) for i,file in source_files.items()},
                  wheels=[dict(index=i, gaussians=wheel.captured_count,
                               brake=len(wheel.features)-wheel.captured_count,
                               outward_depth_mm_q05_q95=(torch.quantile(wheel.features[:wheel.captured_count,0],
                                                                        gpu([.05,.95]))*RIM*1000).tolist())
                          for i,wheel in enumerate(wheels)], results={})
    for mode,(model,log) in models.items():
        log["frames"] = display(wheels, shots, baseline, source, model, mode, args.out,
                                diagnostic=(not args.hold and mode == "full"))
        report["results"][mode] = log
    if args.scan and args.capture_points and args.hold == 0:
        report["capture_depth"] = capture_depth(wheels, args.scan, args.capture_points)
        report["capture_scan_sha256"] = digest(args.scan)
        report["capture_points_sha256"] = digest(args.capture_points)
    report["elapsed_s"] = time.monotonic()-started
    (args.out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
