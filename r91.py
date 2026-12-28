"""R91 fixed-shell directional appearance fitting, independent of the rasterizer."""

import cv2 as cv
import numpy as np
from scipy.spatial import cKDTree
import torch as t
from torch.nn import functional as F

SEED = 91741
PICK = 8192
LOBE_COUNT = 48
LUMA = (0.2126, 0.7152, 0.0722)


def tensor(values, like):
    return t.as_tensor(values, dtype=t.float32, device=like.device)


def unit(values):
    return F.normalize(values, dim=-1)



def luminance(x):
    return x @ tensor(LUMA, x)


def rgb_quantile(values, valid, level):
    """Rank RGB triplets by luminance so dark samples retain their hue."""
    candidate = luminance(values).masked_fill(~valid, t.inf)
    k = ((valid.sum(1) - 1).clamp_min(0) * level).long()
    index = candidate.argsort(1).gather(1, k[:, None])
    return values[t.arange(len(values), device=values.device), index[:, 0]]


def lobes(like):
    k = tensor(np.arange(LOBE_COUNT), like)
    y = 1 - 2 * (k + 0.5) / len(k)
    phase = k * (np.pi * (3 - np.sqrt(5)))
    radius = (1 - y.square()).sqrt()
    return t.stack((radius * phase.cos(), y, radius * phase.sin()), dim=-1)


def reflect(normal, view, material):
    nv = (normal * view).sum(-1, keepdim=True)
    ray = 2 * nv * normal - view
    grazing = (1 - nv.abs().clamp(0, 1)).pow(5)
    # Schlick shape with a cap for noisy surface normals at grazing angles.
    fresnel = (0.16 + 0.84 * grazing).clamp(max=0.6)
    bandwidth = t.where(material == 2, 12., 8.)
    return ray, fresnel, bandwidth


def response(ray, bandwidth, centres):
    return ((ray @ centres.T - 1) * bandwidth[:, None]).softmax(-1)


class Optics:
    def __init__(self, point, normal, paint_glass, obs, valid, direction):
        self.point, self.normal, self.part = point, normal, paint_glass
        self.centres = lobes(point)
        self.low = rgb_quantile(obs, valid, .2)
        self.body = self.low * .78
        self.direction = direction
        self.obs = obs
        self.valid = valid
        self.coef = t.nn.Parameter(point.new_full((LOBE_COUNT, 3), -3.6))
        self.trace = []

    def fit(self, steps=520, batch_size=PICK, seed=SEED):
        body = t.nn.Parameter(self.body.clone())
        opt = t.optim.Adam([{"params": [body], "lr": .002},
                            {"params": [self.coef], "lr": .045}])
        i, k = t.where(self.valid)
        rng = t.Generator(device=i.device).manual_seed(seed)
        for step in range(steps):
            batch = t.randint(len(i), (batch_size,), device=i.device, generator=rng)
            row, slot = i[batch], k[batch]
            pred = body[row].clamp_min(0) + self.components(row, self.direction[row, slot])[0]
            residual = pred - self.obs[row, slot]
            photo = (residual.square() + .0003).sqrt().mean()
            stain = (body[row] - self.low[row]).clamp_min(0).abs().mean()
            loss = photo + .60 * stain + .07 * self.coef.sigmoid().mean()
            if step == 359:
                for group in opt.param_groups:
                    group["lr"] *= .4
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if step % 100 == 0 or step == steps - 1:
                self.trace.append([step + 1, float(photo.detach()), float(stain.detach())])
        self.body = body.detach().clamp(0, 1)

    def components(self, local, direction):
        ray, fr, bandwidth = reflect(self.normal[local], direction, self.part[local])
        matrix = response(ray, bandwidth, self.centres)
        spec = (matrix @ self.coef.sigmoid()) * fr
        return spec, ray, fr


class SpatialOptics(Optics):
    """Joint material class estimate with surface-coherent RGB and normals."""
    def __init__(self, point, normal, part, obs, valid, direction, shell, shell_normal, shell_part, fit_ids):
        super().__init__(point, normal, part, obs, valid, direction)
        self.shell_part, self.fit_ids = shell_part, fit_ids
        self.edge, self.weight, self.mean_normal = self.neighbours(shell, shell_normal, shell_part)
        self.anchor = self.transfer(self.low)
        self.anchor = self.anchor[self.fit_ids]
        self.normal = self.mean_normal[self.fit_ids]

    def neighbours(self, xyz, normal, material):
        whole = len(xyz)
        midpoint = tensor([0, .65, 0], xyz)
        to_outside = xyz - midpoint
        normal = t.where((normal * to_outside).sum(-1, keepdim=True) < 0, -normal, normal)
        measured = t.where((self.normal * (self.point-midpoint)).sum(-1, keepdim=True) < 0,
                           -self.normal, self.normal)
        # The same neighbourhood extends to unobserved paint/glass only.
        indices = t.zeros((whole, 24), dtype=t.long, device=xyz.device)
        weights = t.zeros((whole, 24), device=xyz.device)
        mean_normal = normal.clone()
        for tag in (1, 2):
            source = t.where(self.part == tag)[0]
            target = t.where(material == tag)[0]
            if not len(target):
                continue
            if not len(source):
                raise ValueError(f"Material {tag} has no fitted observations")
            points = self.point[source].cpu().numpy()
            tree = cKDTree(points)
            for bunch in target.split(8192):
                distance, nearest = tree.query(xyz[bunch].cpu().numpy(), k=list(range(1, min(24, len(source)) + 1)), workers=3)
                nbr = source[t.as_tensor(nearest, device=xyz.device)]
                axis = measured[nbr]
                dot = (axis * normal[bunch, None]).sum(-1, keepdim=True)
                aligned = t.where(dot < 0, -axis, axis)
                kernel = (((tensor(distance, xyz) - tensor(distance[:, :1], xyz))) / .035).square()
                kernel = (-kernel).exp() * (.15 + .85*dot[..., 0].square())
                weights[bunch, :len(nearest[0])] = kernel / kernel.sum(-1, keepdim=True).clamp_min(1e-6)
                indices[bunch, :len(nearest[0])] = nbr
                mean_normal[bunch] = unit((weights[bunch, :len(nearest[0]), None] * aligned).sum(1) + .15*normal[bunch])
        return indices, weights, mean_normal

    def transfer(self, values):
        out = []
        for index, weight in zip(self.edge.split(16384), self.weight.split(16384)):
            out.append((values[index] * weight[..., None]).sum(1))
        return t.cat(out, 0)

    def fit(self, steps=520, batch_size=PICK, seed=SEED):
        # A shared directional field fits against the local-body anchor.
        # Restrict learnable per-point residuals so a few bright observations
        # cannot be retained as body colour. The colour ceiling is global
        # within each optical material, and comes from training views.
        cap = t.zeros_like(self.anchor)
        for tag in (1, 2):
            use = self.part == tag
            if not use.any():
                continue
            cap[use] = t.quantile(self.anchor[use], .70 if tag == 1 else .55, dim=0)
        self.anchor = t.minimum(self.anchor, cap) * .9
        body = t.nn.Parameter(self.anchor.clone())
        opt = t.optim.Adam([{"params": [body], "lr": .0015},
                            {"params": [self.coef], "lr": .035}])
        i, k = t.where(self.valid)
        rng = t.Generator(device=i.device).manual_seed(seed)
        for step in range(steps):
            batch = t.randint(len(i), (batch_size,), device=i.device, generator=rng)
            row, slot = i[batch], k[batch]
            spec = self.components(row, self.direction[row, slot])[0]
            value = body[row].clamp_min(0)
            residual = value + spec - self.obs[row, slot]
            photo = (residual.square() + .0003).sqrt().mean()
            stain = (value - self.anchor[row]).abs().mean()
            loss = photo + .74*stain + .055*self.coef.sigmoid().mean()
            if step == 359:
                for group in opt.param_groups:
                    group["lr"] *= .4
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if step % 100 == 0 or step == steps - 1:
                self.trace.append([step + 1, float(photo.detach()), float(stain.detach())])
        self.body = self.transfer(body.detach().clamp_min(0))
        parts = self.shell_part
        for tag in (1, 2):
            use = parts == tag
            if not use.any():
                continue
            # Reduce variation within a panel while preserving its shape
            # through spatial smoothness and the directional normal response.
            center = t.quantile(self.body[use], .45, dim=0)
            retain = .53 if tag == 1 else .42
            self.body[use] = center + retain*(self.body[use] - center)

    def view_terms(self, sight, indices):
        normal = self.mean_normal[indices]
        material = self.shell_part[indices]
        ray, fr, width = reflect(normal, sight, material)
        spec = (response(ray, width, self.centres) @ self.coef.sigmoid()) * fr
        return self.body[indices], spec, ray, fr, normal


def target_glow(env, ray, normal, fr, exposure):
    # Low-pass both environments before sampling a noisy measured normal.
    # Paint and glass use the same measured scene probe. Both transforms in
    # the rotation control preserve the map and its total incident energy.
    blurred = cv.GaussianBlur(env, (0, 0), 4.)
    center = incident(blurred, ray)
    spread = incident(blurred, unit(ray + .30*normal))
    value = (.65*center + .35*spread) * exposure
    # Compression preserves direction while limiting isolated HDR-like peaks
    # in the uncalibrated multi-view RGB map.
    return fr * value / (1 + value/.36)


def bounded_material(base, fitted, weight):
    """Retain a coarse source texture when the optical fit is uncertain."""
    bound = .010 + .33*base
    return base + weight * bound * t.tanh((fitted - base) / bound)


def sky_average(env):
    weights = np.sin(np.pi * (np.arange(len(env)) + .5) / len(env))
    return np.average((env ** 2.2).mean((1, 2)), weights=weights)


def incident(env, rays):
    """Sample an RGB equirectangular probe in the original R91 convention."""
    field = cv.GaussianBlur(env ** 2.2, (0, 0), 1.25)
    image = tensor(field, rays).permute(2, 0, 1)[None]
    longitude = t.atan2(rays[:, 0], rays[:, 2]) / np.pi
    latitude = 2 * t.asin(rays[:, 1].clamp(-1, 1)) / np.pi
    grid = t.stack((longitude, latitude), dim=-1)
    return F.grid_sample(image, grid[None, None], padding_mode="border",
                         align_corners=False)[0, :, 0, :].T


def paint_reliability(normals, fitted_normals, counts, material):
    agreement = (normals * fitted_normals).sum(-1).abs()
    geometry = ((agreement - .60) / .35).clamp(0, 1)
    coverage = ((counts.float() - 5) / 9).clamp(0, 1)
    return (.62 * geometry * coverage * (material == 1))[:, None]


def reflection_delta(base, glow, fr, exposure, weight):
    neutral = .18 * exposure * fr
    bound = .007 + .19 * base
    return weight * bound * t.tanh((glow - neutral) / bound)


@t.no_grad()
def compare_rotation(model, ids, view, env, world_to_probe, base=None, weight=None):
    """Hold point identity/view fixed and rotate only incident light by 180°."""
    if isinstance(model, SpatialOptics):
        body, _, rays, fr, normal = model.view_terms(view, ids)
    else:
        _, rays, fr = model.components(ids, view)
        normal = model.normal[ids]
        body = model.body[ids]
    flip = tensor([-1, 1, -1], rays)
    # Identical map, integrated intensity and camera across the two controls.
    exposure = model.coef.sigmoid().mean().item() / max(1e-5, sky_average(env))

    fields = []
    for axes in (tensor([1, 1, 1], rays), flip):
        around = (rays * axes) @ world_to_probe.T
        if isinstance(model, SpatialOptics):
            rotated_normal = (normal * axes) @ world_to_probe.T
            glow = target_glow(env, around, rotated_normal, fr, exposure)
        else:
            glow = fr * exposure * incident(env, around)
        fields.append(glow if base is None else reflection_delta(base, glow, fr, exposure, weight))
    body = body if base is None else base
    return body, (body + fields[0]).clamp(0, 1), (body + fields[1]).clamp(0, 1)
