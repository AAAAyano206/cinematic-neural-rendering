"""A fixed-shell, factorized neural shader for source-only inverse rendering."""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


def direction_encoding(ray):
    x, y, z = ray.unbind(-1)
    return torch.stack((x, y, z, x*y, x*z, y*z, x*x-y*y, 3*z*z-1), -1)


def occlusion_confidence(depth_error, normal, sight):
    """Prefer observations with consistent visible surface depth and incidence."""
    incidence = (normal * sight).sum(-1).abs().clamp(0, 1)
    depth = torch.exp(-0.5 * (depth_error / 0.018).square())
    return depth * (0.30 + 0.70 * incidence)


@dataclass
class SurfaceTerms:
    body: torch.Tensor
    ray: torch.Tensor
    width: torch.Tensor
    gain: torch.Tensor


class NeuralShader(nn.Module):
    """Encode surface geometry separately from incident light direction."""

    def __init__(self):
        super().__init__()
        self.register_buffer("frequencies", torch.tensor([2., 4., 8., 16.]))
        self.surface = nn.Sequential(nn.Linear(32, 64), nn.SiLU(),
                                     nn.Linear(64, 48), nn.SiLU(), nn.Linear(48, 5))
        self.environment = nn.Sequential(nn.Linear(8, 48), nn.SiLU(),
                                         nn.Linear(48, 48), nn.SiLU(), nn.Linear(48, 3))
        nn.init.zeros_(self.surface[-1].weight)
        nn.init.zeros_(self.surface[-1].bias)
        nn.init.normal_(self.environment[-1].weight, std=.02)
        nn.init.constant_(self.environment[-1].bias, -2.7)

    def surface_parameters(self, position, normal, part, anchor):
        scaled = position / 2
        phase = (scaled[..., None] * self.frequencies * torch.pi).flatten(-2)
        inputs = torch.cat((scaled, phase.sin(), phase.cos(), normal,
                            (part == 1)[:, None], (part == 2)[:, None]), -1)
        raw = self.surface(inputs)
        body = (torch.logit(anchor.clamp(.001, .98)) + 1.25*raw[:, :3].tanh()).sigmoid()
        width = .045 + .35*raw[:, 3:4].sigmoid()
        reflectance = .10 + .50*raw[:, 4:5].sigmoid()
        return body, width, reflectance

    def terms(self, position, normal, part, anchor, sight):
        body, width, reflectance = self.surface_parameters(position, normal, part, anchor)
        nv = (normal * sight).sum(-1, keepdim=True)
        ray = F.normalize(2 * nv * normal - sight)
        fresnel = ((1-nv.abs().clamp(0, 1)).pow(5) + reflectance).clamp(max=.72)
        return SurfaceTerms(body, ray, width, fresnel)

    @staticmethod
    def incident_rays(ray, width):
        """Sample a five-point, normalized angular footprint."""
        pole = torch.zeros_like(ray)
        pole[:, 1] = 1
        polar = ray[:, 1].abs() > .85
        pole[polar] = pole.new_tensor([1., 0., 0.])
        tangent = F.normalize(torch.cross(pole, ray, dim=-1))
        bitangent = torch.cross(ray, tangent, dim=-1)
        offsets = torch.stack((torch.zeros_like(ray), tangent, -tangent,
                               bitangent, -bitangent), dim=1)
        return F.normalize(ray[:, None] + width[:, None] * offsets, dim=-1)

    @staticmethod
    def integrate(samples):
        return .40*samples[:, 0] + .15*samples[:, 1:].sum(dim=1)

    def environment_rgb(self, ray):
        return F.softplus(self.environment(direction_encoding(ray)))

    def source_specular(self, terms):
        rays = self.incident_rays(terms.ray, terms.width)
        return terms.gain * self.integrate(self.environment_rgb(rays))

    def forward(self, position, normal, part, anchor, sight):
        terms = self.terms(position, normal, part, anchor, sight)
        specular = self.source_specular(terms)
        return terms.body + specular, terms.body, specular


def fit_shader(position, normal, part, observation, valid, direction, depth_error,
               *, use_confidence=True, steps=520, batch_size=8192, seed=91741):
    """Fit only valid source rays and return model, point anchors and diagnostics."""
    counts = valid.sum(dim=1)
    if not bool((counts >= 1).all()) or not len(counts):
        raise ValueError("Every supplied point must have a valid source observation")
    luminance = observation @ observation.new_tensor([.2126, .7152, .0722])
    order = luminance.masked_fill(~valid, torch.inf).argsort(dim=1)
    rows = torch.arange(len(counts), device=position.device)
    dark_slot = order[rows, ((counts-1)*.20).long()]
    anchor = (observation[rows, dark_slot] * .82).clamp(.001, .98)
    torch.manual_seed(seed)
    model = NeuralShader().to(position.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=1e-4)
    point_indices, slots = torch.where(valid)
    errors = depth_error[point_indices, slots]
    weights = occlusion_confidence(errors, normal[point_indices], direction[point_indices, slots])
    if not use_confidence:
        weights = torch.ones_like(weights)
    rng = torch.Generator(device=position.device).manual_seed(seed)
    history = []
    for step in range(steps):
        if step == (steps * 7) // 10:
            optimizer.param_groups[0]["lr"] *= .35
        batch = torch.randint(len(point_indices), (batch_size,), generator=rng, device=position.device)
        row, slot, weight = point_indices[batch], slots[batch], weights[batch]
        prediction, body, specular = model(position[row], normal[row], part[row], anchor[row], direction[row, slot])
        error = (prediction - observation[row, slot]).square().add(.0001).sqrt().mean(-1)
        photo = (error * weight).sum() / weight.sum().clamp_min(1e-6)
        loss = photo + .16*(body - anchor[row]).abs().mean() + .02*specular.mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 100 == 0 or step == steps - 1:
            history.append({"step": step + 1, "weighted_loss": float(photo.detach()),
                            "unweighted_error": float(error.detach().mean())})
    diagnostics = {"trace": history, "confidence_mean": float(weights.mean()),
                   "observations": len(point_indices),
                   "parameters": sum(param.numel() for param in model.parameters())}
    return model.eval(), anchor, diagnostics
