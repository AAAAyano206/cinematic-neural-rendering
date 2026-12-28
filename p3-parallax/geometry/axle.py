"""P3 near-side tire ray casting, using the renderer's PyTorch device."""

import math

import numpy as np
import torch


RADIUS = .3392  # Free radius, metres.
STIFFNESS = 245_000.0  # N/m, shared with the far wheels.
HALF_WIDTH = .126
TREAD_HALF_WIDTH = .078
SHOULDER_CURVATURE = (RADIUS**2 - .302**2) / (HALF_WIDTH - TREAD_HALF_WIDTH)**2
TEXTURE_RADIUS = .335  # Legacy photographed wheel samples span 87.3 px at this radius.
SOURCE_HUBS = ((249.0, 310.0), (989.0, 309.0))


def _divide_by_ray(direction):
    return torch.where(direction.abs() > 1e-8, direction, 1e-8)


def _interval(origin, ray, lateral_range, curvature, offset):
    """Intersect one axially bounded quadratic segment of the tire profile."""
    a, u, v = origin
    da, du, dv = ray
    qa = du.square() + dv.square() + curvature * da.square()
    qb = u * du + v * dv + curvature * (a - offset) * da
    qc = u.square() + v.square() + curvature * (a - offset).square() - RADIUS**2
    discriminant = qb.square() - qa * qc
    root = discriminant.clamp_min(0).sqrt()
    denom = qa.clamp_min(1e-12)
    radial_enter, radial_exit = (-qb - root) / denom, (-qb + root) / denom
    parallel = qa < 1e-12
    radial_enter = torch.where(parallel, -torch.inf, radial_enter)
    radial_exit = torch.where(parallel, torch.inf, radial_exit)

    lo, hi = lateral_range
    da_safe = _divide_by_ray(da)
    edge0, edge1 = (lo - a) / da_safe, (hi - a) / da_safe
    enter = torch.maximum(radial_enter, torch.minimum(edge0, edge1))
    leave = torch.minimum(radial_exit, torch.maximum(edge0, edge1))
    in_slab = (da.abs() > 1e-8) | ((a >= lo) & (a <= hi))
    hit = (leave > enter) & in_slab & (discriminant >= 0) & (~parallel | (qc <= 0))
    return torch.where(hit, enter, torch.inf), torch.where(hit, leave, -torch.inf)


def _tire_interval(origin, ray):
    """The tread cylinder and two elliptic shoulders share tangent seams."""
    near, far = _interval(origin, ray, (-TREAD_HALF_WIDTH, TREAD_HALF_WIDTH), 0., 0.)
    for side in (-1, 1):
        bounds = sorted((side * TREAD_HALF_WIDTH, side * HALF_WIDTH))
        enter, leave = _interval(origin, ray, bounds, SHOULDER_CURVATURE, side * TREAD_HALF_WIDTH)
        near, far = torch.minimum(near, enter), torch.maximum(far, leave)
    return near, far


def _arch_depth(origin, rays, p, view):
    """Match the flank and end-cap charts in the moving body frame."""
    pitch, roll = p['pitch'], p['roll']
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)
    x, y, z = origin
    dx, dy, dz = rays
    # Invert the renderer's rotation about the 0.48 m chassis pivot.
    sprung_y = .48 + p.get('heave', 0.)
    flank_x = cr * x + sr * (y - sprung_y)
    flank_dx = cr * dx + sr * dy
    depth = (.885 - flank_x) / flank_dx.clamp_max(-.06)
    if view != 3:
        sign = 1 if view == 2 else -1
        end_z = sp * (-sr * x + cr * (y - sprung_y)) + cp * z
        end_dz = sp * (-sr * dx + cr * dy) + cp * dz
        depth = torch.maximum(depth, (2.24 - sign * end_z) / (sign * end_dz).clamp_max(-.08))
    return depth


def _wheel(m, frame, P, j, p, omega, occlude):
    steer = p['steer'] if j == 0 else 0.
    angle = math.atan2(math.sin(steer), math.cos(steer) - .86 / 2.8 * math.sin(steer))
    c, s = math.cos(angle), math.sin(angle)
    axle = np.array([c, 0., -s])
    across = np.array([-s, 0., -c])
    down = np.array([0., -1., 0.])
    load = p['loads'][2 * j]
    deflection = min(.06, max(0., load / STIFFNESS))
    center = np.array([.7395, RADIUS - deflection, 1.4 - 2.8 * j])
    face_center = center + HALF_WIDTH * axle

    anchor = P[:, :3] @ face_center + P[:, 3]
    depth0 = anchor[2]
    hub = anchor[:2] / depth0
    linear = P[:, :3] @ np.column_stack((across, down))
    axes = (linear[:2] - hub[:, None] * linear[2]) * (TEXTURE_RADIUS / depth0)
    foot = m.xy(P, [center[0], 0., center[2]]).tolist()
    phase = p['phases'][j]
    aperture = min(m.exposure * omega, .118) if m.exposure < .003 else m.exposure * omega
    result = dict(hub=hub.tolist(), axes=axes.tolist(), phase=phase, aperture=aperture,
                  steer=angle, foot=foot)

    corners = [center + a * axle + u * across + v * down
               for a in (-HALF_WIDTH, HALF_WIDTH)
               for u in (-RADIUS, RADIUS) for v in (-RADIUS, RADIUS)]
    bounds = m.xy(P, corners)
    lo = np.maximum(np.floor(bounds.min(0)).astype(int) - 3, 0)
    hi = np.minimum(np.ceil(bounds.max(0)).astype(int) + 4, [frame.shape[-1], frame.shape[-2]])
    if np.any(hi <= lo):
        return result

    ix, iy = lo
    ex, ey = hi
    block = np.s_[iy:ey, ix:ex]
    x, y = m.x[block], m.y[block]
    inverse = np.linalg.inv(P[:, :3])
    eye = -inverse @ P[:, 3]
    rays = tuple(a * x + b * y + c for a, b, c in inverse.tolist())
    dx, dy, dz = rays
    ray = (c * dx - s * dz, -s * dx - c * dz, -dy)
    root = (eye - center) @ np.column_stack((axle, across, down))
    origin = tuple(a + depth0 * d for a, d in zip(root, ray))
    near, far = _tire_interval(origin, ray)
    # Clip the volume at the road; the loaded hub stays above y=0.
    road = -eye[1] / _divide_by_ray(dy) - depth0
    near = torch.maximum(near, torch.where(dy > 1e-8, road, -torch.inf))
    far = torch.minimum(far, torch.where(dy < -1e-8, road, torch.inf))
    near = near.clamp_min(1e-4 - depth0)
    hit = far > near
    delta = torch.where(hit, near, 0.)
    depth = depth0 + delta
    a, u, v = (o + delta * d for o, d in zip(origin, ray))
    alpha = m.sat(torch.where(hit, far - delta, 0.) * 150.)

    rho = torch.sqrt(u.square() + v.square() + 1e-8)
    vertical = eye[1] + depth * dy
    # Finite-width tread and shoulder normal from the profile gradient.
    shoulder = (a.abs() - TREAD_HALF_WIDTH).clamp_min(0.)
    axial_normal = SHOULDER_CURVATURE * shoulder * a.sign()
    normal_length = torch.sqrt(axial_normal.square() + rho.square())
    normal_light = (.25 * axial_normal + .27 * u - .79 * v) / normal_length
    tread_v = a / HALF_WIDTH
    tread_u = torch.atan2(v, u) + phase
    grooves = torch.exp(-((tread_v.abs() - .41) / .048).square())
    grooves += .65 * torch.exp(-(tread_v / .042).square())
    cuts = torch.exp(-(torch.sin(39 * tread_u + 4 * tread_v.abs()) / .24).square())
    tread = (23.5 + 7.5 * normal_light - 5.0 * grooves - 2.8 * cuts)
    tread *= (.68 + .32 * m.smooth(vertical / .123)) * (1 + .08 * math.sin(p['X'] * .25))

    # The cap provides the 3-D hub surface. The depth ratio compensates for
    # perspective in its R115 texture so measure.py's affine polar rings agree.
    relief = depth0 / depth
    polar_u = (u * relief / TEXTURE_RADIUS).clamp(-1.2, 1.2)
    polar_v = (v * relief / TEXTURE_RADIUS).clamp(-1.2, 1.2)
    n = 11
    sample_angles = phase + (torch.arange(n, device=x.device, dtype=x.dtype)[:, None, None] - 5) * aperture / n
    ca, sa = sample_angles.cos(), sample_angles.sin()
    sx, sy = SOURCE_HUBS[j]
    px, py = polar_u * 87.3, polar_v * 87.3
    width = x.shape[1]
    spun = m.tex(m.source, sx + (ca * px - sa * py).reshape(-1, width),
                 sy + (sa * px + ca * py).reshape(-1, width))
    spun = spun.reshape(3, n, *x.shape).mean(1)
    still = m.tex(m.source, sx + px, sy + py)
    sidewall = .43 * still + .57 * spun
    sidewall = sidewall + (18. - sidewall) * m.smooth((rho - .278) / .029)
    sidewall *= (.66 + .34 * m.smooth(vertical / .12)) * (1 - .28 * m.smooth((-polar_v - .51) * 2.5))
    rim = spun * (1 + .066 * math.cos(p['X'] * .36 + j))
    rim_weight = 1 - m.smooth((rho - .263) / .02)
    face = torch.lerp(sidewall, rim, rim_weight)
    # Blend the last millimetres of the shoulder into the cap's rubber lip.
    cap = m.smooth((a - HALF_WIDTH + .005) / .0048)
    color = torch.lerp(tread.expand_as(face), face, cap)

    arch = _arch_depth(eye, rays, p, m.view)
    behind_lip = m.smooth((depth - arch + .016) / .036)
    upper = m.smooth((.54 - polar_v) * 3)
    alpha *= 1 - occlude[block] * behind_lip * upper
    roi = frame[:, iy:ey, ix:ex]
    roi.copy_(torch.lerp(roi, color, alpha))
    return result


def install(m):
    """Replace m.wheel in place while keeping the existing render and wheel API."""
    def wheel(frame, P, j, p, omega, occlude):
        return _wheel(m, frame, P, j, p, omega, occlude)

    m.wheel = wheel
