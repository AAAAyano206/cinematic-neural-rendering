"""Analytic shell and cabin proxies in the project's X-right-image/Y-up/Z-forward frame."""

import numpy as np

IOR = 1.52
THICKNESS_M = 0.0045
ABSORPTION_PER_M = np.array([31.0, 22.0, 26.0])


def unit(vector):
    return vector / np.maximum(np.linalg.norm(vector, axis=-1, keepdims=True), 1e-10)


def surface(kind, side, origin, ray):
    """Intersect a proxy tangent plane and approximate its local curvature."""
    planes = {
        "front": ((0, 1.17, .94), (0, .66, .75)),
        "rear": ((0, 1.17, -.91), (0, .71, -.70)),
        "side-front": ((.68 * side, 1.14, .24), (.90 * side, .43, .04)),
        "side-rear": ((.68 * side, 1.14, -.59), (.90 * side, .43, -.07)),
        "hood": ((0, .78, 1.54), (0, .96, .28)),
        "door": ((.89 * side, .69, 0), (.99 * side, .13, 0)),
        "deck": ((0, .87, -1.63), (0, .87, -.49)),
    }
    center, normal = (np.asarray(p, dtype=float) for p in planes[kind])
    cosine = ray @ normal
    depth = ((center - origin) @ normal) / np.minimum(cosine, -.06)
    if np.any(depth <= 0):
        raise ValueError("pane faces away from its camera")
    hit = origin + depth[:, None] * ray
    tangent = hit - center
    bend = np.array([.19, .02, .09])
    if kind in ("side-front", "side-rear", "door"):
        bend = np.array([0, .23, .07])
    adjusted = unit(normal + tangent * bend)
    return hit, adjusted


def mirror(ray, normal):
    cosine = np.clip(-np.sum(ray * normal, axis=-1), .02, 1)
    return unit(ray + 2 * cosine[:, None] * normal), cosine


def window_transport(ray, normal, hit):
    reflected, cos_i = mirror(ray, normal)
    sin_t2 = (1 - cos_i ** 2) / IOR ** 2
    cos_t = np.sqrt(1 - sin_t2)
    r_s = ((cos_i - IOR * cos_t) / (cos_i + IOR * cos_t)) ** 2
    r_p = ((IOR * cos_i - cos_t) / (IOR * cos_i + cos_t)) ** 2
    reflectance = (r_s + r_p) * .5
    refracted = ray / IOR + (cos_i / IOR - cos_t)[:, None] * normal
    travel = THICKNESS_M / cos_t
    exit_point = hit + refracted * travel[:, None]
    tint = np.exp(-travel[:, None] * ABSORPTION_PER_M[None, :])
    # First forward path through a parallel pane. The emergent ray is parallel.
    transmission = (1 - reflectance[:, None]) ** 2 * tint
    return reflected, reflectance, exit_point, transmission


def cabin(origin, ray, steering_side=1):
    """Trace a fixed empty interior. Object IDs track visible geometric parts."""
    depth = np.full(len(ray), np.inf)
    identifiers = np.zeros(len(ray), dtype=np.uint8)
    color = np.broadcast_to([.006, .0075, .009], (len(ray), 3)).copy()

    def ellipsoid(center, radius, base, identifier):
        radius = np.asarray(radius)
        offset = (origin - center) / radius
        direction = ray / radius
        a = np.sum(direction ** 2, axis=1)
        half_b = np.sum(offset * direction, axis=1)
        c = np.sum(offset ** 2, axis=1) - 1
        d = half_b ** 2 - a * c
        t = (-half_b - np.sqrt(np.maximum(d, 0))) / a
        visible = (d >= 0) & (t > .01) & (t < depth)
        hit = origin[visible] + t[visible, None] * ray[visible]
        normal = unit((hit - center) / radius ** 2)
        illumination = .52 + .48 * np.clip(normal @ unit(np.array([.24, .89, .39])), 0, 1)
        color[visible] = np.asarray(base) * illumination[:, None]
        depth[visible] = t[visible]
        identifiers[visible] = identifier

    ellipsoid((0, .77, .88), (.72, .13, .31), [.016, .019, .023], 1)
    ellipsoid((0, .60, -.07), (.15, .18, .71), [.030, .031, .033], 2)
    ellipsoid((0, .72, -1.09), (.66, .17, .22), [.020, .022, .025], 3)
    for side in (-1, 1):
        ellipsoid((side * .40, .77, .12), (.24, .30, .18), [.021, .023, .027], 4)
        ellipsoid((side * .40, 1.09, .045), (.146, .123, .085), [.030, .034, .038], 5)
        ellipsoid((side * .43, .78, -.86), (.25, .28, .14), [.020, .022, .026], 6)
        ellipsoid((side * .43, 1.045, -.92), (.126, .103, .072), [.025, .029, .033], 7)

    # Annular steering rim in front of the driver's seat. A small central hub
    # preserves the opening. Positive X projects to image right in front view.
    center = np.array([steering_side * .40, .90, .58])
    normal = unit(np.array([0, .46, .89]))
    denominator = ray @ normal
    intersection = ((center - origin) @ normal) / np.where(
        np.abs(denominator) > 1e-5, denominator, np.inf)
    local = origin + intersection[:, None] * ray - center
    radius = np.linalg.norm(local, axis=1)
    rim = (radius >= .139) & (radius <= .163)
    spoke = (np.abs(local[:, 0]) < .018) & (local[:, 1] < 0) & (radius < .142)
    visible = (intersection > .01) & (intersection < depth) & (rim | spoke | (radius < .046))
    identifiers[visible] = 8
    depth[visible] = intersection[visible]
    color[visible] = np.array([.008, .009, .011])
    return color, identifiers, depth
