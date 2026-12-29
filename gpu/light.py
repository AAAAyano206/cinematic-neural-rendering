"""Author small underfloor pressings and bake geometry-derived local occlusion."""

from __future__ import annotations

import numpy as np

_PITCH = 0.018
_GRID = 0.025
_KEY = np.array([0.29, -0.38, -0.88])
_KEY /= np.linalg.norm(_KEY)
_FLOOR_X = 1.02
_FLOOR_Y = 0.68


def _floor_level(points: np.ndarray) -> float | None:
    """Register the added sheet metal to the actual central floor pressing."""
    central = (np.abs(points[:, 0]) < 0.24) & (np.abs(points[:, 1]) > 0.065)
    central &= np.abs(points[:, 1]) < 0.115
    levels = []
    for side in (-1, 1):
        z = points[central & (side * points[:, 1] > 0), 2]
        if len(z) < 20:
            return None
        bins, counts = np.unique(np.rint(z / 0.002), return_counts=True)
        peak = bins[np.argmax(counts)] * 0.002
        levels.append(float(np.median(z[np.abs(z - peak) <= 0.003])))
    if abs(levels[0] - levels[1]) > 0.018 or not -0.34 < np.mean(levels) < -0.23:
        return None
    return float(np.mean(levels))


def _quad(corners: np.ndarray, rgb: np.ndarray) -> np.ndarray:
    """Sample a panel face at midcells, retaining shading on its formed flanks."""
    a, b, c, d = corners
    u_count = max(1, int(np.ceil(max(np.linalg.norm(b-a), np.linalg.norm(c-d)) / _PITCH)))
    v_count = max(1, int(np.ceil(max(np.linalg.norm(d-a), np.linalg.norm(c-b)) / _PITCH)))
    u, v = np.meshgrid((np.arange(u_count)+0.5)/u_count,
                       (np.arange(v_count)+0.5)/v_count, indexing="ij")
    u, v = u.ravel()[:, None], v.ravel()[:, None]
    points = (a*(1-u)+b*u)*(1-v)+(d*(1-u)+c*u)*v
    normal = np.cross((b+c)-(a+d), (d+c)-(a+b))
    normal /= np.linalg.norm(normal)
    # The parts are baked in body space. The zero-order colour is independent
    # of camera. World-light and reflections remain the renderer's responsibility.
    lit = 0.75 + 0.23 * max(0.0, float(normal @ _KEY))
    return np.column_stack((points, np.broadcast_to(rgb*lit, (len(points), 3))))


def _metal() -> np.ndarray:
    """Two tapered hat-section ribs and four formed attachments to side covers."""
    rows = []
    # X, Y, relative half-width taper, relative pressing depth.
    # The shorter right-hand rib leaves a bay for the existing exhaust bend.
    paths = (
        [(-0.82, 0.255, .55, .35), (-0.65, 0.247, 1., 1.),
         (0.34, 0.250, 1., 1.), (0.60, 0.253, .86, .85), (0.77, 0.27, .50, .32)],
        [(-0.72, -0.291, .55, .35), (-0.53, -0.303, 1., 1.),
         (0.16, -0.317, 1., 1.), (0.34, -0.330, .79, .72), (0.43, -0.342, .46, .30)],
    )
    # Ascending Y from the first welded flange to the opposite flange.
    cross = np.array([[-.060, .003], [-.045, .001], [-.030, -.044],
                      [.026, -.044], [.046, .001], [.060, .003]])
    rail_rgb = np.array([68., 65., 61.])
    for path in paths:
        stations = [np.column_stack((np.full(len(cross), x), y+width*cross[:, 0],
                                     depth*cross[:, 1])) for x, y, width, depth in path]
        for front, back in zip(stations[:-1], stations[1:]):
            for i in range(len(cross)-1):
                corners = np.stack((front[i], front[i+1], back[i+1], back[i]))
                rows.append(_quad(corners, rail_rgb))

    for x, inner, outer in ((-.59, .266, .505), (.44, .265, .493),
                            (-.47, -.319, -.484), (.19, -.327, -.495)):
        # The diagonally swept shoe bridges each rib to an existing side cover.
        # Each station spans across the two return flanks of the pressed part.
        offsets = np.array([-.069, -.043, .032, .055])
        elevations = np.array([.000, -.021, -.021, .000])
        stations = [np.column_stack((x+s*0.090+offsets*(1-.24*s),
                                     np.full(4, inner+s*(outer-inner)),
                                     z+elevations)) for s, z in ((0., -.043), (.58, -.050), (1., -.034))]
        bracket_rgb = np.array([62., 60., 57.])
        for low, high in zip(stations[:-1], stations[1:]):
            for i in range(3):
                corners = np.stack((low[i], low[i+1], high[i+1], high[i]))
                if outer > inner:
                    corners = corners[::-1]
                rows.append(_quad(corners, bracket_rgb))
    return np.vstack(rows)


def _occlusion(points: np.ndarray, changed: np.ndarray) -> np.ndarray:
    """Approximate hemispherical self-occlusion from the sampled lower geometry.

    Bin the actual underside and new relief into a body-space height field.
    Around each receiving point, integrate the highest horizon in eight azimuths.
    The lower (outward) surface is used because the viewed faces point toward -Z.
    """
    reach = 8*_GRID
    edge = np.array([_FLOOR_X, _FLOOR_Y]) + reach
    bounds = np.all(np.abs(points[:, :2]) <= edge, axis=1)
    shape = tuple(np.ceil(2*edge/_GRID).astype(int) + 1)
    height = np.full(shape, -np.inf)
    cells = np.floor((points[bounds, :2] + edge) / _GRID).astype(np.int32)
    np.maximum.at(height, tuple(cells.T), -points[bounds, 2])
    xy = np.floor((points[changed, :2] + edge) / _GRID).astype(np.int32)
    surface = -points[changed, 2]
    total = np.zeros(len(surface))
    for dx, dy in ((1,0), (1,1), (0,1), (-1,1), (-1,0), (-1,-1), (0,-1), (1,-1)):
        horizon = np.zeros(len(surface))
        for radius in (1, 2, 4, 6):
            blocker = height[xy[:, 0]+radius*dx, xy[:, 1]+radius*dy]
            distance = radius*_GRID*np.hypot(dx, dy)
            slope = np.maximum(0, blocker-surface-0.004) / distance
            horizon = np.maximum(horizon, slope)
        total += horizon / np.hypot(1.0, horizon)
    # Retain a diffuse ambient floor. Darkening is localized by the actual
    # direction and height of occluders rather than a painted seam.
    return 1.0 - 0.48 * total/8.0


def enhance(fixed: np.ndarray) -> np.ndarray:
    """Return augmented (N+k, 6) XYZ/RGB from the legacy BA46 underbody.

    Input XYZ is meters, X forward/Y left/Z up, with origin at the center of
    mass. Input and output RGB are [0, 255]. Original points retain their row
    order and XYZ. Call on `chassis()[:-4*2*1440]` before allocating splat sizes
    and opacities. Wheel, outer scan and tire arrays are separate inputs.
    """
    source = np.asarray(fixed)
    if source.ndim != 2 or source.shape[1] != 6 or not np.issubdtype(source.dtype, np.floating):
        raise ValueError("fixed must be a floating NumPy array with shape (N, 6)")
    if not np.isfinite(source).all() or np.any((source[:, 3:] < 0) | (source[:, 3:] > 255)):
        raise ValueError("fixed must have finite XYZ and RGB in [0, 255]")
    level = _floor_level(source)
    if level is None:
        return source.copy()
    additions = _metal()
    additions[:, 2] += level
    output = np.vstack((source, additions.astype(source.dtype, copy=False)))
    footprint = (np.abs(output[:, 0]) <= _FLOOR_X) & (np.abs(output[:, 1]) <= _FLOOR_Y)
    output[footprint, 3:] *= _occlusion(output[:, :3].astype(np.float64), footprint)[:, None]
    return output
