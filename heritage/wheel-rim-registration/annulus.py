"""Constrained image-side rim bundle; no hub or spoke labels enter registration."""
import argparse
import json
import time
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.optimize import minimize

from register import CENTERS, RADIUS, load_marks, project, sha256

ANGLES = np.arange(160) * (2 * np.pi / 160)


def sample(image, xy):
    xy = np.array(xy, np.float32)
    shape = xy.shape[:-1]
    if xy.ndim == 2:
        xy = xy[None]
    values = cv.remap(image, xy[..., 0].copy(), xy[..., 1].copy(), cv.INTER_LINEAR)
    return values.reshape(shape + image.shape[2:])


def ellipse_geometry(camera, intr, center):
    offsets = RADIUS * np.stack([np.zeros_like(ANGLES), np.cos(ANGLES), np.sin(ANGLES)], 1)
    hub = project(intr, camera, center)[0]
    ring = project(intr, camera, center + offsets)[0] - hub
    tangent = np.roll(ring, -1, axis=0) - np.roll(ring, 1, axis=0)
    perp = tangent[:, ::-1] * [-1, 1]
    perp /= np.linalg.norm(perp, axis=1, keepdims=True)
    perp *= np.sign(np.sum(ring * perp, axis=1, keepdims=True))
    singular = np.linalg.svd(ring, compute_uv=False)
    return hub, ring, perp, float(singular[1] / singular[0])


def fit_rim(gray, k, pose, center, view_mask):
    hub, ring, normal, foreshortening = ellipse_geometry(pose, k, center)
    roi_radius = np.linalg.norm(ring, axis=1).max()
    smoothed = cv.GaussianBlur(gray.astype(np.float32), (0, 0), 1.05)
    # The outer edge of the bright alloy ring normally falls toward dark rubber.
    gx = cv.Sobel(smoothed, -1, 1, 0, scale=1 / 8)
    gy = cv.Sobel(smoothed, -1, 0, 1, scale=1 / 8)
    width, height = gray.shape[1], gray.shape[0]
    mask = view_mask.astype(np.float32) / 255

    def rates(params):
        params = np.atleast_2d(params)
        loc = hub + params[:, None, :2] + ring[None] * params[:, None, 2:]
        inside = ((loc[..., 0] >= 4) & (loc[..., 0] <= width - 5) &
                  (loc[..., 1] >= 4) & (loc[..., 1] <= height - 5))
        visible = inside & (sample(mask, loc) > .9)
        contrast = []
        for delta in (-2, 0, 2):
            uv = loc + normal * delta
            edge = sample(gx, uv) * normal[:, 0] + sample(gy, uv) * normal[:, 1]
            contrast.append(np.maximum(0, -edge))
        signal = np.clip(np.max(contrast, axis=0), 0, 32)
        # Combine strength and full-annulus support. Off-frame candidates
        # cannot score by moving the rest of their outline out of the image.
        denominator = np.maximum(visible.sum(axis=1), int(len(ANGLES) * .71))
        support = ((signal > 9) & visible).sum(axis=1) / denominator
        strength = (signal * visible).sum(axis=1) / denominator / 32
        objective = .68 * strength + .32 * support
        penalty = .027 * (np.sum(params[:, :2] ** 2, axis=1) / roi_radius**2)
        penalty += .025 * ((params[:, 2] - 1) / .18)**2
        return objective - penalty, visible.mean(axis=1), support

    step = max(4, round(roi_radius / 11))
    limit = min(90, max(26, round(roi_radius * 1.05)))
    dxs = np.arange(-limit, limit + .1, step)
    candidates = np.array(np.meshgrid(dxs, dxs, [.81, .90, .99, 1.08, 1.17])).reshape(3, -1).T
    value = np.concatenate([rates(chunk)[0] for chunk in np.array_split(candidates, 36)])
    indices = np.argsort(value)[-12:][::-1]
    best = candidates[indices[0]]
    best_score = value[indices[0]]
    for i in indices[:4]:
        fit = minimize(lambda p: -rates(p)[0][0], candidates[i], method='Powell',
                       bounds=[(-limit, limit), (-limit, limit), (.80, 1.19)],
                       options={'xtol': .09, 'ftol': 1e-4, 'maxiter': 18})
        if -fit.fun > best_score:
            best, best_score = fit.x, -fit.fun
    other_mode = np.linalg.norm(candidates[:, :2] - best[:2], axis=1) > max(10, roi_radius * .22)
    margin = best_score - np.max(value[other_mode], initial=0.0)
    _, visible, support = rates(best)
    return hub + best[:2], ring * best[2], {'radius_px': float(roi_radius),
        'axis_ratio': foreshortening, 'score': float(best_score), 'mode_margin': float(margin),
        'visible_frac': float(visible[0]), 'supported_frac': float(support[0]),
        'scale': float(best[2]), 'translation_px': best[:2].tolist()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('capture', type=Path)
    p.add_argument('marks', type=Path)
    p.add_argument('out', type=Path)
    args = p.parse_args()
    start = time.monotonic()
    cv.setNumThreads(2)
    data = np.load(args.out / 'hub-poses.npz')
    intr, poses, hubs = data['intr'], data['pose'], data['centers']
    rows = []
    for wheel, i, observed, split in load_marks(args.marks, intr, poses):
        path = args.capture / 'car' / f'{i:03}.jpg'
        gray = cv.imread(str(path), cv.IMREAD_GRAYSCALE)
        mask = cv.imread(str(args.capture / 'masks' / f'{i:03}.png'), cv.IMREAD_GRAYSCALE)
        pred, ring, stat = fit_rim(gray, intr[i], poses[i], hubs[wheel], mask)
        initial = project(intr[i], poses[i], CENTERS[wheel])[0]
        triangulated = project(intr[i], poses[i], hubs[wheel])[0]
        distance = lambda xy: float(np.linalg.norm(xy - observed))
        accepted = stat['axis_ratio'] > .47 and stat['visible_frac'] > .82 and (
            stat['supported_frac'] > .46 and stat['mode_margin'] > .016)
        rows.append({'wheel': wheel, 'frame': i, 'split': split, 'sha256': sha256(path),
                     'registered_hub': pred.tolist(), 'ring': (ring + pred).tolist(),
                     'errors_px': [distance(initial), distance(triangulated), distance(pred)],
                     'accepted': accepted, **stat})
    metrics = {}
    for split in ('F', 'T'):
        data = [r for r in rows if r['split'] == split]
        passed = [r for r in data if r['accepted']]
        metrics[split] = {'n': len(data), 'accepted': len(passed),
                          'all_median_px': np.median([r['errors_px'] for r in data], axis=0).tolist(),
                          'accepted_median_px': np.median([r['errors_px'] for r in passed], axis=0).tolist() if passed else None}
    print(json.dumps(metrics, indent=2))
    print([(r['frame'], np.round(r['errors_px'], 1).tolist(), r['accepted']) for r in rows if r['split'] == 'T'])
    result = {'method': 'signed outer annulus with global bounds', 'metrics': metrics,
              'rows': rows, 'wall_seconds': time.monotonic() - start}
    (args.out / 'annulus.json').write_text(json.dumps(result, allow_nan=False, indent=2)+'\n')


if __name__ == '__main__':
    main()
