"""Register the observed non-wheel shell, and validate wheel hubs on held-out views."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

CENTERS = np.array([[.928, .306, 1.400], [.939, .310, -1.394],
                    [-.915, .309, 1.403], [-.933, .310, -1.405]])
RADIUS = .239
SEED = 9103


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def project(intr, poses, points):
    transform = np.linalg.inv(poses)
    camera = np.einsum('...ij,...j->...i', transform[..., :3, :3], points) + transform[..., :3, 3]
    pix = np.einsum('...ij,...j->...i', intr, camera)
    return pix[..., :2] / pix[..., 2:], camera[..., 2]


def load_marks(path, intr, poses):
    rows = []
    for line in path.read_text().splitlines():
        if line.strip() and not line.startswith('#'):
            wheel, frame, u, v, split = line.split()
            wheel, frame = int(wheel), int(frame)
            center, _ = project(intr[frame], poses[frame], CENTERS[wheel])
            observed = np.rint(center) + np.array([int(u), int(v)]) - 90
            rows.append((wheel, frame, observed, split))
    return rows


def unproject_shell(depth, mask, intr, pose, subset):
    height, width = depth.shape
    grid_y, grid_x = np.mgrid[:height, :width]
    scale = 960 / width
    rays = np.stack([(grid_x + .5) * scale, (grid_y + .5) * scale,
                     np.ones_like(grid_y)], axis=-1) @ np.linalg.inv(intr).T
    car = (rays * depth[..., None]) @ pose[:3, :3].T + pose[:3, 3]
    side, up, fore = car.transpose(2, 0, 1)
    core = cv.erode(cv.resize(mask, (width, height)), np.ones((5, 5), np.uint8)) > 225
    ok = core & (abs(side) < 1.18) & (abs(fore) < 2.55)
    ok &= (np.abs(depth - cv.medianBlur(depth, 5)) < .045) & (depth > .50)
    # Height excludes all four rims and tread even when the old projection is poor.
    ok &= (up > .64) & (up < 1.56)
    if subset == 'sill-roof':
        # Independent upper and middle exterior surfaces, excluding most glazing.
        ok &= (up < .93) | (up > 1.27) | (abs(fore) > 1.67)
    return car[ok]


def voxel_sample(points, step):
    keys = np.floor(points / step).astype(np.int32)
    _, keep = np.unique(keys, return_index=True, axis=0)
    return points[keep]


def shell_reference(shells, frames):
    reference = voxel_sample(np.concatenate([shells[i] for i in frames]), .027)
    tree = cKDTree(reference)
    _, near = tree.query(reference, k=16)
    neighborhood = reference[near]
    offsets = neighborhood - neighborhood.mean(axis=1, keepdims=True)
    eigen, directions = np.linalg.eigh(offsets.transpose(0, 2, 1) @ offsets)
    smooth = (eigen[:, 0] < .24 * eigen[:, 1]) & (eigen[:, 1] > 1e-5)
    return reference[smooth], directions[smooth, :, 0]


def align_shell(points, target, normals):
    candidate = points.copy()
    tree = cKDTree(target)
    transform = np.eye(4)
    for step in range(20):
        dist, near = tree.query(candidate)
        keep = dist < .14 - min(step, 12) * .004
        if keep.sum() < 90:
            break
        point, normal = candidate[keep], normals[near[keep]]
        offset = np.mean(point, axis=0)
        residual = np.sum((point - target[near[keep]]) * normal, axis=1)
        weight = (1 + (residual / .023) ** 2) ** -.25
        system = np.column_stack([np.cross(point - offset, normal), normal])
        regularization = np.diag([.7, .7, .7, .6, .6, .6])
        inc, *_ = np.linalg.lstsq(
            np.vstack([system * weight[:, None], regularization]),
            np.r_[-residual * weight, np.zeros(6)], rcond=None)
        inc[:3] = np.clip(inc[:3], -.035, .035)
        inc[3:] = np.clip(inc[3:], -.04, .04)
        rotation = Rotation.from_rotvec(inc[:3]).as_matrix()
        shift = offset + inc[3:] - rotation @ offset
        candidate = candidate @ rotation.T + shift
        update = np.eye(4)
        update[:3, :3], update[:3, 3] = rotation, shift
        transform = update @ transform
    before, _ = tree.query(points)
    after, _ = tree.query(candidate)
    return transform, {'samples': len(points), 'body_nn_median_mm': [
        float(np.median(before) * 1000), float(np.median(after) * 1000)]}


def fit_hubs(marks, intr, poses):
    points = []
    for wheel, center in enumerate(CENTERS):
        fit = [(frame, observed) for w, frame, observed, split in marks if w == wheel and split == 'F']
        frames = [frame for frame, _ in fit]
        observed = np.array([p for _, p in fit])
        result = least_squares(
            lambda p: (project(intr[frames], poses[frames], p)[0] - observed).ravel(),
            center, loss='soft_l1', f_scale=5)
        if not result.success:
            raise RuntimeError(f'Wheel {wheel} solver failed: {result.message}')
        points.append(result.x)
    return np.array(points)


def score(marks, intr, poses, hubs):
    records = []
    for wheel, frame, observed, split in marks:
        predicted, _ = project(intr[frame], poses[frame], hubs[wheel])
        records.append({'wheel': wheel, 'frame': frame, 'split': split,
                        'xy': predicted.round(3).tolist(),
                        'error_px': float(np.linalg.norm(predicted - observed))})
    return {'center_m': hubs.tolist(), 'views': records}


def summarize(test):
    fit = [r['error_px'] for r in test['views'] if r['split'] == 'F']
    hold = [r['error_px'] for r in test['views'] if r['split'] == 'T']
    focus = next(r for r in test['views'] if r['wheel'] == 2 and r['frame'] == 97)
    return {'fit_n': len(fit), 'hold_n': len(hold),
            'fit_median_px': float(np.median(fit)), 'hold_median_px': float(np.median(hold)),
            'hold_p90_px': float(np.percentile(hold, 90)), '097_px': focus['error_px']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture', type=Path)
    parser.add_argument('marks', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--variant', default='hub', choices=['hub', 'shell', 'sill-roof'])
    args = parser.parse_args()
    start = time.monotonic()
    cv.setNumThreads(2)
    with np.load(args.capture / 'cache/pts.npz') as cache, np.load(args.capture / 'car/scan.npz') as scan:
        pose = cache['pose'].astype(float)
        eligible = cache['train'].tolist()
        intr = scan['K'].astype(float)
        depth = scan['z'].astype(np.float32) * .001
    marks = load_marks(args.marks, intr, pose)
    hub = fit_hubs(marks, intr, pose)
    cases = {'r90-geometry': score(marks, intr, pose, CENTERS),
             'shared-hub': score(marks, intr, pose, hub)}
    body_qc = []
    reference_frames = []
    corrected = pose.copy()
    if args.variant != 'hub':
        evaluation_frames = {frame for _, frame, _, split in marks if split == 'T'}
        # Keep reference depth out of every wheel holdout, even if another wheel
        # happens to appear in that frame.
        reference_frames = [i for i in eligible if i < 44 and i not in evaluation_frames]
        frames = sorted(set(reference_frames) | {frame for _, frame, _, _ in marks})
        shells = {i: unproject_shell(depth[i], cv.imread(str(args.capture / 'masks' / f'{i:03}.png'), 0),
                                     intr[i], pose[i], args.variant) for i in frames}
        cloud, normals = shell_reference(shells, reference_frames)
        for i in frames:
            transform, qc = align_shell(shells[i], cloud, normals)
            corrected[i] = transform @ pose[i]
            body_qc.append({'frame': i, **qc})
        hub = fit_hubs(marks, intr, corrected)
        cases['body-registered'] = score(marks, intr, corrected, hub)
    metrics = {key: summarize(value) for key, value in cases.items()}
    result = {'seed': SEED, 'sampling': 'deterministic', 'image_wh': [960, 720],
              'mark_sheet_sha256': sha256(args.marks), 'reference_frames': reference_frames,
              'variant': args.variant, 'metrics': metrics, 'cases': cases, 'body_qc': body_qc,
              'wall_seconds': time.monotonic() - start}
    args.out.mkdir(parents=True, exist_ok=True)
    args.out.joinpath(f'{args.variant}.json').write_text(json.dumps(result, indent=2) + '\n')
    np.savez_compressed(args.out / f'{args.variant}-poses.npz', pose=pose, intr=intr,
                        corrected=corrected, centers=hub, depth=depth)
    print(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    main()
