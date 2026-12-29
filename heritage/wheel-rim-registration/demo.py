"""Offline smoke test for annulus.py and register.py on a synthetic wheel rim."""
import argparse
import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import scipy

RIM_RADIUS_M = .239  # Public geometric parameter of the R91 method.
IMAGE_WH = (320, 240)
SHIFT_PX = np.array([23.5, -15.5])
CENTER_TOLERANCE_PX = 2.0
SEED = 910314
# Same acceptance predicates as the annulus.py capture CLI.
GATE_MIN = {'axis_ratio': .47, 'visible_frac': .82,
            'supported_frac': .46, 'mode_margin': .016}


def camera():
    eye = np.array([1.45, .29, .67])
    forward = -eye / np.linalg.norm(eye)
    right = np.cross(forward, [0, 1, 0])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    basis = np.column_stack([right, down, forward])
    pose = np.eye(4)
    pose[:3, :3] = basis
    pose[:3, 3] = eye
    intrinsics = np.array([[360., 0., 160.], [0., 360., 120.], [0., 0., 1.]])
    return intrinsics, pose


def rasterize(intrinsics, pose, rim_level):
    """Rasterize a translated, perspective-projected ring independently of the fit."""
    width, height = IMAGE_WH
    angles = np.linspace(0, 2 * np.pi, 720, endpoint=False)
    circle = np.column_stack([np.zeros(len(angles)), np.cos(angles), np.sin(angles)])
    supersample = 4
    image = np.full((height * supersample, width * supersample), 27, dtype=np.uint8)
    for radius, value in ((RIM_RADIUS_M, rim_level), (.208, 51)):
        local = (circle * radius - pose[:3, 3]) @ pose[:3, :3]
        pixel = local[:, :2] / local[:, 2:] * intrinsics.diagonal()[:2]
        pixel += intrinsics[:2, 2] + SHIFT_PX
        contour = np.rint(pixel * supersample).astype(np.int32)
        cv.fillPoly(image, [contour], value, lineType=cv.LINE_8)
    image = cv.resize(image, IMAGE_WH, interpolation=cv.INTER_AREA)
    noise = np.random.default_rng(SEED).normal(0, 1.2, image.shape)
    return np.clip(np.rint(image + noise), 0, 255).astype(np.uint8)


def evaluate(fit_rim, image, mask, intrinsics, pose, truth):
    predicted, _, stats = fit_rim(image, intrinsics, pose, np.zeros(3), mask)
    failed = [key for key, minimum in GATE_MIN.items() if stats[key] <= minimum]
    return {
        'accepted': not failed,
        'failed_gates': failed,
        'predicted_hub_px': predicted.tolist(),
        'center_error_px': float(np.linalg.norm(predicted - truth)),
        **stats,
    }


def main():
    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--module-dir', type=Path, default=directory,
                        help='Directory containing annulus.py and register.py (default: beside this script).')
    parser.add_argument('--result', type=Path, default=directory / 'demo-result.json')
    args = parser.parse_args()

    sys.dont_write_bytecode = True
    sys.path.insert(0, str(args.module_dir.resolve()))
    from annulus import fit_rim

    cv.setNumThreads(1)
    intrinsics, pose = camera()
    image = rasterize(intrinsics, pose, rim_level=108)
    initial = intrinsics[:2, 2]
    truth = initial + SHIFT_PX
    mask = np.full_like(image, 255)
    good = evaluate(fit_rim, image, mask, intrinsics, pose, truth)

    # Hide the right half of the translated wheel. Keep the same camera,
    # translation, noise, and acceptance thresholds as the positive case.
    occluded = image.copy()
    clipped_mask = mask.copy()
    cutoff = round(float(truth[0]))
    clipped_mask[:, cutoff:] = 0
    occluded[:, cutoff:] = 27
    bad = evaluate(fit_rim, occluded, clipped_mask, intrinsics, pose, truth)
    bright = evaluate(fit_rim, rasterize(intrinsics, pose, rim_level=207),
                      mask, intrinsics, pose, truth)

    assert good['accepted'], f"Intact rim was rejected: {good['failed_gates']}"
    assert good['center_error_px'] <= CENTER_TOLERANCE_PX, good
    assert abs(good['scale'] - 1) <= .05, good
    assert not bad['accepted'], f'Occluded rim was accepted: {bad}'
    assert 'visible_frac' in bad['failed_gates'] or 'supported_frac' in bad['failed_gates'], bad

    result = {
        'status': 'passed',
        'source': 'procedural perspective projection with deterministic sensor noise',
        'versions': {'python': sys.version.split()[0], 'opencv': cv.__version__,
                     'numpy': np.__version__, 'scipy': scipy.__version__},
        'seed': SEED,
        'image_wh': list(IMAGE_WH),
        'camera_to_world': pose.tolist(),
        'intrinsics': intrinsics.tolist(),
        'rim_radius_m': RIM_RADIUS_M,
        'initial_hub_px': initial.tolist(),
        'true_hub_px': truth.tolist(),
        'injected_translation_px': SHIFT_PX.tolist(),
        'center_tolerance_px': CENTER_TOLERANCE_PX,
        'scale_tolerance': .05,
        'gate_minimums_exclusive': GATE_MIN,
        'intact': {'rim_gray_level': 108, **good},
        'occluded': {'rim_gray_level': 108, 'occlusion_starts_at_column': cutoff, **bad},
        'high_contrast_diagnostic': {'rim_gray_level': 207,
                                     'within_center_tolerance': bright['center_error_px'] <= CENTER_TOLERANCE_PX,
                                     **bright},
    }
    args.result.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(f"PASS: intact offset {good['translation_px']}, center error {good['center_error_px']:.3f} px.")
    print(f"PASS: occluded rim rejected by {', '.join(bad['failed_gates'])}.")
    print(f"Diagnostic: high-contrast rim error {bright['center_error_px']:.3f} px.")


if __name__ == '__main__':
    main()
