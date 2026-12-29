"""Check analytic tire hits and sample P3 wheel phase with the original renderer."""

import argparse
import importlib.util
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

import cv2
import numpy as np
import torch

import axle


def geometry(device):
    probes = torch.tensor([[.20, 0., 0.], [.09, 0., 0.], [.15, .30, 0.]],
                          device=device)
    directions = torch.tensor([[-1., 0., 0.], [0., 1., 0.], [-1., 0., 0.]],
                              device=device)
    near, far = axle._tire_interval(probes.T, directions.T)
    shoulder_radius = np.sqrt(axle.RADIUS**2 - axle.SHOULDER_CURVATURE * .012**2)
    assert torch.allclose(near, probes.new_tensor([.074, -shoulder_radius, .024]), atol=1e-6)
    assert torch.allclose(far, probes.new_tensor([.326, shoulder_radius, .276]), atol=1e-6)
    miss = torch.tensor([.20, .40, 0.], device=device)
    near, far = axle._tire_interval(miss, directions[0])
    assert near > far


def load_renderer(source, device):
    spec = importlib.util.spec_from_file_location('render', source / 'render.py')
    m = importlib.util.module_from_spec(spec)
    sys.modules['render'] = m
    if device == 'cuda':
        spec.loader.exec_module(m)
    else:
        def on_cpu(fn):
            def move(*args, **kwargs):
                if kwargs.get('device') == 'cuda':
                    kwargs['device'] = 'cpu'
                return fn(*args, **kwargs)
            return move

        with patch.object(torch, 'as_tensor', on_cpu(torch.as_tensor)), \
             patch.object(torch, 'arange', on_cpu(torch.arange)):
            spec.loader.exec_module(m)
        m.gpu = lambda array: torch.as_tensor(array, device='cpu', dtype=torch.float32)
    return m


def phase_check(source, recovery, device, stage, az, track, scale, elevation, view, full):
    sys.argv = [str(source / 'render.py'), str(stage), 'axle-selftest', 'marks',
                str(view), '1', '.00168', str(az), str(track), str(scale), str(elevation)]
    m = load_renderer(source, device)
    m.run = lambda: None
    sys.modules.pop('contacttime', None)
    runpy.run_path(str(recovery / 'arc.py'))
    original_render = m.render
    original_pose = m.pose
    axle.install(m)
    assert m.render is original_render and m.pose is original_pose
    torch.manual_seed(117)
    a = np.arange(360) * np.pi / 180
    rings = np.linspace(.22, .707, 18)[:, None] * np.stack([np.cos(a), np.sin(a)])[:, None, :]
    frames = range(480) if full else sorted(set(range(0, 480, 16)) | {125, 180, 204, 260, 479})
    reference = []
    errors, correlations, measured = [], [], []
    for i in frames:
        image, p = m.render(i)
        assert len(p['wheels']) == len(p['far']) == 2
        grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        pair = []
        for j, wheel in enumerate(p['wheels']):
            matrix = np.asarray(wheel['axes'])
            x, y = np.einsum('ij,jkl->ikl', matrix, rings)
            mx, my = wheel['hub']
            samples = cv2.remap(grey, np.float32(mx + x), np.float32(my + y),
                                cv2.INTER_LINEAR).astype(float)
            samples -= samples.mean(1, keepdims=True)
            if i == 0:
                reference.append(samples)
            freq = np.fft.rfft(reference[j]) * np.fft.rfft(samples).conj()
            curve = np.fft.irfft(freq.sum(0), n=360)
            k = int(curve.argmax())
            l, peak, r = curve[k - 1], curve[k], curve[(k + 1) % 360]
            angle = k + .5 * (l - r) / (l - 2 * peak + r + 1.e-7)
            pair.append(angle)
            err = abs((angle - np.degrees(wheel['phase']) + 180) % 360 - 180)
            corr = peak / max(1., np.linalg.norm(samples) * np.linalg.norm(reference[j]))
            errors.append((err, i, j))
            correlations.append((corr, i, j))
        measured.append(pair)
    worst_phase = max(errors)
    worst_corr = min(correlations)
    reversals = (np.diff(np.unwrap(np.deg2rad(measured), axis=0), axis=0) < 0).sum() if full else None
    print(f'P3.{stage} {device} {len(frames)} frames: '
          f'max error {worst_phase[0]:.4f}° at {worst_phase[1:]}, '
          f'min corr {worst_corr[0]:.4f} at {worst_corr[1:]}, reverse={reversals}', flush=True)
    return worst_phase[0] < 1 and worst_corr[0] > .83 and reversals in (None, 0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--source', type=Path, default=Path('.runtime/recheck/stage3'))
    parser.add_argument('--recovery', type=Path, default=Path('research/2026-12-28-recheck/recovery'))
    parser.add_argument('--full', action='store_true', help='Check 480 unencoded frames per case.')
    args = parser.parse_args()
    geometry(args.device)
    sys.path.insert(0, str(args.recovery.resolve()))
    passed = [
        phase_check(args.source.resolve(), args.recovery.resolve(), args.device, *case, args.full)
        for case in [(2, 42., 1., .84, 1.24, 2), (6, 143., 1., .66, 1.93, 4)]
    ]
    assert all(passed), 'The sampled phase limits match measure.py.'


if __name__ == '__main__':
    main()
