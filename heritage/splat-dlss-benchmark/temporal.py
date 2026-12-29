"""Camera jitter, depth and current-to-previous motion for temporal upscaling."""

import ctypes as ct

import numpy as np

CUTS = (0, 48, 72, 101, 146, 168, 207, 244, 273, 316, 360)
HIRES = (35, 67, 84, 116, 190, 230, 282, 346)


def color(out):
    alpha = out[:, :, 3:4]
    return (out[:, :, :3] / np.maximum(alpha, 0.03)).clip(0, 1)


def halton(n, base):
    f, x = 1.0, 0.0
    while n:
        f /= base
        x += f * (n % base)
        n //= base
    return x - 0.5


def jitter(i):
    start = max(c for c in CUTS if c <= i)
    k = 1 + (i - start) % 32
    return halton(k, 2), halton(k, 3)


def scale(cam, ratio):
    a = cam.copy()
    a[12:16] *= ratio
    return a


def temporal(v, old, camera, prior, w, h, offset, reset, library):
    fp = np.ctypeslib.ndpointer(dtype="f", flags="C_CONTIGUOUS")
    fn = ct.CDLL(str(library)).draw_temporal
    fn.argtypes = [
        ct.c_int,
        ct.c_int,
        fp,
        ct.c_int,
        ct.c_int,
        fp,
        fp,
        fp,
        fp,
        ct.c_float,
        ct.c_float,
        fp,
    ]
    fn.restype = ct.c_int
    assert old.shape == (len(v), 3) and camera.shape == prior.shape == (18,)
    cam = camera.copy()
    cam[14:16] -= offset
    image = np.empty((h, w, 5), "f")
    flow = np.empty((h, w, 3), "f")
    ret = fn(len(v), v.shape[1], v, w, h, cam, image, old, prior, *offset, flow)
    if ret:
        raise RuntimeError(ret)
    if reset:
        flow[:, :, :2] = 0.0
    near, far = camera[16:]
    z = flow[:, :, 2].clip(near, far)
    depth = np.clip(far / (far - near) * (1.0 - near / z), 0.0, 1.0)
    assert np.isfinite(flow).all() and np.isfinite(image).all()
    return color(image), depth, flow[:, :, :2], int((image[:, :, 3] < 0.01).sum())


def write_manifest(root, ids):
    lines = []
    for i in ids:
        x, y = jitter(i)
        # NGX receives the actual projection shift, opposite the subpixel sample.
        lines.append(f"{i:03d} {-x:.9f} {-y:.9f} {int(i in CUTS or i == ids[0])}\n")
    (root / "frames.txt").write_text("".join(lines))
