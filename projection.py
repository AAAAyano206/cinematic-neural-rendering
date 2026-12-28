"""Safe NumPy bindings for the six-view R87 projection and depth splat kernel."""
import ctypes as ct
from pathlib import Path

import numpy as np

VIEWS, HEIGHT, WIDTH = 6, 600, 800
BUFFER = (VIEWS, HEIGHT, WIDTH)


def checked(values, shape, dtype=np.float32):
    array = np.ascontiguousarray(values, dtype=dtype)
    if len(shape) != array.ndim or any(
        expected is not None and actual != expected
        for expected, actual in zip(shape, array.shape, strict=True)
    ):
        raise ValueError(f"Expected array shape {shape}, got {array.shape}")
    return array


def address(array):
    return ct.c_void_p(array.ctypes.data)


class Projector:
    def __init__(self, library):
        self.lib = ct.CDLL(str(Path(library).resolve()))
        self.lib.project.argtypes = [ct.c_int] + [ct.c_void_p] * 5
        self.lib.project.restype = None
        self.lib.render.argtypes = [ct.c_int] + [ct.c_void_p] * 8 + [ct.c_float]
        self.lib.render.restype = None

    def project(self, xyz, projection_matrices):
        points = checked(xyz, (None, 3))
        matrices = checked(projection_matrices, (VIEWS, 3, 4))
        uvz = np.empty((VIEWS, len(points), 3), dtype=np.float32)
        depth = np.full(BUFFER, np.inf, dtype=np.float32)
        density = np.zeros(BUFFER, dtype=np.float32)
        self.lib.project(len(points), *map(address, (points, matrices, uvz, depth, density)))
        return uvz, depth, density

    def render(self, cache, source, registration, camera_directions=None, share=0):
        coordinates, depths, density = cache
        coordinates = checked(coordinates, (VIEWS, None, 3))
        depths = checked(depths, BUFFER)
        density = checked(density, BUFFER)
        source = checked(source, (*BUFFER, 3), np.uint8)
        registration = checked(registration, (VIEWS, 2, 3))
        if camera_directions is None:
            if share != 0:
                raise ValueError("Cross-view sharing requires camera directions")
            camera_directions = np.zeros((VIEWS, 3), np.float32)
        directions = checked(camera_directions, (VIEWS, 3))

        image = np.zeros(source.shape, dtype=np.float32)
        weight = np.zeros(BUFFER, dtype=np.float32)
        arrays = coordinates, depths, density, directions, source, registration, image, weight
        self.lib.render(coordinates.shape[1], *map(address, arrays), ct.c_float(share))
        return image / weight.clip(1e-7)[..., None], weight
