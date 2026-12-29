"""Fit per-primitive view-dependent colour without consulting holdout samples."""
import numpy as np
WIDTH, HEIGHT = 1344, 624
def basis(pixels: np.ndarray, depth: np.ndarray) -> np.ndarray:
    """A small view proxy, fixed before fitting and shared by every primitive."""
    x = pixels[:, 0] / WIDTH - .5
    y = pixels[:, 1] / HEIGHT - .5
    inv = np.clip(1.0 / np.maximum(depth, .4), 0, .25)
    return np.stack((np.ones_like(x), x, y, inv), axis=1).astype(np.float32)


def fit(samples: np.ndarray, features: np.ndarray, train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    count = samples.shape[1]
    weights = np.zeros((count, 4, 3), np.float32)
    confidence = np.zeros(count, np.float32)
    ridge = np.eye(4, dtype=np.float32) * .08
    ridge[0, 0] = .005
    for index in range(count):
        valid = train & np.isfinite(samples[:, index, 0])
        confidence[index] = min(1.0, valid.sum() / 54.0)
        if valid.sum() < 5:
            fallback = np.median(samples[valid, index], axis=0) if valid.any() else 58.0
            weights[index, 0] = np.nan_to_num(fallback, nan=58.0)
            continue
        x, y = features[valid, index], samples[valid, index]
        weights[index] = np.linalg.solve(np.einsum('ti,tj->ij', x, x) + ridge, np.einsum('ti,tj->ij', x, y))
    return weights, confidence


def predict(weights: np.ndarray, features: np.ndarray) -> np.ndarray:
    return np.clip(np.einsum("tni,nic->tnc", features, weights), 0, 255)


