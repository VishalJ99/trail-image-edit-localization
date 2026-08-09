"""Pure NumPy implementation of the TRAIL perturbation and map operations."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence

import numpy as np

IMAGE_SIZE = 448
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def as_float_rgb(image: np.ndarray) -> np.ndarray:
    """Return an HWC float32 RGB array in [0, 1]."""
    value = np.asarray(image)
    if value.ndim != 3 or value.shape[-1] != 3:
        raise ValueError(f"expected HWC RGB input, got {value.shape}")
    if value.dtype == np.uint8:
        value = value.astype(np.float32) / 255.0
    else:
        value = value.astype(np.float32, copy=True)
        if value.size and (float(value.min()) < -1e-6 or float(value.max()) > 1.0 + 1e-6):
            raise ValueError("floating-point RGB input must be in [0, 1]")
    return np.clip(value, 0.0, 1.0)


def haar_attenuate(image: np.ndarray, alpha: float = 0.2, levels: int = 2) -> np.ndarray:
    """Attenuate Haar detail while retaining its blockwise approximation."""
    if not 0.0 <= alpha <= 1.0 or levels < 1:
        raise ValueError("require alpha in [0, 1] and positive levels")
    value = as_float_rgb(image)
    block = 2**levels
    height, width, channels = value.shape
    if height % block or width % block:
        raise ValueError(f"image geometry must be divisible by Haar block {block}")
    low = value.reshape(height // block, block, width // block, block, channels).mean(axis=(1, 3))
    low = np.repeat(np.repeat(low, block, axis=0), block, axis=1)
    return np.clip(value - alpha * (value - low), 0.0, 1.0).astype(np.float32)


def gaussian_blur(image: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    """Apply the separable reflect-padded Gaussian blur used in the paper sweep."""
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    value = as_float_rgb(image)
    radius = max(1, int(math.ceil(3.0 * sigma)))
    coordinates = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-(coordinates**2) / (2.0 * sigma**2))
    kernel /= kernel.sum()
    padded = np.pad(value, ((0, 0), (radius, radius), (0, 0)), mode="reflect")
    horizontal = np.zeros_like(value)
    for offset, weight in enumerate(kernel):
        horizontal += weight * padded[:, offset : offset + value.shape[1]]
    padded = np.pad(horizontal, ((radius, radius), (0, 0), (0, 0)), mode="reflect")
    output = np.zeros_like(value)
    for offset, weight in enumerate(kernel):
        output += weight * padded[offset : offset + value.shape[0]]
    return np.clip(output, 0.0, 1.0)


def deterministic_seed(*parts: str) -> int:
    payload = "|".join(str(part) for part in parts).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def add_gaussian(
    image: np.ndarray, sigma_255: float = 2.0, *, seed: int | None = None
) -> np.ndarray:
    """Add clipped zero-mean Gaussian noise measured in 8-bit intensity units."""
    if sigma_255 < 0:
        raise ValueError("sigma_255 must be non-negative")
    value = as_float_rgb(image)
    noise = np.random.default_rng(seed).normal(0.0, sigma_255 / 255.0, value.shape)
    return np.clip(value + noise.astype(np.float32), 0.0, 1.0)


def perturb(
    image: np.ndarray, family: str, strength: float, *, seed: int | None = None
) -> np.ndarray:
    if family == "haar":
        return haar_attenuate(image, alpha=strength)
    if family == "gaussian":
        return add_gaussian(image, sigma_255=strength, seed=seed)
    if family == "blur":
        return gaussian_blur(image, sigma=strength)
    raise ValueError(f"unknown perturbation family: {family}")


def token_drift(left: np.ndarray, right: np.ndarray, axis: int = -1) -> np.ndarray:
    """Compute one-minus-cosine between corresponding token vectors."""
    left_value = np.asarray(left, dtype=np.float32)
    right_value = np.asarray(right, dtype=np.float32)
    if left_value.shape != right_value.shape:
        raise ValueError(f"token shapes differ: {left_value.shape} != {right_value.shape}")
    left_norm = np.linalg.norm(left_value, axis=axis, keepdims=True)
    right_norm = np.linalg.norm(right_value, axis=axis, keepdims=True)
    denominator = np.maximum(left_norm * right_norm, np.finfo(np.float32).eps)
    cosine = np.sum(left_value * right_value, axis=axis, keepdims=True) / denominator
    return (1.0 - np.clip(cosine, -1.0, 1.0)).squeeze(axis).astype(np.float32)


def median3(score_map: np.ndarray) -> np.ndarray:
    """Apply the paper's reflect-padded 3x3 spatial median readout."""
    value = np.asarray(score_map, dtype=np.float32)
    if value.ndim < 2:
        raise ValueError("score map must have at least two dimensions")
    padding = [(0, 0)] * (value.ndim - 2) + [(1, 1), (1, 1)]
    padded = np.pad(value, padding, mode="reflect")
    windows = np.lib.stride_tricks.sliding_window_view(padded, (3, 3), axis=(-2, -1))
    return np.median(windows, axis=(-2, -1)).astype(np.float32)


def patch_rms(left: np.ndarray, right: np.ndarray, patch_size: int) -> np.ndarray:
    """Mean RGB pixel-response magnitude on the model's native patch grid."""
    left_value = as_float_rgb(left)
    right_value = as_float_rgb(right)
    if left_value.shape != right_value.shape:
        raise ValueError("pixel-control inputs must have matching geometry")
    height, width, _ = left_value.shape
    if height % patch_size or width % patch_size:
        raise ValueError("image geometry must be divisible by patch size")
    squared = np.mean((left_value - right_value) ** 2, axis=2)
    grid_h, grid_w = height // patch_size, width // patch_size
    blocks = squared.reshape(grid_h, patch_size, grid_w, patch_size)
    return np.sqrt(blocks.mean(axis=(1, 3))).astype(np.float32)


def patch_coverage(mask: np.ndarray, grid_shape: Sequence[int]) -> np.ndarray:
    """Compute mean mask coverage for a regular patch grid."""
    value = np.asarray(mask, dtype=np.float32)
    if value.ndim != 2:
        raise ValueError(f"mask must be 2D, got {value.shape}")
    grid_h, grid_w = (int(grid_shape[0]), int(grid_shape[1]))
    height, width = value.shape
    if height % grid_h or width % grid_w:
        raise ValueError(f"mask {value.shape} is not divisible by grid {(grid_h, grid_w)}")
    patch_h, patch_w = height // grid_h, width // grid_w
    return value.reshape(grid_h, patch_h, grid_w, patch_w).transpose(0, 2, 1, 3).mean((2, 3))


def patch_labels(mask: np.ndarray, grid_shape: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    """Return positive labels and valid cells under the strict boundary rule."""
    coverage = patch_coverage(mask, grid_shape)
    positive = coverage >= 0.5
    negative = coverage == 0.0
    return positive, positive | negative


def quadrant_coordinates(height: int, width: int) -> tuple[tuple[int, int, int, int], ...]:
    """Return the four non-overlapping row-major quadrants."""
    if height % 2 or width % 2:
        raise ValueError("quadrant geometry must be even")
    half_h, half_w = height // 2, width // 2
    return (
        (0, half_h, 0, half_w),
        (0, half_h, half_w, width),
        (half_h, height, 0, half_w),
        (half_h, height, half_w, width),
    )


def stitch_quadrants(quadrants: Sequence[np.ndarray]) -> np.ndarray:
    """Stitch four equally shaped maps in row-major order."""
    if len(quadrants) != 4:
        raise ValueError("exactly four quadrants are required")
    values = [np.asarray(value) for value in quadrants]
    if len({value.shape for value in values}) != 1:
        raise ValueError("quadrant maps must share one shape")
    top = np.concatenate(values[:2], axis=-1)
    bottom = np.concatenate(values[2:], axis=-1)
    return np.concatenate([top, bottom], axis=-2)
