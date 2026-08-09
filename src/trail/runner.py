"""Mask-blind inference for the paper's perturbation/application configurations."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .core import (
    as_float_rgb,
    deterministic_seed,
    patch_rms,
    perturb,
    quadrant_coordinates,
    stitch_quadrants,
)
from .models import FrozenDino


@dataclass(frozen=True)
class Configuration:
    family: str = "haar"
    strength: float = 0.2
    application: str = "global"
    replicates: int = 1

    @property
    def identifier(self) -> str:
        return f"{self.family}-{self.strength:g}__{self.application}"


def _pair_views(
    image: np.ndarray,
    config: Configuration,
    seed_key: str,
) -> list[tuple[np.ndarray, np.ndarray]]:
    count = config.replicates if config.family == "gaussian" else 1
    clean = as_float_rgb(image)
    return [
        (
            clean,
            perturb(
                clean,
                config.family,
                config.strength,
                seed=deterministic_seed(seed_key, config.identifier, str(replicate)),
            ),
        )
        for replicate in range(count)
    ]


def _batched_drift(
    model: FrozenDino,
    pairs: Sequence[tuple[np.ndarray, np.ndarray]],
    pair_batch: int,
) -> np.ndarray:
    pieces = []
    for start in range(0, len(pairs), pair_batch):
        chunk = pairs[start : start + pair_batch]
        pieces.append(model.pair_drift([row[0] for row in chunk], [row[1] for row in chunk]))
    return np.concatenate(pieces, axis=0)


def _global(
    model: FrozenDino,
    image: np.ndarray,
    config: Configuration,
    seed_key: str,
    pair_batch: int,
) -> tuple[np.ndarray, np.ndarray]:
    pairs = _pair_views(image, config, seed_key)
    drift = _batched_drift(model, pairs, pair_batch).mean(axis=0)
    pixels = np.mean([patch_rms(*pair, model.patch_size) for pair in pairs], axis=0)
    return drift.astype(np.float32), pixels.astype(np.float32)


def _local_canvas(
    model: FrozenDino,
    image: np.ndarray,
    config: Configuration,
    seed_key: str,
    pair_batch: int,
) -> tuple[np.ndarray, np.ndarray]:
    replicate_maps = []
    replicate_pixels = []
    for clean, changed in _pair_views(image, config, seed_key):
        localized_pairs = []
        coordinates = quadrant_coordinates(*clean.shape[:2])
        for row_start, row_stop, col_start, col_stop in coordinates:
            localized = clean.copy()
            localized[row_start:row_stop, col_start:col_stop] = changed[
                row_start:row_stop, col_start:col_stop
            ]
            localized_pairs.append((clean, localized))
        full_maps = _batched_drift(model, localized_pairs, pair_batch)
        map_quadrants = []
        pixel_quadrants = []
        for index, (row_start, row_stop, col_start, col_stop) in enumerate(coordinates):
            grid_rows = slice(row_start // model.patch_size, row_stop // model.patch_size)
            grid_cols = slice(col_start // model.patch_size, col_stop // model.patch_size)
            map_quadrants.append(full_maps[index, :, grid_rows, grid_cols])
            pixel_quadrants.append(
                patch_rms(*localized_pairs[index], model.patch_size)[grid_rows, grid_cols]
            )
        replicate_maps.append(stitch_quadrants(map_quadrants))
        replicate_pixels.append(stitch_quadrants(pixel_quadrants))
    return (
        np.mean(replicate_maps, axis=0).astype(np.float32),
        np.mean(replicate_pixels, axis=0).astype(np.float32),
    )


def _independent_crop(
    model: FrozenDino,
    image: np.ndarray,
    config: Configuration,
    seed_key: str,
    pair_batch: int,
) -> tuple[np.ndarray, np.ndarray]:
    clean = as_float_rgb(image)
    crops = [clean[r0:r1, c0:c1] for r0, r1, c0, c1 in quadrant_coordinates(*clean.shape[:2])]
    all_pairs: list[tuple[np.ndarray, np.ndarray]] = []
    owners: list[int] = []
    for crop_index, crop in enumerate(crops):
        pairs = _pair_views(crop, config, f"{seed_key}|crop={crop_index}")
        all_pairs.extend(pairs)
        owners.extend([crop_index] * len(pairs))
    drift = _batched_drift(model, all_pairs, pair_batch)
    map_quadrants = []
    pixel_quadrants = []
    for crop_index in range(4):
        indices = [index for index, owner in enumerate(owners) if owner == crop_index]
        map_quadrants.append(drift[indices].mean(axis=0))
        pixel_quadrants.append(
            np.mean([patch_rms(*all_pairs[index], model.patch_size) for index in indices], axis=0)
        )
    return stitch_quadrants(map_quadrants), stitch_quadrants(pixel_quadrants)


def infer_configuration(
    model: FrozenDino,
    image: np.ndarray,
    config: Configuration,
    *,
    seed_key: str,
    pair_batch: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Return layer x grid drift and grid pixel-control maps without reading a mask."""
    functions = {
        "global": _global,
        "local_canvas": _local_canvas,
        "independent_crop": _independent_crop,
    }
    if config.application not in functions:
        raise ValueError(f"unknown application geometry: {config.application}")
    return functions[config.application](model, image, config, seed_key, pair_batch)
