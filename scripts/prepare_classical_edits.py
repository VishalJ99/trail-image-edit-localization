#!/usr/bin/env python3
"""Build the frozen CocoGlide-test FPI/PII non-AI edit cohort."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import platform
import shlex
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

SEED = 20260807
METHODS = ("fpi", "pii")
EXPECTED_TARGETS = 80
FPI_ALPHA_RANGE = (0.05, 1.0)
PIE_TORCH_VERSION = "0.0.1"
PIE_TORCH_WHEEL_SHA256 = "aaa3a44e31a3c2109a06074c6a3a2222c91f829d6f3927a8e912f2549ea83ddd"
MANY_TASKS_REVISION = "686b2c93dc7beb8faf7320752e05f6a23747b55d"
IMAGE_SIZE = 448


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_empty_directory(path: Path) -> None:
    if path.exists() and any(path.iterdir()):
        raise RuntimeError(f"Output directory is not empty: {path}")
    path.mkdir(parents=True, exist_ok=True)


def load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        output = np.asarray(image.convert("RGB"), dtype=np.uint8)
    if output.shape != (IMAGE_SIZE, IMAGE_SIZE, 3):
        raise RuntimeError(f"Expected a 448x448 RGB image, got {output.shape}: {path}")
    return output


def load_mask(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        output = np.asarray(image.convert("L"), dtype=np.uint8) > 127
    if output.shape != (IMAGE_SIZE, IMAGE_SIZE) or not output.any() or output.all():
        raise RuntimeError(f"Invalid binary evaluation mask at {path}: {output.shape}")
    return output


def save_rgb(path: Path, image: np.ndarray) -> None:
    array = np.asarray(image, dtype=np.uint8)
    if array.shape != (IMAGE_SIZE, IMAGE_SIZE, 3):
        raise ValueError(f"Invalid RGB output shape: {array.shape}")
    Image.fromarray(array, mode="RGB").save(path, format="PNG", optimize=False)


def save_mask(path: Path, mask: np.ndarray) -> None:
    array = np.asarray(mask, dtype=bool)
    if array.shape != (IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError(f"Invalid mask output shape: {array.shape}")
    Image.fromarray((array.astype(np.uint8) * 255), mode="L").save(
        path, format="PNG", optimize=False
    )


def test_rows(
    samples: Sequence[Mapping[str, Any]], max_targets: int | None = None
) -> list[Mapping[str, Any]]:
    rows = sorted(
        (row for row in samples if str(row["split"]) == "test"),
        key=lambda row: int(row["selection_rank"]),
    )
    if max_targets is None:
        if len(rows) != EXPECTED_TARGETS:
            raise RuntimeError(f"Expected {EXPECTED_TARGETS} frozen test rows, found {len(rows)}")
        expected_ranks = list(range(5, 401, 5))
        observed_ranks = [int(row["selection_rank"]) for row in rows]
        if observed_ranks != expected_ranks:
            raise RuntimeError("The frozen CocoGlide test-rank contract changed")
    else:
        if max_targets < 2:
            raise ValueError("--max-targets must be at least two so donors differ")
        rows = rows[:max_targets]
    if len({str(row["source_id"]) for row in rows}) != len(rows):
        raise RuntimeError("Frozen target source IDs are not unique")
    return rows


def donor_indices(count: int, seed: int = SEED) -> np.ndarray:
    """Return a seeded one-to-one derangement using a permuted cycle."""
    if count < 2:
        raise ValueError("A donor derangement requires at least two targets")
    rng = np.random.default_rng(seed)
    cycle = rng.permutation(count)
    donors = np.empty(count, dtype=np.int64)
    donors[cycle] = np.roll(cycle, -1)
    if len(set(donors.tolist())) != count or np.any(donors == np.arange(count)):
        raise RuntimeError("Failed to construct a one-to-one donor derangement")
    return donors


def fpi_alpha(target_source_id: str, seed: int = SEED) -> float:
    digest = hashlib.sha256(f"{seed}|fpi-alpha|{target_source_id}".encode()).digest()
    raw = int.from_bytes(digest[:8], "big") / float(2**64)
    low, high = FPI_ALPHA_RANGE
    return float(low + (high - low) * raw)


def foreign_patch_interpolation(
    target: np.ndarray, donor: np.ndarray, mask: np.ndarray, alpha: float
) -> np.ndarray:
    """Linearly interpolate aligned donor pixels inside ``mask`` only."""
    if not FPI_ALPHA_RANGE[0] <= alpha <= FPI_ALPHA_RANGE[1]:
        raise ValueError(f"FPI alpha {alpha} is outside {FPI_ALPHA_RANGE}")
    target_float = np.asarray(target, dtype=np.float32) / 255.0
    donor_float = np.asarray(donor, dtype=np.float32) / 255.0
    output = target_float.copy()
    output[mask] = (1.0 - alpha) * target_float[mask] + alpha * donor_float[mask]
    return np.rint(np.clip(output, 0.0, 1.0) * 255.0).astype(np.uint8)


def mask_bbox_with_guard(mask: np.ndarray, guard: int = 1) -> tuple[slice, slice]:
    """Bounding box in a one-pixel-reflect-padded image, with a zero-mask guard."""
    rows, columns = np.nonzero(mask)
    if not len(rows):
        raise ValueError("Cannot bound an empty mask")
    # Coordinates are shifted by one because the calling code reflect-pads the image.
    row_start = int(rows.min()) + 1 - guard
    row_stop = int(rows.max()) + 2 + guard
    column_start = int(columns.min()) + 1 - guard
    column_stop = int(columns.max()) + 2 + guard
    return slice(row_start, row_stop), slice(column_start, column_stop)


def poisson_image_interpolation(
    target: np.ndarray, donor: np.ndarray, mask: np.ndarray
) -> np.ndarray:
    """Apply Matt Baugh's DST mixed-gradient PII to the guarded mask box."""
    try:
        from pietorch import blend_dst_numpy
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "PII generation requires the pinned dependency pie-torch==0.0.1"
        ) from exc
    observed_version = importlib.metadata.version("pie-torch")
    if observed_version != PIE_TORCH_VERSION:
        raise RuntimeError(
            f"PII dependency changed: pie-torch {observed_version} != {PIE_TORCH_VERSION}"
        )

    target_float = np.asarray(target, dtype=np.float64).transpose(2, 0, 1) / 255.0
    donor_float = np.asarray(donor, dtype=np.float64).transpose(2, 0, 1) / 255.0
    target_padded = np.pad(target_float, ((0, 0), (1, 1), (1, 1)), mode="reflect")
    donor_padded = np.pad(donor_float, ((0, 0), (1, 1), (1, 1)), mode="reflect")
    mask_padded = np.pad(np.asarray(mask, dtype=bool), 1, mode="constant")
    row_slice, column_slice = mask_bbox_with_guard(mask)
    source = donor_padded[:, row_slice, column_slice]
    local_mask = mask_padded[row_slice, column_slice].copy()
    corner = np.asarray([row_slice.start, column_slice.start], dtype=np.int64)
    blended = blend_dst_numpy(
        target_padded,
        source,
        local_mask,
        corner,
        True,
        channels_dim=0,
    )
    # This is the channel-wise clipping used by Many Tasks' poisson_image_editing.
    minima = target_float.min(axis=(1, 2), keepdims=True)
    maxima = target_float.max(axis=(1, 2), keepdims=True)
    blended = np.clip(blended[:, 1:-1, 1:-1], minima, maxima)
    output = np.rint(np.clip(blended, 0.0, 1.0) * 255.0).astype(np.uint8)
    return output.transpose(1, 2, 0)


def change_statistics(
    target: np.ndarray, edited: np.ndarray, intended: np.ndarray
) -> dict[str, Any]:
    difference = edited.astype(np.float32) - target.astype(np.float32)
    effective = np.any(edited != target, axis=2)
    squared = np.mean((difference / 255.0) ** 2, axis=2)
    intersection = int(np.count_nonzero(effective & intended))
    union = int(np.count_nonzero(effective | intended))
    return {
        "effective_mask": effective,
        "intended_fraction": float(intended.mean()),
        "effective_fraction": float(effective.mean()),
        "effective_inside_intended_fraction": float(
            intersection / max(1, int(np.count_nonzero(effective)))
        ),
        "intended_effective_iou": float(intersection / max(1, union)),
        "in_intended_pixel_rms_01": float(np.sqrt(squared[intended].mean())),
        "outside_intended_pixel_rms_01": float(np.sqrt(squared[~intended].mean())),
    }


def command_text() -> str:
    return shlex.join(["uv", "run", "python", "scripts/prepare_classical_edits.py", *sys.argv[1:]])


def write_checksums(root: Path, paths: Sequence[Path]) -> None:
    lines = [f"{sha256_file(path)}  {path.relative_to(root)}" for path in sorted(paths)]
    (root / "checksums.sha256").write_text("\n".join(lines) + "\n")


def prepare(args: argparse.Namespace) -> None:
    source_bundle = args.source_bundle.expanduser().resolve()
    source_manifest_path = source_bundle / "manifest.csv"
    if not source_manifest_path.is_file():
        raise RuntimeError(f"Missing source bundle manifest: {source_manifest_path}")
    with source_manifest_path.open(newline="") as handle:
        source_rows = list(csv.DictReader(handle))
    rows = test_rows(source_rows, args.max_targets)

    output = args.output.expanduser().resolve()
    require_empty_directory(output)
    targets_dir = output / "targets"
    edits_dir = output / "edits"
    masks_dir = output / "masks"
    targets_dir.mkdir()
    edits_dir.mkdir()
    masks_dir.mkdir()

    targets: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    for row in rows:
        real_path = source_bundle / str(row["real_image"])
        mask_path = source_bundle / str(row["mask"])
        targets.append(load_rgb(real_path))
        masks.append(load_mask(mask_path))

    donors = donor_indices(len(rows), args.seed)
    samples: list[dict[str, Any]] = []
    artifact_paths: list[Path] = []
    target_paths: dict[str, Path] = {}
    intended_paths: dict[str, Path] = {}
    for row, target, intended in zip(rows, targets, masks, strict=True):
        source_id = str(row["source_id"])
        rank = int(row["selection_rank"])
        target_path = targets_dir / f"{rank:03d}_{source_id}_real.png"
        intended_path = masks_dir / f"{rank:03d}_{source_id}_intended.png"
        save_rgb(target_path, target)
        save_mask(intended_path, intended)
        target_paths[source_id] = target_path
        intended_paths[source_id] = intended_path
        artifact_paths.extend((target_path, intended_path))

    for target_index, (row, target, intended) in enumerate(zip(rows, targets, masks, strict=True)):
        donor_index = int(donors[target_index])
        donor_row = rows[donor_index]
        donor = targets[donor_index]
        source_id = str(row["source_id"])
        donor_id = str(donor_row["source_id"])
        rank = int(row["selection_rank"])
        alpha = fpi_alpha(source_id, args.seed)
        generated = {
            "fpi": foreign_patch_interpolation(target, donor, intended, alpha),
            "pii": poisson_image_interpolation(target, donor, intended),
        }
        for method_index, method in enumerate(METHODS):
            edited = generated[method]
            stats = change_statistics(target, edited, intended)
            effective = np.asarray(stats.pop("effective_mask"), dtype=bool)
            if not effective.any():
                raise RuntimeError(f"{method.upper()} made no quantized change for {source_id}")
            sample_rank = target_index * len(METHODS) + method_index + 1
            edit_path = edits_dir / f"{rank:03d}_{source_id}_{method}.png"
            effective_path = masks_dir / f"{rank:03d}_{source_id}_{method}_effective.png"
            save_rgb(edit_path, edited)
            save_mask(effective_path, effective)
            artifact_paths.extend((edit_path, effective_path))
            samples.append(
                {
                    "sample_id": f"{source_id}:{method}",
                    "source_id": f"{source_id}:{method}",
                    "target_source_id": source_id,
                    "donor_source_id": donor_id,
                    "selection_rank": sample_rank,
                    "target_selection_rank": rank,
                    "split": "test",
                    "category": row.get("category"),
                    "method": method,
                    "generation": {
                        "seed": args.seed,
                        "donor_derangement": "seeded permuted cycle; one-to-one; no fixed points",
                        "source_geometry": "aligned donor pixels at the target mask coordinates",
                        "fpi_alpha": alpha if method == "fpi" else None,
                        "fpi_alpha_range": list(FPI_ALPHA_RANGE) if method == "fpi" else None,
                        "pii_solver": (
                            "pie-torch 0.0.1 blend_dst_numpy, mixed gradients, guarded bounding box"
                        )
                        if method == "pii"
                        else None,
                    },
                    "files": {
                        "edit": str(edit_path.relative_to(output)),
                        "real": str(target_paths[source_id].relative_to(output)),
                        "donor": str(target_paths[donor_id].relative_to(output)),
                        "intended_mask": str(intended_paths[source_id].relative_to(output)),
                        "effective_mask": str(effective_path.relative_to(output)),
                    },
                    "sha256": {
                        "edit": sha256_file(edit_path),
                        "real": sha256_file(target_paths[source_id]),
                        "donor": sha256_file(target_paths[donor_id]),
                        "intended_mask": sha256_file(intended_paths[source_id]),
                        "effective_mask": sha256_file(effective_path),
                    },
                    "edit_statistics": stats,
                    "source_provenance": {
                        "source_mask_sha256": sha256_file(source_bundle / str(row["mask"])),
                    },
                }
            )

    manifest = {
        "schema_version": 1,
        "phase": "prepare-cocoglide-test-fpi-pii",
        "seed": args.seed,
        "source_bundle_argument": str(args.source_bundle),
        "source_bundle_manifest_sha256": sha256_file(source_manifest_path),
        "cohort": {
            "selection": (
                "all 80 frozen CocoGlide held-out test sources; smoke may be "
                "truncated only with --max-targets"
            ),
            "n_targets": len(rows),
            "n_samples": len(samples),
            "methods": list(METHODS),
            "same_target_donor_mask_across_methods": True,
        },
        "implementations": {
            "fpi": {
                "name": "Foreign Patch Interpolation",
                "definition": "linear target/donor interpolation inside the intended mask",
                "alpha_range": list(FPI_ALPHA_RANGE),
                "alpha_sampling": "one deterministic SHA256-derived draw per target",
            },
            "pii": {
                "name": "Poisson Image Interpolation",
                "many_tasks_revision": MANY_TASKS_REVISION,
                "dependency": f"pie-torch=={PIE_TORCH_VERSION}",
                "pie_torch_wheel_sha256": PIE_TORCH_WHEEL_SHA256,
                "solver": "blend_dst_numpy with mixed gradients",
                "license": "MIT, Copyright (c) 2022 Matthew Baugh",
            },
        },
        "mask_protocol": {
            "intended": (
                "the original CocoGlide edit mask, reused only as generation "
                "geometry and evaluation sensitivity mask"
            ),
            "effective_primary": "any RGB channel differs after uint8 quantization",
            "inference_access": "neither TRAIL nor DetectiveSAMv2 accepts or opens masks",
        },
        "samples": samples,
        "command": command_text(),
    }
    write_json(output / "manifest.json", manifest)
    portable = [
        {
            "sample_id": row["sample_id"],
            "source_id": row["target_source_id"],
            "split": "test",
            "image": row["files"]["edit"],
            "real_image": row["files"]["real"],
            "mask": row["files"]["effective_mask"],
            "edit_type": row["method"],
            "donor_source_id": row["donor_source_id"],
        }
        for row in samples
    ]
    with (output / "manifest.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(portable[0]))
        writer.writeheader()
        writer.writerows(portable)
    (output / "reproduction.txt").write_text(
        "Frozen non-AI edit cohort generation.\n\n"
        f"python: {sys.version.split()[0]}\nplatform: {platform.platform()}\n"
        f"command:\n  {command_text()}\n\n"
        "Dependency contract: pie-torch==0.0.1 (wheel SHA256 "
        f"{PIE_TORCH_WHEEL_SHA256}).\n"
    )
    artifact_paths.extend(
        (output / "manifest.json", output / "manifest.csv", output / "reproduction.txt")
    )
    write_checksums(output, artifact_paths)
    print(
        json.dumps(
            {
                "output": str(output),
                "targets": len(rows),
                "samples": len(samples),
                "methods": list(METHODS),
            }
        ),
        flush=True,
    )


def self_test() -> None:
    donors = donor_indices(80)
    assert len(set(donors.tolist())) == 80
    assert not np.any(donors == np.arange(80))
    target = np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
    donor = np.full_like(target, 200)
    mask = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=bool)
    mask[100:140, 150:210] = True
    fpi = foreign_patch_interpolation(target, donor, mask, 0.5)
    assert np.all(fpi[mask] == 100) and not np.any(fpi[~mask])
    stats = change_statistics(target, fpi, mask)
    assert stats["effective_mask"].sum() == mask.sum()
    row_slice, column_slice = mask_bbox_with_guard(mask)
    assert (row_slice.start, row_slice.stop, column_slice.start, column_slice.stop) == (
        100,
        142,
        150,
        212,
    )
    assert fpi_alpha("123") == fpi_alpha("123")
    print("FPI/PII cohort pure-function self-tests passed", flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_parser = commands.add_parser("prepare")
    prepare_parser.add_argument("--source-bundle", type=Path, required=True)
    prepare_parser.add_argument("--output", type=Path, required=True)
    prepare_parser.add_argument("--seed", type=int, default=SEED)
    prepare_parser.add_argument("--max-targets", type=int)
    prepare_parser.set_defaults(function=prepare)
    test_parser = commands.add_parser("self-test")
    test_parser.set_defaults(function=lambda _args: self_test())
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.function(args)


if __name__ == "__main__":
    main()
