"""Portable manifest and image helpers."""

from __future__ import annotations

import csv
import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .core import IMAGE_SIZE

REQUIRED_COLUMNS = ("sample_id", "source_id", "split", "image", "mask")


def comma_strings(value: str) -> list[str]:
    """Parse a comma-separated CLI value, trimming whitespace and empty fields."""
    return [part.strip() for part in value.split(",") if part.strip()]


def select_manifest_splits(
    rows: Sequence[dict[str, str]], splits: Sequence[str]
) -> list[dict[str, str]]:
    """Select manifest rows from explicit splits and fail if none remain."""
    allowed = {str(split).strip() for split in splits if str(split).strip()}
    if not allowed:
        raise ValueError("at least one split is required")
    selected = [row for row in rows if row.get("split") in allowed]
    if not selected:
        raise RuntimeError(f"the requested splits are empty: {','.join(sorted(allowed))}")
    return selected


def read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"manifest is empty: {path}")
    missing = [name for name in REQUIRED_COLUMNS if name not in rows[0]]
    if missing:
        raise ValueError(f"manifest lacks columns: {missing}")
    identifiers = [row["sample_id"] for row in rows]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("sample_id values must be unique")
    return rows


def resolve_relative(root: Path, value: str) -> Path:
    relative = Path(value)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"manifest paths must be safe and relative: {value}")
    path = (root / relative).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def load_rgb(path: Path, image_size: int = IMAGE_SIZE) -> np.ndarray:
    with Image.open(path) as handle:
        image = handle.convert("RGB").resize((image_size, image_size), Image.Resampling.BICUBIC)
        return np.asarray(image, dtype=np.uint8).copy()


def load_mask(path: Path, image_size: int = IMAGE_SIZE) -> np.ndarray:
    with Image.open(path) as handle:
        image = handle.convert("L").resize((image_size, image_size), Image.Resampling.NEAREST)
        return np.asarray(image, dtype=np.uint8) > 127


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise ValueError("cannot write an empty CSV")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()
