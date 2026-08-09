#!/usr/bin/env python3
"""Prepare the pinned 400-source CocoGlide paper cohort."""

from __future__ import annotations

import argparse
import csv
import io
from pathlib import Path

import numpy as np
from PIL import Image

from trail.data import sha256_file, write_csv, write_json

DATASET = "nebula/CocoGlide"
REVISION = "275f045df7caa2544dd28de7fa86b044ab661bd0"
PARQUET_FILE = "data/glide-00000-of-00001.parquet"
PARQUET_SHA256 = "b3840c275aab610036208cdf922c42592b3ee3d558e966b7533cdd8d4c469caf"
IMAGE_SIZE = 448


def decode(payload: object) -> Image.Image:
    if hasattr(payload, "convert"):
        return payload.copy()  # type: ignore[union-attr]
    if isinstance(payload, dict) and payload.get("bytes") is not None:
        image = Image.open(io.BytesIO(payload["bytes"]))
    elif isinstance(payload, dict) and payload.get("path"):
        image = Image.open(payload["path"])
    else:
        raise ValueError(f"unsupported image payload: {type(payload)}")
    image.load()
    return image


def resized_rgb(payload: object) -> np.ndarray:
    return np.asarray(
        decode(payload).convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BICUBIC),
        dtype=np.uint8,
    ).copy()


def resized_mask(payload: object) -> np.ndarray:
    image = decode(payload).convert("L").resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.NEAREST)
    return np.asarray(image, dtype=np.uint8) > 127


def save_png(path: Path, value: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    output = value.astype(np.uint8) * 255 if value.dtype == bool else value.astype(np.uint8)
    Image.fromarray(output).save(path, format="PNG", optimize=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, default=Path("data/splits/cocoglide_400.csv"))
    parser.add_argument("--parquet", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise RuntimeError(f"refusing to overwrite non-empty directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    if args.parquet:
        parquet = args.parquet.expanduser().resolve()
    else:
        from huggingface_hub import hf_hub_download

        parquet = Path(
            hf_hub_download(
                repo_id=DATASET,
                filename=PARQUET_FILE,
                repo_type="dataset",
                revision=REVISION,
            )
        )
    if sha256_file(parquet) != PARQUET_SHA256:
        raise RuntimeError("CocoGlide parquet checksum does not match the paper snapshot")
    import datasets

    dataset = datasets.load_dataset("parquet", data_files=str(parquet), split="train")
    undecoded = datasets.Image(decode=False)
    dataset = dataset.cast_column("image", undecoded).cast_column("mask", undecoded)
    with args.cohort.open(newline="") as handle:
        cohort = list(csv.DictReader(handle))
    if len(cohort) != 400:
        raise RuntimeError(f"expected 400 frozen cohort rows, found {len(cohort)}")
    manifest = []
    assets = output / "assets"
    for row in cohort:
        source_id = row["source_id"]
        real_row = dataset[int(row["real_index"])]
        fake_row = dataset[int(row["fake_index"])]
        if str(real_row["key"]) != row["real_key"] or str(fake_row["key"]) != row["fake_key"]:
            raise RuntimeError(f"dataset row identity changed for source {source_id}")
        real = resized_rgb(real_row["image"])
        raw_fake = resized_rgb(fake_row["image"])
        mask = resized_mask(fake_row["mask"])
        fake = real.copy()
        fake[mask] = raw_fake[mask]
        stem = f"{int(row['selection_rank']):03d}_{source_id}"
        fake_path = assets / f"{stem}_fake.png"
        real_path = assets / f"{stem}_real.png"
        mask_path = assets / f"{stem}_mask.png"
        save_png(fake_path, fake)
        save_png(real_path, real)
        save_png(mask_path, mask)
        manifest.append(
            {
                "sample_id": source_id,
                "source_id": source_id,
                "split": row["split"],
                "image": fake_path.relative_to(output).as_posix(),
                "real_image": real_path.relative_to(output).as_posix(),
                "mask": mask_path.relative_to(output).as_posix(),
                "selection_rank": row["selection_rank"],
                "dev_fold": row["dev_fold"],
                "category": row["category"],
            }
        )
    write_csv(output / "manifest.csv", manifest)
    write_json(
        output / "provenance.json",
        {
            "schema_version": 1,
            "dataset": DATASET,
            "revision": REVISION,
            "parquet_file": PARQUET_FILE,
            "parquet_sha256": PARQUET_SHA256,
            "cohort_sha256": sha256_file(args.cohort),
            "count": len(manifest),
            "preprocessing": {
                "image": "Pillow RGB bicubic resize to 448x448",
                "mask": "Pillow nearest resize to 448x448 and threshold above 127",
                "canonical_fake": "edited pixels inside mask and exact real pixels outside",
            },
        },
    )
    (output / "reproduction.txt").write_text(
        "Prepared from the pinned public CocoGlide parquet and data/splits/cocoglide_400.csv.\n"
    )
    print(f"prepared {len(manifest)} CocoGlide samples at {output}")


if __name__ == "__main__":
    main()
