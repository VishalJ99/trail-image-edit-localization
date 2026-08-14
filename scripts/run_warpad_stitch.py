#!/usr/bin/env python3
"""Run the fixed WaRPAD-style 4x4 crop-CLS localization adaptation."""

from __future__ import annotations

import argparse
import csv
import json
import shlex
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from trail.core import IMAGENET_MEAN, IMAGENET_STD, as_float_rgb, haar_attenuate
from trail.data import comma_strings, resolve_relative, select_manifest_splits, sha256_file

REPOSITORY = "facebookresearch/dinov2:7764ea0f912e53c92e82eb78a2a1631e92725fc8"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--image-column", default="image")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--pair-batch", type=int, default=4)
    parser.add_argument("--splits", type=comma_strings, default=comma_strings("test"))
    parser.add_argument("--max-samples", type=int)
    args = parser.parse_args()
    manifest_path = args.manifest.expanduser().resolve()
    data_root = args.data_root.expanduser().resolve()
    with manifest_path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    rows = select_manifest_splits(rows, args.splits)
    if args.max_samples is not None:
        rows = rows[: args.max_samples]
    if not rows:
        raise RuntimeError("the requested split selection is empty")

    import torch
    import torch.nn.functional as functional

    device = torch.device(args.device)
    model = (
        torch.hub.load(
            REPOSITORY,
            "dinov2_vitl14",
            pretrained=True,
            trust_repo=True,
            verbose=False,
        )
        .to(device)
        .eval()
    )
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    output = args.output.expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise RuntimeError(f"refusing to overwrite non-empty directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)

    def cls_drift(clean: list[np.ndarray], changed: list[np.ndarray]) -> np.ndarray:
        pieces = []
        for start in range(0, len(clean), args.pair_batch):
            left = clean[start : start + args.pair_batch]
            right = changed[start : start + args.pair_batch]
            values = np.stack([as_float_rgb(image) for image in [*left, *right]])
            batch = torch.from_numpy(values).to(device).permute(0, 3, 1, 2).contiguous()
            batch = (batch - mean) / std
            with torch.inference_mode():
                features = model.forward_features(batch)["x_norm_clstoken"]
            features = functional.normalize(features.float(), dim=-1)
            count = len(left)
            drift = 1.0 - (features[:count] * features[count:]).sum(-1).clamp(-1.0, 1.0)
            pieces.append(drift.cpu().numpy())
        return np.concatenate(pieces).reshape(4, 4).astype(np.float32)

    records = []
    for index, row in enumerate(rows, start=1):
        with Image.open(resolve_relative(data_root, row[args.image_column])) as handle:
            image = np.asarray(
                handle.convert("RGB").resize((896, 896), Image.Resampling.BICUBIC),
                dtype=np.uint8,
            )
        clean = [
            image[r * 224 : (r + 1) * 224, c * 224 : (c + 1) * 224]
            for r in range(4)
            for c in range(4)
        ]
        changed = [haar_attenuate(crop, alpha=0.1) for crop in clean]
        scores = cls_drift(clean, changed)
        pixels = np.asarray(
            [
                np.sqrt(np.mean((as_float_rgb(a) - as_float_rgb(b)) ** 2))
                for a, b in zip(clean, changed, strict=True)
            ],
            dtype=np.float32,
        ).reshape(4, 4)
        filename = f"{index:05d}.npz"
        np.savez_compressed(
            output / filename,
            scores=scores[None],
            pixel_rms=pixels,
            layers=np.asarray([24], dtype=np.int64),
            config_id=np.asarray("warpad-stitch__haar-0.1"),
        )
        records.append(
            {
                "sample_id": row["sample_id"],
                "source_id": row["source_id"],
                "split": row["split"],
                "file": filename,
                "sha256": sha256_file(output / filename),
            }
        )
        print(f"[{index}/{len(rows)}] {row['sample_id']}", flush=True)
    run = {
        "schema_version": 1,
        "method": "WaRPAD-stitch",
        "mask_blind_inference": True,
        "manifest_sha256": sha256_file(manifest_path),
        "image_column": args.image_column,
        "selected_splits": args.splits,
        "model": {
            "model_key": "dinov2_vitl14",
            "revision": REPOSITORY,
            "layers": [24],
            "patch_size": 224,
            "readout": "final normalized CLS per non-overlapping crop",
            "frozen": True,
        },
        "configuration": {
            "id": "warpad-stitch__haar-0.1",
            "image_size": 896,
            "crop_size": 224,
            "grid_size": 4,
            "haar_alpha": 0.1,
        },
        "records": records,
    }
    (output / "run.json").write_text(json.dumps(run, indent=2, sort_keys=True) + "\n")
    command = shlex.join(["python", "scripts/run_warpad_stitch.py", *sys.argv[1:]])
    (output / "reproduction.txt").write_text(
        "Mask-blind WaRPAD-stitch inference.\n\nCommand:\n  " + command + "\n"
    )


if __name__ == "__main__":
    main()
