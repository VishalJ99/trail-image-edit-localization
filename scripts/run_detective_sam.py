#!/usr/bin/env python3
"""Run mask-blind DetectiveSAMv2 inference on a portable TRAIL manifest."""

from __future__ import annotations

import argparse
import csv
import json
import shlex
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from trail.data import comma_strings, select_manifest_splits, sha256_file

REVISION = "0fe19cecbfa8363875a45791bda312999aade9a0"
CHECKPOINT_SHA256 = "6a5308f624995a6cb6ecc274f19a770d10fc393ab6c600456626fd24951b6f26"
SAM2_SHA256 = "a2345aede8715ab1d5d31b4a509fb160c5a4af1970f199d9054ccfb746c004c5"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--image-column", default="image")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--splits", type=comma_strings, default=comma_strings("test"))
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--max-samples", type=int)
    args = parser.parse_args()
    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError("require 0 <= shard-index < num-shards")
    manifest_path = args.manifest.expanduser().resolve()
    data_root = args.data_root.expanduser().resolve()
    repo = args.repo.expanduser().resolve()
    observed_revision = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()
    if observed_revision != REVISION:
        raise RuntimeError(f"Detective SAM revision changed: {observed_revision} != {REVISION}")
    expected_files = {
        repo / "checkpoints/detective_sam_v2.pth": CHECKPOINT_SHA256,
        repo / "sam2configs/sam2.1_hiera_base_plus.pt": SAM2_SHA256,
    }
    for path, expected in expected_files.items():
        if not path.is_file() or sha256_file(path) != expected:
            raise RuntimeError(f"Detective SAM asset checksum mismatch: {path.name}")
    sys.path.insert(0, str(repo))
    from detectivesam_inference.dataset import prepare_sample
    from detectivesam_inference.runtime import DetectiveSAMRunner

    with manifest_path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    rows = select_manifest_splits(rows, args.splits)
    rows = [row for index, row in enumerate(rows) if index % args.num_shards == args.shard_index]
    if args.max_samples is not None:
        rows = rows[: args.max_samples]
    if not rows:
        raise RuntimeError("the requested split/shard is empty")
    output = args.output.expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise RuntimeError(f"refusing to overwrite non-empty directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    runner = DetectiveSAMRunner(checkpoint_path="detective_sam_v2", device=args.device)
    records = []
    started = time.time()
    for index, row in enumerate(rows, start=1):
        relative = Path(row[args.image_column])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"manifest path is not safe and relative: {relative}")
        image_path = data_root / relative
        sample = prepare_sample(
            source_path=image_path,
            target_path=image_path,
            mask_path=None,
            img_size=runner.config.img_size,
            perturbation_type=runner.config.perturbation_type,
            perturbation_intensity=runner.config.perturbation_intensity,
        )
        if sample.mask is not None or sample.mask_path is not None:
            raise RuntimeError("mask-blind inference invariant was violated")
        prediction = runner.predict_sample(sample, threshold=args.threshold)
        filename = f"{index:05d}_probability.npz"
        np.savez_compressed(
            output / filename,
            probability=prediction.probability.astype(np.float16),
        )
        records.append(
            {
                "sample_id": row["sample_id"],
                "source_id": row["source_id"],
                "split": row["split"],
                "image": row[args.image_column],
                "probability": filename,
                "sha256": sha256_file(output / filename),
                "mask_read_during_inference": False,
            }
        )
        print(f"[{index}/{len(rows)}] {row['sample_id']}", flush=True)
    manifest = {
        "schema_version": 1,
        "method": "DetectiveSAMv2",
        "official_repository": "https://huggingface.co/Gertlek/DetectiveSAMv2",
        "official_revision": REVISION,
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "sam2_checkpoint_sha256": SAM2_SHA256,
        "mask_blind_inference": True,
        "manifest_sha256": sha256_file(manifest_path),
        "image_column": args.image_column,
        "selected_splits": args.splits,
        "threshold": args.threshold,
        "shard": {"index": args.shard_index, "count": args.num_shards},
        "seconds": time.time() - started,
        "records": records,
    }
    (output / "run.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    command = shlex.join(["python", "scripts/run_detective_sam.py", *sys.argv[1:]])
    (output / "reproduction.txt").write_text(
        "Mask-blind Detective SAM inference.\n\nCommand:\n  " + command + "\n"
    )


if __name__ == "__main__":
    main()
