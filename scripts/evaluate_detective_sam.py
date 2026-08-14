#!/usr/bin/env python3
"""Evaluate DetectiveSAMv2 probability maps on the matched 28x28 patch grid."""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path

import numpy as np

from trail.core import patch_labels
from trail.data import (
    load_mask,
    read_manifest,
    resolve_relative,
    sha256_file,
    write_csv,
    write_json,
)
from trail.metrics import average_precision, bootstrap_mean, dice, iou, oracle_dice, rank_auc


def metric_summary(values: list[float]) -> dict[str, float | int]:
    array = np.asarray(values, dtype=np.float64)
    array = array[np.isfinite(array)]
    mean, low, high = bootstrap_mean(array)
    return {"n": int(array.size), "mean": mean, "ci_low": low, "ci_high": high}


def source_means(rows: list[dict[str, object]], field: str) -> list[float]:
    grouped: dict[str, list[float]] = {}
    for row in rows:
        grouped.setdefault(str(row["source_id"]), []).append(float(row[field]))
    return [float(np.nanmean(values)) for values in grouped.values()]


def validate_run(
    run: dict[str, object],
    manifest: dict[str, dict[str, str]],
    manifest_path: Path,
    run_dir: Path,
    threshold: float,
) -> list[tuple[dict[str, object], dict[str, str], Path]]:
    """Validate mask-blind run provenance before creating evaluation output."""
    if run.get("manifest_sha256") != sha256_file(manifest_path):
        raise RuntimeError("Detective SAM run does not match the supplied manifest")
    if run.get("mask_blind_inference") is not True:
        raise RuntimeError("Detective SAM run does not declare mask-blind inference")
    try:
        run_threshold = float(run["threshold"])
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError("Detective SAM run has no valid threshold") from exc
    if run_threshold != float(threshold):
        raise RuntimeError(
            f"Detective SAM run threshold differs from evaluation: {run_threshold} != {threshold}"
        )
    image_column = run.get("image_column")
    if not isinstance(image_column, str) or not image_column:
        raise RuntimeError("Detective SAM run has no image-column provenance")
    records = run.get("records")
    if not isinstance(records, list) or not records:
        raise RuntimeError("Detective SAM run has no inference records")

    validated = []
    seen: set[str] = set()
    for raw_record in records:
        if not isinstance(raw_record, dict):
            raise RuntimeError("Detective SAM run contains a malformed record")
        record = raw_record
        sample_id = str(record.get("sample_id", ""))
        if not sample_id:
            raise RuntimeError("Detective SAM run record has no sample ID")
        if sample_id in seen:
            raise RuntimeError(f"duplicate sample in Detective SAM run: {sample_id}")
        seen.add(sample_id)
        if sample_id not in manifest:
            raise RuntimeError(f"Detective SAM sample is absent from manifest: {sample_id}")
        row = manifest[sample_id]
        for field in ("source_id", "split"):
            if str(record.get(field)) != row[field]:
                raise RuntimeError(f"Detective SAM {field} differs for {sample_id}")
        if str(record.get("image")) != row.get(image_column):
            raise RuntimeError(f"Detective SAM image provenance differs for {sample_id}")
        if record.get("mask_read_during_inference") is not False:
            raise RuntimeError(f"Detective SAM mask-blind record is invalid for {sample_id}")
        checksum = record.get("sha256")
        if not isinstance(checksum, str) or not checksum:
            raise RuntimeError(f"Detective SAM checksum is missing for {sample_id}")
        probability = record.get("probability")
        if not isinstance(probability, str) or not probability:
            raise RuntimeError(f"Detective SAM probability path is missing for {sample_id}")
        probability_path = resolve_relative(run_dir, probability)
        if sha256_file(probability_path) != checksum:
            raise RuntimeError(f"baseline artifact checksum mismatch: {probability_path.name}")
        validated.append((record, row, probability_path))
    return validated


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()
    manifest_path = args.manifest.expanduser().resolve()
    data_root = args.data_root.expanduser().resolve()
    run_dir = args.run_dir.expanduser().resolve()
    manifest = {row["sample_id"]: row for row in read_manifest(manifest_path)}
    run = json.loads((run_dir / "run.json").read_text())
    validated = validate_run(run, manifest, manifest_path, run_dir, args.threshold)
    output = args.output.expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise RuntimeError(f"refusing to overwrite non-empty directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    import cv2

    results = []
    for _record, row, probability_path in validated:
        probability = np.load(probability_path, allow_pickle=False)["probability"].astype(
            np.float32
        )
        resized = cv2.resize(probability, (448, 448), interpolation=cv2.INTER_LINEAR)
        patch_scores = resized.reshape(28, 16, 28, 16).mean((1, 3))
        mask = load_mask(resolve_relative(data_root, row["mask"]))
        labels, valid = patch_labels(mask, (28, 28))
        labels = labels[valid]
        scores = patch_scores[valid]
        oracle, oracle_threshold = oracle_dice(labels, scores)
        result = {
            "sample_id": row["sample_id"],
            "source_id": row["source_id"],
            "split": row["split"],
            "auroc": rank_auc(labels, scores),
            "auprc": average_precision(labels, scores),
            "dice": dice(labels, scores, args.threshold),
            "iou": iou(labels, scores, args.threshold),
            "oracle_dice": oracle,
            "oracle_threshold": oracle_threshold,
        }
        for field in ("condition", "regime", "edit_type", "generator", "mask_type"):
            if row.get(field):
                result[field] = row[field]
        results.append(result)
    write_csv(output / "per_image.csv", results)
    write_json(
        output / "summary.json",
        {
            "schema_version": 1,
            "threshold": args.threshold,
            "n": len(results),
            "metrics": {
                field: {
                    "image_macro": metric_summary([float(row[field]) for row in results]),
                    "source_macro": metric_summary(source_means(results, field)),
                }
                for field in ("auroc", "auprc", "dice", "iou", "oracle_dice")
            },
        },
    )
    command = shlex.join(["python", "scripts/evaluate_detective_sam.py", *sys.argv[1:]])
    (output / "reproduction.txt").write_text(
        "Matched-grid Detective SAM evaluation.\n\nCommand:\n  " + command + "\n"
    )


if __name__ == "__main__":
    main()
