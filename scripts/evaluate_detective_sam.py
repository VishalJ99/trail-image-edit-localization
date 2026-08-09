#!/usr/bin/env python3
"""Evaluate DetectiveSAMv2 probability maps on the matched 28x28 patch grid."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from trail.core import patch_labels
from trail.data import load_mask, resolve_relative, sha256_file, write_csv, write_json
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()
    with args.manifest.open(newline="") as handle:
        manifest = {row["sample_id"]: row for row in csv.DictReader(handle)}
    run = json.loads((args.run_dir / "run.json").read_text())
    output = args.output.expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise RuntimeError(f"refusing to overwrite non-empty directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    results = []
    for record in run["records"]:
        row = manifest[record["sample_id"]]
        probability_path = resolve_relative(args.run_dir, record["probability"])
        if sha256_file(probability_path) != record["sha256"]:
            raise RuntimeError(f"baseline artifact checksum mismatch: {probability_path.name}")
        probability = np.load(probability_path, allow_pickle=False)["probability"].astype(
            np.float32
        )
        resized = cv2.resize(probability, (448, 448), interpolation=cv2.INTER_LINEAR)
        patch_scores = resized.reshape(28, 16, 28, 16).mean((1, 3))
        mask = load_mask(resolve_relative(args.data_root, row["mask"]))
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


if __name__ == "__main__":
    main()
