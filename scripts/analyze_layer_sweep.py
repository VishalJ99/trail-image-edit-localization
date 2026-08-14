#!/usr/bin/env python3
"""Select a layer on development data and evaluate the frozen test split."""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path

import numpy as np

from trail.core import median3, patch_labels
from trail.data import (
    load_mask,
    read_manifest,
    resolve_relative,
    sha256_file,
    write_csv,
    write_json,
)
from trail.metrics import (
    ImageScores,
    average_precision,
    bootstrap_mean,
    dice,
    oracle_dice,
    rank_auc,
    tune_threshold,
)

BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 20260804


def load_run(root: Path) -> tuple[dict[str, object], dict[str, dict[str, object]]]:
    run = json.loads((root / "run.json").read_text())
    records = {str(row["sample_id"]): row for row in run["records"]}
    if len(records) != len(run["records"]):
        raise RuntimeError("run contains duplicate samples")
    return run, records


def load_maps(root: Path, record: dict[str, object]) -> np.ndarray:
    path = resolve_relative(root, str(record["file"]))
    if sha256_file(path) != record["sha256"]:
        raise RuntimeError(f"run artifact checksum mismatch: {path.name}")
    return median3(np.load(path, allow_pickle=False)["scores"])


def finite_mean(values: list[float]) -> float:
    array = np.asarray(values, dtype=np.float64)
    array = array[np.isfinite(array)]
    return float(array.mean()) if array.size else float("nan")


def choose_layer(rows: list[dict[str, object]], layers: list[int]) -> int:
    scores = {
        layer: finite_mean([float(row["fake_auroc"]) for row in rows if int(row["layer"]) == layer])
        for layer in layers
    }
    return max(layers, key=lambda layer: (scores[layer], layer))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--fake-run", type=Path, required=True)
    parser.add_argument("--real-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    manifest_rows = read_manifest(args.manifest)
    manifest = {row["sample_id"]: row for row in manifest_rows}
    fake_run, fake_records = load_run(args.fake_run)
    real_run, real_records = load_run(args.real_run)
    manifest_sha256 = sha256_file(args.manifest)
    if fake_run.get("manifest_sha256") != manifest_sha256:
        raise RuntimeError("fake run does not match the supplied manifest")
    if real_run.get("manifest_sha256") != manifest_sha256:
        raise RuntimeError("real run does not match the supplied manifest")
    if fake_run.get("configuration") != real_run.get("configuration"):
        raise RuntimeError("fake and real run configurations differ")
    if fake_records.keys() != real_records.keys():
        raise RuntimeError("fake and real run samples differ")
    layers = [int(value) for value in fake_run["model"]["layers"]]
    if layers != [int(value) for value in real_run["model"]["layers"]]:
        raise RuntimeError("fake and real run layers differ")
    if fake_run["model"]["model_key"] != real_run["model"]["model_key"]:
        raise RuntimeError("fake and real run models differ")

    long_rows: list[dict[str, object]] = []
    for sample_id in sorted(fake_records):
        row = manifest[sample_id]
        fake_maps = load_maps(args.fake_run, fake_records[sample_id])
        real_maps = load_maps(args.real_run, real_records[sample_id])
        if fake_maps.shape != real_maps.shape or fake_maps.shape[0] != len(layers):
            raise RuntimeError(f"map shape mismatch for {sample_id}")
        mask = load_mask(resolve_relative(args.data_root, row["mask"]))
        labels, valid = patch_labels(mask, fake_maps.shape[-2:])
        for index, layer in enumerate(layers):
            long_rows.append(
                {
                    "sample_id": sample_id,
                    "source_id": row["source_id"],
                    "split": row["split"],
                    "dev_fold": row.get("dev_fold", ""),
                    "layer": layer,
                    "fake_auroc": rank_auc(labels[valid], fake_maps[index][valid]),
                    "real_auroc": rank_auc(labels[valid], real_maps[index][valid]),
                }
            )

    development = [row for row in long_rows if row["split"] in {"train", "val"}]
    test = [row for row in long_rows if row["split"] == "test"]
    selected_layer = choose_layer(development, layers)
    folds = sorted({str(row["dev_fold"]) for row in development if str(row["dev_fold"])})
    cv_layers = [
        choose_layer([row for row in development if str(row["dev_fold"]) != fold], layers)
        for fold in folds
    ]

    curves = []
    for layer in layers:
        dev_layer = [row for row in development if int(row["layer"]) == layer]
        test_layer = [row for row in test if int(row["layer"]) == layer]
        curves.append(
            {
                "layer": layer,
                "depth_fraction": layer / max(layers),
                "dev_fake_auroc": finite_mean([float(row["fake_auroc"]) for row in dev_layer]),
                "dev_real_auroc": finite_mean([float(row["real_auroc"]) for row in dev_layer]),
                "dev_paired_delta": finite_mean(
                    [float(row["fake_auroc"]) - float(row["real_auroc"]) for row in dev_layer]
                ),
                "test_fake_auroc": finite_mean([float(row["fake_auroc"]) for row in test_layer]),
                "test_real_auroc": finite_mean([float(row["real_auroc"]) for row in test_layer]),
                "test_paired_delta": finite_mean(
                    [float(row["fake_auroc"]) - float(row["real_auroc"]) for row in test_layer]
                ),
            }
        )

    layer_index = layers.index(selected_layer)
    fit_images = []
    selected_values: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for sample_id in sorted(fake_records):
        row = manifest[sample_id]
        fake_map = load_maps(args.fake_run, fake_records[sample_id])[layer_index]
        real_map = load_maps(args.real_run, real_records[sample_id])[layer_index]
        mask = load_mask(resolve_relative(args.data_root, row["mask"]))
        labels, valid = patch_labels(mask, fake_map.shape)
        labels = labels[valid]
        fake_scores = fake_map[valid]
        real_scores = real_map[valid]
        selected_values[sample_id] = (labels, fake_scores, real_scores)
        if row["split"] in {"train", "val"}:
            fit_images.append(
                ImageScores(
                    sample_id,
                    row["source_id"],
                    row["split"],
                    labels,
                    fake_scores,
                )
            )
    threshold, fit_dice = tune_threshold(fit_images)
    per_image = []
    for sample_id, (labels, fake_scores, real_scores) in selected_values.items():
        row = manifest[sample_id]
        if row["split"] != "test":
            continue
        oracle, oracle_threshold = oracle_dice(labels, fake_scores)
        per_image.append(
            {
                "sample_id": sample_id,
                "source_id": row["source_id"],
                "fake_auroc": rank_auc(labels, fake_scores),
                "real_auroc": rank_auc(labels, real_scores),
                "fake_minus_real_auroc": (
                    rank_auc(labels, fake_scores) - rank_auc(labels, real_scores)
                ),
                "fake_auprc": average_precision(labels, fake_scores),
                "fixed_dice": dice(labels, fake_scores, threshold),
                "oracle_dice": oracle,
                "oracle_threshold": oracle_threshold,
            }
        )

    output = args.output.expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise RuntimeError(f"refusing to overwrite non-empty directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "layer_curves.csv", curves)
    write_csv(output / "selected_test_per_image.csv", per_image)
    fake_values = np.asarray([float(row["fake_auroc"]) for row in per_image])
    gaps = np.asarray([float(row["fake_minus_real_auroc"]) for row in per_image])
    if not np.isfinite(fake_values).all() or not np.isfinite(gaps).all():
        raise RuntimeError("model-family paper intervals require complete finite test metrics")
    fake_mean, fake_low, fake_high = bootstrap_mean(
        fake_values, draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED
    )
    gap, low, high = bootstrap_mean(gaps, draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED)
    write_json(
        output / "summary.json",
        {
            "schema_version": 1,
            "model": fake_run["model"],
            "selected_layer": selected_layer,
            "cv_selected_layers": cv_layers,
            "selection": "maximum development macro image AUROC",
            "median3": True,
            "threshold": threshold,
            "threshold_fit_macro_dice": fit_dice,
            "test_n": len(per_image),
            "test_fake_auroc": fake_mean,
            "test_fake_auroc_ci_low": fake_low,
            "test_fake_auroc_ci_high": fake_high,
            "test_real_auroc": finite_mean([float(row["real_auroc"]) for row in per_image]),
            "test_fake_minus_real_auroc": {
                "mean": gap,
                "ci_low": low,
                "ci_high": high,
                "bootstrap_draws": BOOTSTRAP_DRAWS,
                "bootstrap_unit": "source",
            },
            "bootstrap": {
                "draws": BOOTSTRAP_DRAWS,
                "seed": BOOTSTRAP_SEED,
                "unit": "source",
                "shared_resamples_for_fake_and_paired_gap": True,
            },
        },
    )
    command = shlex.join(["python", "scripts/analyze_layer_sweep.py", *sys.argv[1:]])
    (output / "reproduction.txt").write_text(
        "All-layer development selection and frozen test evaluation.\n\nCommand:\n  "
        + command
        + "\n"
    )


if __name__ == "__main__":
    main()
