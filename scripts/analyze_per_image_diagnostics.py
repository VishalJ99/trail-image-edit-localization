#!/usr/bin/env python3
"""Rebuild the paper's CocoGlide per-image calibration diagnostics."""

from __future__ import annotations

import argparse
import csv
import json
import shlex
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from trail.core import median3, patch_coverage, patch_labels
from trail.data import (
    load_mask,
    read_manifest,
    resolve_relative,
    sha256_file,
    write_csv,
    write_json,
)
from trail.metrics import average_precision, bootstrap_mean, dice, oracle_dice, rank_auc

CSV_FIELDS = (
    "source_id",
    "selection_rank",
    "ours_auroc",
    "detectivesamv2_auroc",
    "auroc_gap_ours_minus_detectivesamv2",
    "ours_auprc",
    "detectivesamv2_auprc",
    "auprc_gap_ours_minus_detectivesamv2",
    "ours_fixed_dice",
    "detectivesamv2_fixed_dice",
    "dice_gap_ours_minus_detectivesamv2",
    "ours_oracle_threshold_diagnostic",
    "ours_oracle_dice",
    "ours_oracle_minus_fixed_dice",
    "mask_area_fraction",
    "patch_ceiling_pixel_dice",
)

TRAIL_ALIASES = {
    "auroc": ("auroc", "median_auroc"),
    "auprc": ("auprc", "median_auprc"),
    "dice": ("dice", "dice_at_frozen_dev_threshold"),
    "oracle_dice": ("oracle_dice", "ours_oracle_dice"),
    "oracle_threshold": ("oracle_threshold", "ours_oracle_threshold_diagnostic"),
}
DETECTIVE_SAM_ALIASES = {
    "auroc": ("auroc", "matched_patch_auroc"),
    "auprc": ("auprc", "matched_patch_auprc"),
    "dice": ("dice", "matched_patch_dice"),
}
PAPER_MODEL = "dinov3_vit7b16"
PAPER_LAYER = 36
PAPER_THRESHOLD = 0.0025980165154915157
PAPER_CONFIGURATION = {"family": "haar", "strength": 0.2, "application": "global"}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"CSV is empty: {path}")
    return rows


def row_identifier(row: Mapping[str, object]) -> str:
    value = row.get("sample_id") or row.get("source_id")
    if value in (None, ""):
        raise ValueError("evaluation row lacks sample_id and source_id")
    return str(value)


def index_rows(rows: Sequence[Mapping[str, object]]) -> dict[str, Mapping[str, object]]:
    indexed: dict[str, Mapping[str, object]] = {}
    for row in rows:
        identifier = row_identifier(row)
        if identifier in indexed:
            raise ValueError(f"duplicate evaluation row: {identifier}")
        indexed[identifier] = row
    return indexed


def metric_value(row: Mapping[str, object], aliases: Sequence[str]) -> float:
    for field in aliases:
        value = row.get(field)
        if value not in (None, ""):
            return float(value)
    raise ValueError(f"evaluation row lacks all metric fields {tuple(aliases)}")


def verify_metric(
    sample_id: str,
    name: str,
    observed: float,
    evaluation_row: Mapping[str, object],
    aliases: Sequence[str],
) -> None:
    expected = metric_value(evaluation_row, aliases)
    if not np.isclose(observed, expected, atol=1e-8, rtol=1e-7):
        raise RuntimeError(
            f"TRAIL {name} disagrees with its evaluation for {sample_id}: {observed} != {expected}"
        )


def validate_paper_contract(
    run: Mapping[str, object], evaluation: Mapping[str, object], split: str
) -> None:
    if split != "test":
        raise RuntimeError("paper diagnostics require the held-out test split")
    if run.get("mask_blind_inference") is not True:
        raise RuntimeError("TRAIL run is not marked mask-blind")
    if run.get("image_column") != "image":
        raise RuntimeError("paper diagnostics require edited-image inference")
    model = run.get("model")
    if not isinstance(model, Mapping) or model.get("model_key") != PAPER_MODEL:
        raise RuntimeError(f"paper diagnostics require model {PAPER_MODEL}")
    configuration = run.get("configuration")
    if not isinstance(configuration, Mapping):
        raise RuntimeError("TRAIL run lacks configuration metadata")
    observed = {key: configuration.get(key) for key in PAPER_CONFIGURATION}
    if observed != PAPER_CONFIGURATION:
        raise RuntimeError(f"paper diagnostics require configuration {PAPER_CONFIGURATION}")
    if int(evaluation.get("layer", -1)) != PAPER_LAYER:
        raise RuntimeError(f"paper diagnostics require layer {PAPER_LAYER}")
    if evaluation.get("median3") is not True:
        raise RuntimeError("paper diagnostics require reflect-padded median filtering")
    threshold = float(evaluation.get("threshold", "nan"))
    if not np.isclose(threshold, PAPER_THRESHOLD, atol=1e-15, rtol=0.0):
        raise RuntimeError(f"paper diagnostics require threshold {PAPER_THRESHOLD}")


def average_ranks(values: Sequence[float]) -> np.ndarray:
    """Return one-based average ranks with stable tie handling."""
    array = np.asarray(values, dtype=np.float64)
    order = np.argsort(array, kind="mergesort")
    sorted_values = array[order]
    ranks = np.empty(len(array), dtype=np.float64)
    start = 0
    while start < len(array):
        stop = start + 1
        while stop < len(array) and sorted_values[stop] == sorted_values[start]:
            stop += 1
        ranks[order[start:stop]] = 0.5 * ((start + 1) + stop)
        start = stop
    return ranks


def correlation(left: Sequence[float], right: Sequence[float]) -> dict[str, float | None]:
    x = np.asarray(left, dtype=np.float64)
    y = np.asarray(right, dtype=np.float64)
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return {"pearson": None, "spearman": None}
    return {
        "pearson": float(np.corrcoef(x, y)[0, 1]),
        "spearman": float(np.corrcoef(average_ranks(x), average_ranks(y))[0, 1]),
    }


def distribution(values: Sequence[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    array = array[np.isfinite(array)]
    if not len(array):
        raise ValueError("cannot summarize an empty metric")
    q1, median, q3 = np.quantile(array, (0.25, 0.5, 0.75))
    return {
        "mean": float(array.mean()),
        "median": float(median),
        "q1": float(q1),
        "q3": float(q3),
        "iqr": float(q3 - q1),
        "fraction_dice_lt_0p2": float(np.mean(array < 0.2)),
        "fraction_dice_lt_0p5": float(np.mean(array < 0.5)),
        "fraction_dice_ge_0p8": float(np.mean(array >= 0.8)),
    }


def patch_ceiling_pixel_dice(mask: np.ndarray, grid_shape: Sequence[int]) -> float:
    """Dice of the majority-labelled patch grid reconstructed at mask resolution."""
    truth = np.asarray(mask, dtype=bool)
    coverage = patch_coverage(truth, grid_shape)
    coarse = coverage >= 0.5
    row_repeat = truth.shape[0] // int(grid_shape[0])
    column_repeat = truth.shape[1] // int(grid_shape[1])
    reconstructed = np.repeat(np.repeat(coarse, row_repeat, axis=0), column_repeat, axis=1)
    denominator = int(truth.sum() + reconstructed.sum())
    if not denominator:
        return 1.0
    return float(2 * np.count_nonzero(truth & reconstructed) / denominator)


def diagnostic_row(
    manifest_row: Mapping[str, object],
    mask: np.ndarray,
    score_map: np.ndarray,
    trail_evaluation: Mapping[str, object],
    detective_sam_evaluation: Mapping[str, object],
    threshold: float,
) -> dict[str, object]:
    """Compute one paper-format row and audit it against the TRAIL evaluation."""
    sample_id = str(manifest_row["sample_id"])
    source_id = str(manifest_row["source_id"])
    if str(trail_evaluation.get("source_id", source_id)) != source_id:
        raise RuntimeError(f"TRAIL source mismatch for {sample_id}")
    if str(detective_sam_evaluation.get("source_id", source_id)) != source_id:
        raise RuntimeError(f"Detective SAM source mismatch for {sample_id}")

    scores = np.asarray(score_map, dtype=np.float32)
    labels, valid = patch_labels(mask, scores.shape)
    labels, scores = labels[valid], scores[valid]
    ours_auroc = rank_auc(labels, scores)
    ours_auprc = average_precision(labels, scores)
    ours_fixed_dice = dice(labels, scores, threshold)
    ours_oracle_dice, ours_oracle_threshold = oracle_dice(labels, scores)
    for name, observed in (
        ("auroc", ours_auroc),
        ("auprc", ours_auprc),
        ("dice", ours_fixed_dice),
        ("oracle_dice", ours_oracle_dice),
        ("oracle_threshold", ours_oracle_threshold),
    ):
        verify_metric(sample_id, name, observed, trail_evaluation, TRAIL_ALIASES[name])

    dsam_auroc = metric_value(detective_sam_evaluation, DETECTIVE_SAM_ALIASES["auroc"])
    dsam_auprc = metric_value(detective_sam_evaluation, DETECTIVE_SAM_ALIASES["auprc"])
    dsam_dice = metric_value(detective_sam_evaluation, DETECTIVE_SAM_ALIASES["dice"])
    mask_area = float(np.asarray(mask, dtype=bool).mean())
    if detective_sam_evaluation.get("mask_fraction") not in (None, ""):
        expected_area = float(detective_sam_evaluation["mask_fraction"])
        if not np.isclose(mask_area, expected_area, atol=1e-12, rtol=0):
            raise RuntimeError(f"mask area disagrees with Detective SAM for {sample_id}")

    result = {
        "source_id": source_id,
        "selection_rank": int(str(manifest_row["selection_rank"])),
        "ours_auroc": ours_auroc,
        "detectivesamv2_auroc": dsam_auroc,
        "auroc_gap_ours_minus_detectivesamv2": ours_auroc - dsam_auroc,
        "ours_auprc": ours_auprc,
        "detectivesamv2_auprc": dsam_auprc,
        "auprc_gap_ours_minus_detectivesamv2": ours_auprc - dsam_auprc,
        "ours_fixed_dice": ours_fixed_dice,
        "detectivesamv2_fixed_dice": dsam_dice,
        "dice_gap_ours_minus_detectivesamv2": ours_fixed_dice - dsam_dice,
        "ours_oracle_threshold_diagnostic": ours_oracle_threshold,
        "ours_oracle_dice": ours_oracle_dice,
        "ours_oracle_minus_fixed_dice": ours_oracle_dice - ours_fixed_dice,
        "mask_area_fraction": mask_area,
        "patch_ceiling_pixel_dice": patch_ceiling_pixel_dice(mask, score_map.shape),
    }
    return {field: result[field] for field in CSV_FIELDS}


def paired_interval(
    rows: Sequence[Mapping[str, object]], field: str, *, draws: int, seed: int
) -> dict[str, float]:
    values = np.asarray([float(row[field]) for row in rows], dtype=np.float64)
    mean, low, high = bootstrap_mean(values, draws=draws, seed=seed)
    return {"mean": mean, "ci_low": low, "ci_high": high}


def summarize_diagnostics(
    rows: Sequence[Mapping[str, object]],
    *,
    threshold: float,
    draws: int,
    seed: int,
    protocol: Mapping[str, object] | None = None,
    small_area_min: float = 0.02,
    small_area_max: float = 0.08,
    low_recovery_cutoff: float = 0.35,
) -> dict[str, object]:
    if not rows:
        raise ValueError("cannot summarize zero diagnostic rows")
    fields = {field: np.asarray([float(row[field]) for row in rows]) for field in CSV_FIELDS[2:]}
    paired = {
        "auroc_gap_ours_minus_detectivesamv2": paired_interval(
            rows,
            "auroc_gap_ours_minus_detectivesamv2",
            draws=draws,
            seed=seed,
        ),
        "auprc_gap_ours_minus_detectivesamv2": paired_interval(
            rows,
            "auprc_gap_ours_minus_detectivesamv2",
            draws=draws,
            seed=seed,
        ),
        "dice_gap_ours_minus_detectivesamv2": paired_interval(
            rows,
            "dice_gap_ours_minus_detectivesamv2",
            draws=draws,
            seed=seed,
        ),
        "oracle_minus_fixed_dice": paired_interval(
            rows,
            "ours_oracle_minus_fixed_dice",
            draws=draws,
            seed=seed,
        ),
        "ours_dice_win_rate": float(
            np.mean(fields["ours_fixed_dice"] > fields["detectivesamv2_fixed_dice"])
        ),
        "dice_correlation": correlation(
            fields["ours_fixed_dice"], fields["detectivesamv2_fixed_dice"]
        ),
        "auroc_gap_vs_dice_gap_correlation": correlation(
            fields["auroc_gap_ours_minus_detectivesamv2"],
            fields["dice_gap_ours_minus_detectivesamv2"],
        ),
        "ours_fixed_vs_oracle_dice_correlation": correlation(
            fields["ours_fixed_dice"], fields["ours_oracle_dice"]
        ),
        "ours_dice_vs_mask_area_correlation": correlation(
            fields["ours_fixed_dice"], fields["mask_area_fraction"]
        ),
    }

    thresholds = fields["ours_oracle_threshold_diagnostic"]
    threshold_diagnostic = {
        "minimum": float(thresholds.min()),
        "maximum": float(thresholds.max()),
        "below_frozen_threshold": int(np.count_nonzero(thresholds < threshold)),
        "above_frozen_threshold": int(np.count_nonzero(thresholds > threshold)),
        "equal_to_frozen_threshold": int(np.count_nonzero(thresholds == threshold)),
    }
    recovery = np.divide(
        fields["ours_oracle_dice"],
        fields["patch_ceiling_pixel_dice"],
        out=np.ones(len(rows), dtype=np.float64),
        where=fields["patch_ceiling_pixel_dice"] > 0,
    )
    low_recovery = recovery < low_recovery_cutoff
    in_small_area_band = (fields["mask_area_fraction"] >= small_area_min) & (
        fields["mask_area_fraction"] <= small_area_max
    )
    low_recovery_ids = [
        str(row["source_id"]) for row, selected in zip(rows, low_recovery, strict=True) if selected
    ]
    small_area_diagnostic = {
        "oracle_to_grid_ceiling_cutoff": low_recovery_cutoff,
        "small_area_fraction_min": small_area_min,
        "small_area_fraction_max": small_area_max,
        "low_recovery_images": int(low_recovery.sum()),
        "low_recovery_source_ids": low_recovery_ids,
        "small_area_band_images": int(in_small_area_band.sum()),
        "low_recovery_images_in_small_area_band": int((low_recovery & in_small_area_band).sum()),
        "other_small_area_band_images": int((~low_recovery & in_small_area_band).sum()),
        "all_low_recovery_images_in_small_area_band": bool(
            np.all(in_small_area_band[low_recovery])
        ),
    }

    auroc_gap = paired["auroc_gap_ours_minus_detectivesamv2"]
    auprc_gap = paired["auprc_gap_ours_minus_detectivesamv2"]
    dice_gap = paired["dice_gap_ours_minus_detectivesamv2"]
    dice_gap_magnitude = abs(float(dice_gap["mean"]))
    claim_test = {
        "supports_ranking_nearly_matched_while_fixed_threshold_overlap_is_worse": bool(
            float(auroc_gap["ci_low"]) <= 0 <= float(auroc_gap["ci_high"])
            and float(auprc_gap["ci_low"]) <= 0 <= float(auprc_gap["ci_high"])
            and not float(dice_gap["ci_low"]) <= 0 <= float(dice_gap["ci_high"])
            and abs(float(auroc_gap["mean"])) < dice_gap_magnitude
        ),
        "absolute_auroc_gap_to_dice_gap_ratio": (
            abs(float(auroc_gap["mean"])) / dice_gap_magnitude if dice_gap_magnitude else None
        ),
        "absolute_auprc_gap_to_dice_gap_ratio": (
            abs(float(auprc_gap["mean"])) / dice_gap_magnitude if dice_gap_magnitude else None
        ),
        "reason": (
            "Paired AUROC gap is small and its interval includes zero, while the paired "
            "Dice deficit is larger and its interval excludes zero. AUPRC is intermediate."
        ),
        "caveat": (
            "This supports a calibration/operating-point explanation, but does not prove "
            "the entire Dice gap is calibration; per-image oracle thresholds are an "
            "optimistic diagnostic."
        ),
    }
    protocol_summary = {
        "n_images": len(rows),
        "frozen_development_threshold": threshold,
        "bootstrap_reps": draws,
        "bootstrap_seed": seed,
        "bootstrap_unit": "source (one test image per CocoGlide source)",
        "oracle_warning": (
            "Per-image oracle thresholds are diagnostic only and are not a test-set "
            "operating result."
        ),
        "patch_ceiling_definition": (
            "Resize-free prepared mask -> majority patch labels (coverage >= .5) -> "
            "nearest-neighbor reconstruction -> pixel Dice against the prepared mask."
        ),
        **dict(protocol or {}),
    }
    return {
        "schema_version": 1,
        "protocol": protocol_summary,
        "ours_fixed_dice_distribution": distribution(fields["ours_fixed_dice"]),
        "detectivesamv2_fixed_dice_distribution": distribution(fields["detectivesamv2_fixed_dice"]),
        "ours_oracle_dice_distribution": distribution(fields["ours_oracle_dice"]),
        "patch_ceiling_pixel_dice_distribution": distribution(fields["patch_ceiling_pixel_dice"]),
        "oracle_threshold_diagnostic": threshold_diagnostic,
        "small_area_grid_ceiling_diagnostic": small_area_diagnostic,
        "paired": paired,
        "claim_test": claim_test,
    }


def load_score_map(
    run_dir: Path,
    record: Mapping[str, object],
    *,
    layers: Sequence[int],
    layer: int,
    apply_median3: bool,
) -> np.ndarray:
    artifact = resolve_relative(run_dir, str(record["file"]))
    if record.get("sha256") and sha256_file(artifact) != record["sha256"]:
        raise RuntimeError(f"TRAIL artifact checksum mismatch: {artifact.name}")
    with np.load(artifact, allow_pickle=False) as payload:
        maps = np.asarray(payload["scores"], dtype=np.float32)
        if "layers" in payload and list(map(int, payload["layers"])) != list(layers):
            raise RuntimeError(f"TRAIL layer metadata mismatch: {artifact.name}")
    if maps.ndim == 2 and len(layers) == 1:
        score_map = maps
    elif maps.ndim == 3 and maps.shape[0] == len(layers):
        score_map = maps[list(layers).index(layer)]
    else:
        raise RuntimeError(f"unexpected TRAIL map shape {maps.shape}: {artifact.name}")
    return median3(score_map) if apply_median3 else score_map


def require_empty_directory(path: Path) -> None:
    if path.exists():
        if not path.is_dir() or any(path.iterdir()):
            raise RuntimeError(f"refusing to overwrite non-empty output: {path}")
    else:
        path.mkdir(parents=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--trail-run", type=Path, required=True)
    parser.add_argument("--trail-evaluation", type=Path, required=True)
    parser.add_argument("--detective-sam-evaluation", type=Path, required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--expected-images", type=int, default=80)
    parser.add_argument("--draws", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20260806)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    manifest_path = args.manifest.expanduser().resolve()
    data_root = args.data_root.expanduser().resolve()
    run_dir = args.trail_run.expanduser().resolve()
    trail_evaluation_dir = args.trail_evaluation.expanduser().resolve()
    detective_sam_evaluation_dir = args.detective_sam_evaluation.expanduser().resolve()
    output = args.output.expanduser().resolve()

    manifest_rows = read_manifest(manifest_path)
    selected = [row for row in manifest_rows if row["split"] == args.split]
    selected.sort(key=lambda row: int(row["selection_rank"]))
    if len(selected) != args.expected_images:
        raise RuntimeError(
            f"expected {args.expected_images} {args.split} images, found {len(selected)}"
        )
    source_ids = [row["source_id"] for row in selected]
    if len(set(source_ids)) != len(source_ids):
        raise RuntimeError("paper diagnostics require one image per source")

    run = json.loads((run_dir / "run.json").read_text())
    if run.get("manifest_sha256") != sha256_file(manifest_path):
        raise RuntimeError("TRAIL run does not match the supplied manifest")
    run_records = index_rows(run["records"])
    trail_rows = index_rows(read_csv(trail_evaluation_dir / "per_image.csv"))
    detective_sam_rows = index_rows(read_csv(detective_sam_evaluation_dir / "per_image.csv"))
    trail_summary = json.loads((trail_evaluation_dir / "summary.json").read_text())
    validate_paper_contract(run, trail_summary, args.split)
    layer = int(trail_summary["layer"])
    threshold = float(trail_summary["threshold"])
    apply_median3 = bool(trail_summary["median3"])
    layers = [int(value) for value in run["model"]["layers"]]
    if layer not in layers:
        raise RuntimeError(f"evaluated layer {layer} is absent from TRAIL run")

    rows = []
    for manifest_row in selected:
        sample_id = manifest_row["sample_id"]
        for label, indexed in (
            ("TRAIL run", run_records),
            ("TRAIL evaluation", trail_rows),
            ("Detective SAM evaluation", detective_sam_rows),
        ):
            if sample_id not in indexed:
                raise RuntimeError(f"{label} lacks test sample {sample_id}")
        mask = load_mask(resolve_relative(data_root, manifest_row["mask"]))
        score_map = load_score_map(
            run_dir,
            run_records[sample_id],
            layers=layers,
            layer=layer,
            apply_median3=apply_median3,
        )
        rows.append(
            diagnostic_row(
                manifest_row,
                mask,
                score_map,
                trail_rows[sample_id],
                detective_sam_rows[sample_id],
                threshold,
            )
        )

    configuration = run["configuration"]
    protocol = {
        "layer": layer,
        "median3": apply_median3,
        "model_key": run["model"]["model_key"],
        "configuration": configuration,
        "manifest_sha256": sha256_file(manifest_path),
        "split": args.split,
    }
    summary = summarize_diagnostics(
        rows,
        threshold=threshold,
        draws=args.draws,
        seed=args.seed,
        protocol=protocol,
    )
    require_empty_directory(output)
    write_csv(output / "per_image_variance.csv", rows)
    write_json(output / "per_image_variance_summary.json", summary)
    command = shlex.join(["python", "scripts/analyze_per_image_diagnostics.py", *sys.argv[1:]])
    (output / "reproduction.txt").write_text(
        "CocoGlide per-image calibration and patch-grid diagnostics.\n\nCommand:\n  "
        + command
        + "\n"
    )


if __name__ == "__main__":
    main()
