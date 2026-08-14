#!/usr/bin/env python3
"""Combine sixteen per-model layer analyses into the retained paper tables."""

from __future__ import annotations

import argparse
import csv
import json
import shlex
import sys
from collections.abc import Sequence
from pathlib import Path

from trail.data import write_csv, write_json
from trail.models import load_model_specs

ROOT = Path(__file__).resolve().parents[1]

MODEL_ORDER = (
    "dino_vits16",
    "dino_vitb16",
    "dinov2_vits14",
    "dinov2_vitb14",
    "dinov2_vitl14",
    "dinov2_vitg14",
    "dinov2_vits14_reg",
    "dinov2_vitb14_reg",
    "dinov2_vitl14_reg",
    "dinov2_vitg14_reg",
    "dinov3_vits16",
    "dinov3_vits16plus",
    "dinov3_vitb16",
    "dinov3_vitl16",
    "dinov3_vith16plus",
    "dinov3_vit7b16",
)
PAPER_PARAMETERS = {
    "dino_vits16": 21_665_664,
    "dino_vitb16": 85_798_656,
    "dinov2_vits14": 22_056_576,
    "dinov2_vitb14": 86_580_480,
    "dinov2_vitl14": 304_368_640,
    "dinov2_vitg14": 1_136_480_768,
    "dinov2_vits14_reg": 22_058_112,
    "dinov2_vitb14_reg": 86_583_552,
    "dinov2_vitl14_reg": 304_372_736,
    "dinov2_vitg14_reg": 1_136_486_912,
    "dinov3_vits16": 21_596_544,
    "dinov3_vits16plus": 28_692_864,
    "dinov3_vitb16": 85_660_416,
    "dinov3_vitl16": 303_129_600,
    "dinov3_vith16plus": 840_592_640,
    "dinov3_vit7b16": 7_000_000_000,
}
PAPER_SIZES = {
    "dino_vits16": "S",
    "dino_vitb16": "B",
    "dinov2_vits14": "S",
    "dinov2_vitb14": "B",
    "dinov2_vitl14": "L",
    "dinov2_vitg14": "g",
    "dinov2_vits14_reg": "S",
    "dinov2_vitb14_reg": "B",
    "dinov2_vitl14_reg": "L",
    "dinov2_vitg14_reg": "g",
    "dinov3_vits16": "S",
    "dinov3_vits16plus": "S+",
    "dinov3_vitb16": "B",
    "dinov3_vitl16": "L",
    "dinov3_vith16plus": "H+",
    "dinov3_vit7b16": "7B",
}

CURVE_FIELDS = (
    "model_key",
    "layer",
    "depth_fraction",
    "dev_fake_auroc",
    "dev_real_auroc",
    "dev_paired_delta",
    "test_fake_auroc",
    "test_real_auroc",
    "test_paired_delta",
)

SELECTED_FIELDS = (
    "model_key",
    "family",
    "size",
    "display_name",
    "parameters",
    "depth",
    "selected_layer",
    "normalized_depth",
    "cv_selected_layers",
    "test_fake_auroc",
    "test_fake_auroc_ci_low",
    "test_fake_auroc_ci_high",
    "test_real_auroc",
    "test_paired_delta",
    "test_paired_delta_ci_low",
    "test_paired_delta_ci_high",
    "test_n",
)


def paper_family(model_key: str) -> str:
    if model_key.startswith("dinov3_"):
        return "DINOv3"
    if model_key.startswith("dinov2_"):
        return "DINOv2 + registers" if model_key.endswith("_reg") else "DINOv2"
    if model_key.startswith("dino_"):
        return "DINO"
    raise ValueError(f"unrecognized model key: {model_key}")


def analysis_argument(value: str) -> tuple[str, Path]:
    model_key, separator, raw_path = value.partition("=")
    if not separator or not model_key or not raw_path:
        raise argparse.ArgumentTypeError("expected MODEL_KEY=ANALYSIS_DIRECTORY")
    return model_key, Path(raw_path)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def require_number(mapping: dict[str, object], field: str, context: str) -> float:
    try:
        return float(mapping[field])
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(f"{context} has invalid numeric field {field}") from exc


def validate_interval(mean: float, low: float, high: float, context: str) -> None:
    if not low <= mean <= high:
        raise RuntimeError(f"{context} interval does not contain its estimate")


def combine(
    analyses: dict[str, Path], model_specs: dict[str, dict[str, object]]
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    expected = set(MODEL_ORDER)
    if set(analyses) != expected:
        missing = sorted(expected - set(analyses))
        extra = sorted(set(analyses) - expected)
        raise RuntimeError(f"require all sixteen analyses; missing={missing}, extra={extra}")
    if not expected <= set(model_specs):
        raise RuntimeError("model manifest does not contain the complete paper model family")

    selected_rows: list[dict[str, object]] = []
    curve_rows: list[dict[str, object]] = []
    for model_key in MODEL_ORDER:
        root = analyses[model_key]
        summary = json.loads((root / "summary.json").read_text())
        curves = read_csv(root / "layer_curves.csv")
        observed_model = summary.get("model")
        if not isinstance(observed_model, dict) or observed_model.get("model_key") != model_key:
            raise RuntimeError(f"analysis model identity mismatch for {model_key}")
        spec = model_specs[model_key]
        depth = int(spec["expected_depth"])
        observed_depth = observed_model.get("depth")
        if observed_depth is not None and int(observed_depth) != depth:
            raise RuntimeError(f"analysis depth mismatch for {model_key}")
        selected_layer = int(summary["selected_layer"])
        if selected_layer not in range(1, depth + 1):
            raise RuntimeError(f"selected layer is out of range for {model_key}")

        curve_by_layer: dict[int, dict[str, str]] = {}
        required_curve_fields = CURVE_FIELDS[1:]
        for row in curves:
            missing_fields = [field for field in required_curve_fields if field not in row]
            if missing_fields:
                raise RuntimeError(f"layer curve for {model_key} lacks fields {missing_fields}")
            layer = int(row["layer"])
            if layer in curve_by_layer:
                raise RuntimeError(f"duplicate layer {layer} for {model_key}")
            curve_by_layer[layer] = row
        if set(curve_by_layer) != set(range(1, depth + 1)):
            raise RuntimeError(f"incomplete layer curve for {model_key}")
        for layer in range(1, depth + 1):
            row = curve_by_layer[layer]
            expected_fraction = layer / depth
            if abs(float(row["depth_fraction"]) - expected_fraction) > 1e-12:
                raise RuntimeError(f"incorrect depth fraction at layer {layer} for {model_key}")
            curve_rows.append(
                {
                    "model_key": model_key,
                    **{field: row[field] for field in required_curve_fields},
                }
            )

        gap = summary["test_fake_minus_real_auroc"]
        if not isinstance(gap, dict):
            raise RuntimeError(f"paired-gap summary is malformed for {model_key}")
        cv_layers = [int(value) for value in summary["cv_selected_layers"]]
        if not cv_layers or any(layer not in range(1, depth + 1) for layer in cv_layers):
            raise RuntimeError(f"cross-validation layer selections are invalid for {model_key}")

        fake_mean = require_number(summary, "test_fake_auroc", model_key)
        fake_low = require_number(summary, "test_fake_auroc_ci_low", model_key)
        fake_high = require_number(summary, "test_fake_auroc_ci_high", model_key)
        gap_mean = require_number(gap, "mean", f"{model_key} paired gap")
        gap_low = require_number(gap, "ci_low", f"{model_key} paired gap")
        gap_high = require_number(gap, "ci_high", f"{model_key} paired gap")
        validate_interval(fake_mean, fake_low, fake_high, f"{model_key} test AUROC")
        validate_interval(gap_mean, gap_low, gap_high, f"{model_key} paired gap")
        require_number(summary, "test_real_auroc", model_key)
        test_n = int(summary["test_n"])
        if test_n <= 0:
            raise RuntimeError(f"test sample count is invalid for {model_key}")

        selected_rows.append(
            {
                "model_key": model_key,
                "family": paper_family(model_key),
                "size": PAPER_SIZES[model_key],
                "display_name": spec["display_name"],
                "parameters": PAPER_PARAMETERS[model_key],
                "depth": depth,
                "selected_layer": selected_layer,
                "normalized_depth": selected_layer / depth,
                "cv_selected_layers": ";".join(str(value) for value in cv_layers),
                "test_fake_auroc": fake_mean,
                "test_fake_auroc_ci_low": fake_low,
                "test_fake_auroc_ci_high": fake_high,
                "test_real_auroc": summary["test_real_auroc"],
                "test_paired_delta": gap_mean,
                "test_paired_delta_ci_low": gap_low,
                "test_paired_delta_ci_high": gap_high,
                "test_n": test_n,
            }
        )
    return selected_rows, curve_rows


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--analysis",
        type=analysis_argument,
        action="append",
        required=True,
        metavar="MODEL_KEY=DIRECTORY",
    )
    parser.add_argument("--models", type=Path, default=ROOT / "configs/models.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    raw_args = list(sys.argv[1:] if argv is None else argv)
    args = parse_args(raw_args)
    analyses = dict(args.analysis)
    if len(analyses) != len(args.analysis):
        raise RuntimeError("duplicate --analysis model key")
    selected, curves = combine(analyses, load_model_specs(args.models))
    output = args.output_dir.expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise RuntimeError(f"refusing to overwrite non-empty directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "selected_layers_all16.csv", selected)
    write_csv(output / "layer_curves_all16.csv", curves)
    write_json(output / "summary_all16.json", selected)
    command = shlex.join(["python", "scripts/combine_model_family.py", *raw_args])
    (output / "reproduction.txt").write_text(
        "Combined sixteen frozen model-family analyses.\n\nCommand:\n  " + command + "\n"
    )


if __name__ == "__main__":
    main()
