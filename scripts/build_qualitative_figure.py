#!/usr/bin/env python3
"""Rebuild the paper's fixed three-case CocoGlide comparison figure."""

from __future__ import annotations

import argparse
import csv
import json
import shlex
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from trail.core import haar_attenuate, median3, patch_labels
from trail.data import load_mask, load_rgb, read_manifest, resolve_relative, sha256_file
from trail.metrics import dice

PAPER_LAYER = 36
PAPER_THRESHOLD = 0.0025980165154915157
PAPER_SOURCE_IDS = ("521282", "572517", "355905")


def comma_strings(value: str) -> tuple[str, ...]:
    values = tuple(part.strip() for part in value.split(",") if part.strip())
    if not values:
        raise argparse.ArgumentTypeError("expected at least one comma-separated source ID")
    return values


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def load_run(path: Path) -> dict[str, object]:
    return json.loads((path / "run.json").read_text())


def records_by_sample(run: dict[str, object]) -> dict[str, dict[str, object]]:
    records = {str(row["sample_id"]): row for row in run["records"]}
    if len(records) != len(run["records"]):
        raise RuntimeError("run contains duplicate sample identifiers")
    return records


def matched_dsam_map(path: Path) -> np.ndarray:
    with np.load(path, allow_pickle=False) as archive:
        probability = np.asarray(archive["probability"], dtype=np.float32)
    resized = Image.fromarray(probability, mode="F").resize((448, 448), Image.Resampling.BILINEAR)
    dense = np.asarray(resized, dtype=np.float32)
    return dense.reshape(28, 16, 28, 16).mean((1, 3))


def robust_normalize(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32)
    finite = array[np.isfinite(array)]
    if not finite.size:
        raise RuntimeError("cannot normalize an all-nonfinite score map")
    lower, upper = np.quantile(finite, (0.02, 0.98))
    if upper <= lower:
        return np.zeros_like(array)
    return np.clip((array - lower) / (upper - lower), 0.0, 1.0)


def paper_number(value: float) -> str:
    return f"{value:.3f}".replace("0.", ".")


def binary_dice(labels: np.ndarray, prediction: np.ndarray) -> float:
    truth = np.asarray(labels, dtype=bool)
    predicted = np.asarray(prediction, dtype=bool)
    denominator = int(truth.sum() + predicted.sum())
    return float(2 * np.count_nonzero(truth & predicted) / denominator) if denominator else 1.0


def require_empty_directory(path: Path) -> None:
    if path.exists():
        if not path.is_dir() or any(path.iterdir()):
            raise RuntimeError(f"refusing to overwrite non-empty output directory: {path}")
    else:
        path.mkdir(parents=True)


def validate_contract(
    trail_run: dict[str, object], detective_run: dict[str, object], layer: int
) -> int:
    if trail_run.get("mask_blind_inference") is not True:
        raise RuntimeError("TRAIL run is not marked mask-blind")
    if detective_run.get("mask_blind_inference") is not True:
        raise RuntimeError("Detective SAM run is not marked mask-blind")
    configuration = trail_run.get("configuration")
    if not isinstance(configuration, dict):
        raise RuntimeError("TRAIL run lacks configuration metadata")
    expected = {"family": "haar", "strength": 0.2, "application": "global"}
    observed = {key: configuration.get(key) for key in expected}
    if observed != expected:
        raise RuntimeError(f"TRAIL run is not the paper configuration: {observed}")
    model = trail_run.get("model")
    if not isinstance(model, dict) or model.get("model_key") != "dinov3_vit7b16":
        raise RuntimeError("TRAIL run is not DINOv3 ViT-7B/16")
    layers = [int(value) for value in model.get("layers", [])]
    if layer not in layers:
        raise RuntimeError(f"TRAIL run does not contain layer {layer}")
    if float(detective_run.get("threshold", 0.5)) != 0.5:
        raise RuntimeError("Detective SAM run does not use the released threshold 0.5")
    return layers.index(layer)


def load_cases(args: argparse.Namespace) -> list[dict[str, object]]:
    manifest_rows = read_manifest(args.manifest)
    manifest = {row["sample_id"]: row for row in manifest_rows}
    metrics = {row["source_id"]: row for row in read_csv(args.per_image)}
    trail_run = load_run(args.trail_run)
    detective_run = load_run(args.detective_run)
    manifest_digest = sha256_file(args.manifest)
    if trail_run.get("manifest_sha256") != manifest_digest:
        raise RuntimeError("TRAIL run does not match the supplied manifest")
    if detective_run.get("manifest_sha256") not in (None, manifest_digest):
        raise RuntimeError("Detective SAM run does not match the supplied manifest")
    layer_index = validate_contract(trail_run, detective_run, args.layer)
    trail_records = records_by_sample(trail_run)
    detective_records = records_by_sample(detective_run)
    sample_by_source = {
        row["source_id"]: row["sample_id"] for row in manifest_rows if row["split"] == "test"
    }

    cases: list[dict[str, object]] = []
    for source_id in args.source_ids:
        if source_id not in sample_by_source or source_id not in metrics:
            raise RuntimeError(f"paper source {source_id} is absent from the prepared test cohort")
        sample_id = sample_by_source[source_id]
        if sample_id not in trail_records or sample_id not in detective_records:
            raise RuntimeError(f"paper source {source_id} is absent from one inference run")
        row = manifest[sample_id]
        trail_record = trail_records[sample_id]
        detective_record = detective_records[sample_id]
        if str(trail_record.get("source_id")) != source_id:
            raise RuntimeError(f"TRAIL source mismatch for {source_id}")
        if str(detective_record.get("source_id")) != source_id:
            raise RuntimeError(f"Detective SAM source mismatch for {source_id}")

        trail_path = resolve_relative(args.trail_run, str(trail_record["file"]))
        if trail_record.get("sha256") and sha256_file(trail_path) != trail_record["sha256"]:
            raise RuntimeError(f"TRAIL checksum mismatch for source {source_id}")
        with np.load(trail_path, allow_pickle=False) as archive:
            trail_map = median3(np.asarray(archive["scores"][layer_index], dtype=np.float32))

        detective_path = resolve_relative(args.detective_run, str(detective_record["probability"]))
        if (
            detective_record.get("sha256")
            and sha256_file(detective_path) != detective_record["sha256"]
        ):
            raise RuntimeError(f"Detective SAM checksum mismatch for source {source_id}")
        detective_map = matched_dsam_map(detective_path)

        edited = load_rgb(resolve_relative(args.data_root, row["image"]))
        mask = load_mask(resolve_relative(args.data_root, row["mask"]))
        labels, valid = patch_labels(mask, trail_map.shape)
        trail_dice = dice(labels[valid], trail_map[valid], args.threshold)
        detective_prediction = detective_map > 0.5
        detective_dice = binary_dice(labels[valid], detective_prediction[valid])
        expected = metrics[source_id]
        for name, observed, field in (
            ("TRAIL", trail_dice, "ours_fixed_dice"),
            ("Detective SAM", detective_dice, "detectivesamv2_fixed_dice"),
        ):
            if not np.isclose(observed, float(expected[field]), atol=2e-6, rtol=0.0):
                raise RuntimeError(
                    f"{name} source {source_id} Dice changed: {observed} != {expected[field]}"
                )
        cases.append(
            {
                "source_id": source_id,
                "edited": edited,
                "perturbed": haar_attenuate(edited, alpha=0.2),
                "trail": trail_map,
                "detective_prediction": detective_prediction,
                "ground_truth": mask,
                "trail_dice": trail_dice,
                "detective_dice": detective_dice,
            }
        )
    return cases


def load_matplotlib():
    """Load the optional plotting dependency only when rendering a figure."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return matplotlib, plt


def set_style(matplotlib) -> None:
    matplotlib.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 7.5,
            "axes.titlesize": 7.5,
            "axes.linewidth": 0.55,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def render(cases: list[dict[str, object]], output: Path, *, write_pdf: bool) -> None:
    matplotlib, plt = load_matplotlib()
    set_style(matplotlib)
    figure, axes = plt.subplots(
        len(cases), 5, figsize=(7.15, 1.36 * len(cases)), dpi=300, constrained_layout=True
    )
    axes = np.atleast_2d(axes)
    titles = (
        r"(a) Edited image $x$",
        r"(b) Haar-perturbed image $T(x)$",
        r"(c) TRAIL drift heatmap $M$",
        r"(d) Detective SAM output mask",
        r"(e) Ground-truth mask",
    )
    for axis, title in zip(axes[0], titles, strict=True):
        axis.set_title(title, pad=2.5)

    for row_index, case in enumerate(cases):
        panels = (
            (case["edited"], None, None, None, "lanczos"),
            (case["perturbed"], None, 0.0, 1.0, "lanczos"),
            (robust_normalize(np.asarray(case["trail"])), "magma", 0.0, 1.0, "nearest"),
            (case["detective_prediction"], "gray", 0.0, 1.0, "nearest"),
            (case["ground_truth"], "gray", 0.0, 1.0, "nearest"),
        )
        for axis, (panel, cmap, vmin, vmax, interpolation) in zip(
            axes[row_index], panels, strict=True
        ):
            axis.imshow(panel, cmap=cmap, vmin=vmin, vmax=vmax, interpolation=interpolation)
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_color("#777777")
                spine.set_linewidth(0.4)
        for column, method, value in (
            (2, "TRAIL", float(case["trail_dice"])),
            (3, "DSAM", float(case["detective_dice"])),
        ):
            axes[row_index, column].text(
                0.03,
                0.97,
                f"{method} Dice {paper_number(value)}",
                transform=axes[row_index, column].transAxes,
                ha="left",
                va="top",
                fontsize=6.8,
                color="white",
                bbox={"facecolor": "black", "edgecolor": "none", "alpha": 0.62, "pad": 1.0},
            )
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=500, bbox_inches="tight", pad_inches=0.015)
    if write_pdf:
        figure.savefig(output.with_suffix(".pdf"), dpi=300, bbox_inches="tight", pad_inches=0.015)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--trail-run", type=Path, required=True)
    parser.add_argument("--detective-run", type=Path, required=True)
    parser.add_argument(
        "--per-image", type=Path, default=Path("results/headline/per_image_variance.csv")
    )
    parser.add_argument("--source-ids", type=comma_strings, default=PAPER_SOURCE_IDS)
    parser.add_argument("--layer", type=int, default=PAPER_LAYER)
    parser.add_argument("--threshold", type=float, default=PAPER_THRESHOLD)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--pdf", action="store_true")
    args = parser.parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    require_empty_directory(output_dir)
    output = output_dir / "cocoglide_pipeline_comparison.png"
    render(load_cases(args), output, write_pdf=args.pdf)
    command = shlex.join(["python", "scripts/build_qualitative_figure.py", *sys.argv[1:]])
    (output_dir / "reproduction.txt").write_text(
        "Fixed three-case CocoGlide qualitative comparison.\n\nCommand:\n  " + command + "\n"
    )


if __name__ == "__main__":
    main()
