#!/usr/bin/env python3
"""Rebuild the paper's main comparison and perturbation-application tables."""

from __future__ import annotations

import argparse
import csv
import json
import shlex
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_DIR = ROOT / "results"

MAIN_FIELDS = [
    "dataset",
    "regime",
    "n_sources",
    "n_images",
    "trail_auroc",
    "dsam_auroc",
    "delta_auroc",
    "delta_auroc_ci_low",
    "delta_auroc_ci_high",
    "trail_fixed_dice",
    "dsam_fixed_dice",
    "delta_fixed_dice",
    "delta_fixed_dice_ci_low",
    "delta_fixed_dice_ci_high",
    "trail_oracle_dice",
    "dsam_oracle_dice",
    "delta_oracle_dice",
    "delta_oracle_dice_ci_low",
    "delta_oracle_dice_ci_high",
    "trail_edit_minus_real_auroc",
    "trail_edit_minus_real_auroc_ci_low",
    "trail_edit_minus_real_auroc_ci_high",
]

APPLICATION_FIELDS = [
    "config_id",
    "perturbation",
    "application",
    "cocoglide_test_auroc",
    "tgif2_semantic_dev_auroc",
    "tgif2_rank",
    "cocoglide_rank",
]

PERTURBATIONS = ("haar", "gaussian", "blur")
APPLICATIONS = ("global", "local_canvas", "independent_crop")

REGIME_LABELS = {
    ("CocoGlide", "GLIDE inpainting"): "CocoGlide",
    ("TGIF2", "semantic splices"): "TGIF2 semantic",
    ("TGIF2", "random-mask splices"): "TGIF2 random",
    ("FPI", "effective changed pixels"): "FPI",
    ("PII", "effective changed pixels"): "PII",
}

PERTURBATION_LABELS = {
    "haar": "Haar attenuation",
    "gaussian": "Gaussian noise",
    "blur": "Gaussian blur",
}

APPLICATION_LABELS = {
    "global": "Global",
    "local_canvas": "Local canvas",
    "independent_crop": "Independent crops",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def read_json_object(path: Path) -> dict[str, object]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise TypeError(f"expected a JSON object in {path}")
    return value


def write_csv(path: Path, fields: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def compact_decimal(value: object, *, signed: bool = False) -> str:
    if value is None or str(value) == "":
        return "---"
    number = float(value)
    if abs(number) < 0.0005:
        number = 0.0
    rendered = f"{number:+.3f}" if signed else f"{number:.3f}"
    return rendered.replace("+0.", "+.").replace("-0.", "-.").replace("0.", ".")


def interval_crosses_zero(row: dict[str, object], field: str) -> bool:
    low = row.get(f"{field}_ci_low")
    high = row.get(f"{field}_ci_high")
    return low not in (None, "") and high not in (None, "") and float(low) <= 0 <= float(high)


def gap_cell(row: dict[str, object], field: str, *, tex: bool = False) -> str:
    if row.get(field) in (None, ""):
        return "---"
    rendered = compact_decimal(row[field], signed=True)
    if not interval_crosses_zero(row, field):
        return "$" + rendered + "$" if tex else rendered
    return "$" + rendered + r"^{\dagger}$" if tex else rendered + "†"


def coco_row(results_dir: Path) -> dict[str, object]:
    headline = read_json_object(results_dir / "headline/per_image_variance_summary.json")
    dsam = read_json_object(results_dir / "detective_sam/summary.json")
    paired = read_json_object(results_dir / "paired_real/summary.json")["test"]
    gaps = headline["paired"]
    if not isinstance(paired, dict) or not isinstance(gaps, dict):
        raise TypeError("unexpected CocoGlide summary schema")

    dsam_metrics = dsam["metrics"]
    if not isinstance(dsam_metrics, dict):
        raise TypeError("unexpected Detective SAM summary schema")
    row: dict[str, object] = {
        "dataset": "CocoGlide",
        "regime": "GLIDE inpainting",
        "n_sources": dsam["n_test"],
        "n_images": dsam["n_test"],
        "trail_auroc": paired["fake_auroc"]["mean"],
        "dsam_auroc": dsam_metrics["matched_patch_auroc"]["mean"],
        "trail_fixed_dice": headline["ours_fixed_dice_distribution"]["mean"],
        "dsam_fixed_dice": headline["detectivesamv2_fixed_dice_distribution"]["mean"],
        "trail_oracle_dice": headline["ours_oracle_dice_distribution"]["mean"],
        "trail_edit_minus_real_auroc": paired["paired_fake_minus_real_auroc"]["mean"],
        "trail_edit_minus_real_auroc_ci_low": paired["paired_fake_minus_real_auroc"]["ci_low"],
        "trail_edit_minus_real_auroc_ci_high": paired["paired_fake_minus_real_auroc"]["ci_high"],
    }
    for output_name, source_name in (
        ("delta_auroc", "auroc_gap_ours_minus_detectivesamv2"),
        ("delta_fixed_dice", "dice_gap_ours_minus_detectivesamv2"),
    ):
        source = gaps[source_name]
        row[output_name] = source["mean"]
        row[f"{output_name}_ci_low"] = source["ci_low"]
        row[f"{output_name}_ci_high"] = source["ci_high"]
    return row


def tgif_rows(results_dir: Path) -> list[dict[str, object]]:
    summary = read_json_object(results_dir / "tgif2/summary.json")
    strata = summary["strata"]
    if not isinstance(strata, dict):
        raise TypeError("unexpected TGIF2 summary schema")
    mask_types = strata["mask_type"]
    output = []
    for mask_type, regime in (
        ("segmentation", "semantic splices"),
        ("random", "random-mask splices"),
    ):
        block = mask_types[mask_type]
        metrics = block["metrics"]
        row: dict[str, object] = {
            "dataset": "TGIF2",
            "regime": regime,
            "n_sources": block["sources"],
            "n_images": block["rows"],
            "trail_auroc": metrics["ours_auroc"]["mean"],
            "dsam_auroc": metrics["dsam_auroc"]["mean"],
            "trail_fixed_dice": metrics["ours_dice"]["mean"],
            "dsam_fixed_dice": metrics["dsam_dice"]["mean"],
            "trail_oracle_dice": metrics["ours_oracle_dice"]["mean"],
            "dsam_oracle_dice": metrics["dsam_oracle_dice"]["mean"],
            "trail_edit_minus_real_auroc": metrics["ours_fake_minus_real_auroc"]["mean"],
            "trail_edit_minus_real_auroc_ci_low": metrics["ours_fake_minus_real_auroc"]["ci95_low"],
            "trail_edit_minus_real_auroc_ci_high": metrics["ours_fake_minus_real_auroc"][
                "ci95_high"
            ],
        }
        for output_name, metric_name in (
            ("delta_auroc", "gap_auroc"),
            ("delta_fixed_dice", "gap_dice"),
            ("delta_oracle_dice", "gap_oracle_dice"),
        ):
            metric = metrics[metric_name]
            row[output_name] = metric["mean"]
            row[f"{output_name}_ci_low"] = metric["ci95_low"]
            row[f"{output_name}_ci_high"] = metric["ci95_high"]
        output.append(row)
    return output


def classical_rows(results_dir: Path) -> list[dict[str, object]]:
    source_rows = read_csv(results_dir / "classical_edits/comparison_table.csv")
    retained = {(row["edit_type"], row["mask"]): row for row in source_rows}
    if len(retained) != len(source_rows):
        raise RuntimeError("classical-edit table contains duplicate edit/mask rows")

    output = []
    for edit_type, dataset in (("fpi", "FPI"), ("pii", "PII")):
        source = retained.get((edit_type, "effective"))
        if source is None:
            raise RuntimeError(f"missing effective-mask row for {edit_type}")
        row: dict[str, object] = {
            "dataset": dataset,
            "regime": "effective changed pixels",
            "n_sources": source["n"],
            "n_images": source["n"],
            "trail_auroc": source["trail_auroc"],
            "dsam_auroc": source["dsam_auroc"],
            "trail_fixed_dice": source["trail_dice"],
            "dsam_fixed_dice": source["dsam_dice"],
            "trail_oracle_dice": source["trail_oracle_dice"],
            "dsam_oracle_dice": source["dsam_oracle_dice"],
            "trail_edit_minus_real_auroc": source["edit_minus_real_trail_auroc"],
            "trail_edit_minus_real_auroc_ci_low": source["edit_minus_real_trail_auroc_ci_low"],
            "trail_edit_minus_real_auroc_ci_high": source["edit_minus_real_trail_auroc_ci_high"],
        }
        for output_name, source_name in (
            ("delta_auroc", "trail_minus_dsam_auroc"),
            ("delta_fixed_dice", "trail_minus_dsam_dice"),
            ("delta_oracle_dice", "trail_minus_dsam_oracle_dice"),
        ):
            row[output_name] = source[source_name]
            row[f"{output_name}_ci_low"] = source[f"{source_name}_ci_low"]
            row[f"{output_name}_ci_high"] = source[f"{source_name}_ci_high"]
        output.append(row)
    return output


def build_main_rows(results_dir: Path) -> list[dict[str, object]]:
    rows = [coco_row(results_dir), *tgif_rows(results_dir), *classical_rows(results_dir)]
    observed = [(str(row["dataset"]), str(row["regime"])) for row in rows]
    if len(rows) != 5 or set(observed) != set(REGIME_LABELS):
        raise RuntimeError(f"expected the five paper comparison regimes, got {observed}")
    return rows


def _rank(rows: list[dict[str, object]], field: str, row: dict[str, object]) -> int:
    value = float(row[field])
    return 1 + sum(float(other[field]) > value for other in rows)


def build_application_rows(results_dir: Path) -> list[dict[str, object]]:
    coco_rows = read_csv(results_dir / "application_matrix/metrics.csv")
    tgif_rows_ = read_csv(results_dir / "application_matrix/tgif2_semantic_dev.csv")
    coco = {row["config_id"]: row for row in coco_rows}
    tgif = {row["config_id"]: row for row in tgif_rows_}
    if len(coco) != len(coco_rows) or len(tgif) != len(tgif_rows_):
        raise RuntimeError("application inputs contain duplicate configuration IDs")
    if set(coco) != set(tgif):
        raise RuntimeError("CocoGlide and TGIF2 application configurations do not match")

    by_key = {(row["perturbation"], row["application"]): row for row in tgif_rows_}
    expected = {
        (perturbation, application)
        for perturbation in PERTURBATIONS
        for application in APPLICATIONS
    }
    if set(by_key) != expected or len(tgif_rows_) != len(expected):
        raise RuntimeError("application inputs no longer contain the expected 3 x 3 grid")

    rows: list[dict[str, object]] = []
    for perturbation in PERTURBATIONS:
        for application in APPLICATIONS:
            source = by_key[(perturbation, application)]
            config_id = source["config_id"]
            coco_source = coco[config_id]
            coco_auroc = float(coco_source["test_auroc"])
            retained_coco_auroc = float(source["cocoglide_test_auroc"])
            if abs(coco_auroc - retained_coco_auroc) > 1e-12:
                raise RuntimeError(f"CocoGlide AUROC mismatch for {config_id}")
            if (
                coco_source["perturbation"] != perturbation
                or coco_source["application"] != application
            ):
                raise RuntimeError(f"application metadata mismatch for {config_id}")
            rows.append(
                {
                    "config_id": config_id,
                    "perturbation": perturbation,
                    "application": application,
                    "cocoglide_test_auroc": coco_source["test_auroc"],
                    "tgif2_semantic_dev_auroc": source["tgif2_semantic_dev_auroc"],
                }
            )

    for row in rows:
        row["tgif2_rank"] = _rank(rows, "tgif2_semantic_dev_auroc", row)
        row["cocoglide_rank"] = _rank(rows, "cocoglide_test_auroc", row)
        retained = tgif[str(row["config_id"])]
        for field in ("tgif2_rank", "cocoglide_rank"):
            if int(retained[field]) != row[field]:
                raise RuntimeError(f"retained {field} disagrees for {row['config_id']}")
    return rows


def render_main_markdown(rows: list[dict[str, object]]) -> str:
    header = [
        "Dataset / regime",
        "N",
        "TRAIL AUROC",
        "Det. SAM AUROC",
        "Delta AUROC",
        "TRAIL fixed Dice",
        "Det. SAM fixed Dice",
        "Delta fixed Dice",
        "TRAIL oracle Dice",
        "Det. SAM oracle Dice",
        "Delta oracle Dice",
        "TRAIL F-R",
    ]
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(["---"] * 12) + " |"]
    for row in rows:
        label = REGIME_LABELS[(str(row["dataset"]), str(row["regime"]))]
        cells = [
            label,
            str(row["n_images"]),
            compact_decimal(row["trail_auroc"]),
            compact_decimal(row["dsam_auroc"]),
            gap_cell(row, "delta_auroc"),
            compact_decimal(row["trail_fixed_dice"]),
            compact_decimal(row["dsam_fixed_dice"]),
            gap_cell(row, "delta_fixed_dice"),
            compact_decimal(row["trail_oracle_dice"]),
            compact_decimal(row.get("dsam_oracle_dice")),
            gap_cell(row, "delta_oracle_dice"),
            compact_decimal(row["trail_edit_minus_real_auroc"], signed=True),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    lines.extend(["", "† Paired 95% confidence interval includes zero."])
    return "\n".join(lines) + "\n"


def render_main_tex(rows: list[dict[str, object]]) -> str:
    lines = [
        r"\begin{tabular}{l r rrr rrr rrr r}",
        r"\toprule",
        r"& & \multicolumn{3}{c}{Patch AUROC}",
        r"& \multicolumn{3}{c}{Fixed-operating-point Dice}",
        r"& \multicolumn{3}{c}{Per-image oracle Dice} & \multicolumn{1}{c}{\trail{}} \\",
        r"\cmidrule(lr){3-5} \cmidrule(lr){6-8} \cmidrule(lr){9-11} \cmidrule(lr){12-12}",
        r"Dataset / regime & $N$ & \trail{} & Det. SAM & $\Delta$",
        r"& \trail{} & Det. SAM & $\Delta$ & \trail{} & Det. SAM & $\Delta$ & F--R \\",
        r"\midrule",
    ]
    for row in rows:
        label = REGIME_LABELS[(str(row["dataset"]), str(row["regime"]))]
        cells = [
            label,
            str(row["n_images"]),
            compact_decimal(row["trail_auroc"]),
            compact_decimal(row["dsam_auroc"]),
            gap_cell(row, "delta_auroc", tex=True),
            compact_decimal(row["trail_fixed_dice"]),
            compact_decimal(row["dsam_fixed_dice"]),
            gap_cell(row, "delta_fixed_dice", tex=True),
            compact_decimal(row["trail_oracle_dice"]),
            compact_decimal(row.get("dsam_oracle_dice")),
            gap_cell(row, "delta_oracle_dice", tex=True),
            "$" + compact_decimal(row["trail_edit_minus_real_auroc"], signed=True) + "$",
        ]
        lines.append(" & ".join(cells) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines) + "\n"


def _application_best(rows: list[dict[str, object]], perturbation: str, field: str) -> float:
    return max(float(row[field]) for row in rows if row["perturbation"] == perturbation)


def render_application_markdown(rows: list[dict[str, object]]) -> str:
    lines = [
        "| Perturbation | Application | CocoGlide test AUROC | TGIF2 semantic dev AUROC |",
        "| --- | --- | --- | --- |",
    ]
    for row in rows:
        perturbation = str(row["perturbation"])
        coco = compact_decimal(row["cocoglide_test_auroc"])
        tgif = compact_decimal(row["tgif2_semantic_dev_auroc"])
        if float(row["cocoglide_test_auroc"]) == _application_best(
            rows, perturbation, "cocoglide_test_auroc"
        ):
            coco = "**" + coco + "**"
        if float(row["tgif2_semantic_dev_auroc"]) == _application_best(
            rows, perturbation, "tgif2_semantic_dev_auroc"
        ):
            tgif = "**" + tgif + "**"
        cells = [
            PERTURBATION_LABELS[perturbation],
            APPLICATION_LABELS[str(row["application"])],
            coco,
            tgif,
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def render_application_tex(rows: list[dict[str, object]]) -> str:
    lines = [
        r"\begin{tabular}{ll cc}",
        r"\toprule",
        r"Perturbation & Application & CocoGlide & TGIF2 dev. \\",
        r"\midrule",
    ]
    for perturbation_index, perturbation in enumerate(PERTURBATIONS):
        block = [row for row in rows if row["perturbation"] == perturbation]
        coco_best = _application_best(rows, perturbation, "cocoglide_test_auroc")
        tgif_best = _application_best(rows, perturbation, "tgif2_semantic_dev_auroc")
        for application_index, row in enumerate(block):
            coco = compact_decimal(row["cocoglide_test_auroc"])
            tgif = compact_decimal(row["tgif2_semantic_dev_auroc"])
            if float(row["cocoglide_test_auroc"]) == coco_best:
                coco = r"\textbf{" + coco + "}"
            if float(row["tgif2_semantic_dev_auroc"]) == tgif_best:
                tgif = r"\textbf{" + tgif + "}"
            label = PERTURBATION_LABELS[perturbation] if application_index == 0 else ""
            cells = [label, APPLICATION_LABELS[str(row["application"])], coco, tgif]
            lines.append(" & ".join(cells) + r" \\")
        if perturbation_index < len(PERTURBATIONS) - 1:
            lines.append(r"\addlinespace[1.5pt]")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines) + "\n"


def compare_with_reference(
    rows: list[dict[str, object]], reference_path: Path, fields: list[str]
) -> float:
    reference = read_csv(reference_path)
    if len(rows) != len(reference):
        raise RuntimeError(
            f"rebuilt table has {len(rows)} rows but {reference_path} has {len(reference)}"
        )

    max_abs_diff = 0.0
    for index, (actual, expected) in enumerate(zip(rows, reference, strict=True)):
        for field in fields:
            actual_value = actual.get(field, "")
            expected_value = expected.get(field, "")
            if actual_value in (None, "") and expected_value in (None, ""):
                continue
            try:
                difference = abs(float(actual_value) - float(expected_value))
            except (TypeError, ValueError):
                if str(actual_value) != str(expected_value):
                    raise RuntimeError(
                        f"row {index + 1} field {field} differs: "
                        f"{actual_value!r} != {expected_value!r}"
                    ) from None
            else:
                max_abs_diff = max(max_abs_diff, difference)
                if difference > 1e-15:
                    raise RuntimeError(f"row {index + 1} field {field} differs by {difference:.3g}")
    return max_abs_diff


def require_empty_directory(path: Path) -> None:
    if path.exists():
        if not path.is_dir() or any(path.iterdir()):
            raise RuntimeError(f"refusing to overwrite non-empty output directory: {path}")
    else:
        path.mkdir(parents=True)


def build_tables(results_dir: Path, output_dir: Path) -> dict[str, Path]:
    results_dir = results_dir.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    require_empty_directory(output_dir)
    main_rows = build_main_rows(results_dir)
    application_rows = build_application_rows(results_dir)
    max_abs_diff = compare_with_reference(
        main_rows, results_dir / "main_comparison.csv", MAIN_FIELDS
    )

    outputs = {
        "main_csv": output_dir / "main_comparison.csv",
        "main_markdown": output_dir / "main_comparison.md",
        "main_tex": output_dir / "main_comparison.tex",
        "application_csv": output_dir / "application_matrix.csv",
        "application_markdown": output_dir / "application_matrix.md",
        "application_tex": output_dir / "application_matrix.tex",
        "reproduction": output_dir / "reproduction.txt",
    }
    write_csv(outputs["main_csv"], MAIN_FIELDS, main_rows)
    write_csv(outputs["application_csv"], APPLICATION_FIELDS, application_rows)
    outputs["main_markdown"].write_text(render_main_markdown(main_rows))
    outputs["main_tex"].write_text(render_main_tex(main_rows))
    outputs["application_markdown"].write_text(render_application_markdown(application_rows))
    outputs["application_tex"].write_text(render_application_tex(application_rows))
    command = shlex.join(
        [
            "python",
            "scripts/build_paper_tables.py",
            "--results-dir",
            str(results_dir),
            "--output-dir",
            str(output_dir),
        ]
    )
    outputs["reproduction"].write_text(
        "Paper-facing tables rebuilt from retained public evidence.\n\nCommand:\n  "
        + command
        + "\n"
    )
    print(
        "Verified rebuilt main comparison against "
        f"{results_dir / 'main_comparison.csv'} (maximum absolute numeric difference "
        f"{max_abs_diff:.3g})."
    )
    return outputs


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help="retained public results directory (default: repository results/)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="directory for rebuilt CSV, Markdown, and TeX tables",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    outputs = build_tables(args.results_dir, args.output_dir)
    for path in outputs.values():
        print(path)


if __name__ == "__main__":
    main()
