#!/usr/bin/env python3
"""Build the compact C1 calibration and C2 depth/scale evidence figures."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FAMILY_ORDER = ["DINO", "DINOv2", "DINOv2 + registers", "DINOv3"]
COLORS = {
    "DINO": "#7A7A7A",
    "DINOv2": "#0072B2",
    "DINOv2 + registers": "#D55E00",
    "DINOv3": "#6F42C1",
}
MARKERS = {"DINO": "o", "DINOv2": "s", "DINOv2 + registers": "D", "DINOv3": "^"}
LINESTYLES = {
    "DINO": (0, (3, 1.4)),
    "DINOv2": "-",
    "DINOv2 + registers": (0, (4, 1.2, 1, 1.2)),
    "DINOv3": (0, (1.2, 1.0)),
}
SIZE_LABELS = {
    "DINO": {"B"},
    "DINOv2": {"g"},
    "DINOv2 + registers": {"g"},
    "DINOv3": {"B", "7B"},
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def read_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text())


def set_style() -> None:
    matplotlib.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 7.8,
            "axes.titlesize": 8.0,
            "axes.labelsize": 7.7,
            "xtick.labelsize": 7.1,
            "ytick.labelsize": 7.1,
            "legend.fontsize": 7.0,
            "axes.linewidth": 0.6,
            "lines.linewidth": 1.1,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def finish_axis(axis: plt.Axes) -> None:
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(color="#D5D5D5", linewidth=0.45, alpha=0.65)
    axis.set_axisbelow(True)


def depth_scale_figure(
    curves: list[dict[str, str]], selected: list[dict[str, str]], output: Path
) -> None:
    if len(selected) != 16:
        raise RuntimeError(f"expected 16 selected encoders, got {len(selected)}")
    selected_depths = np.asarray([float(row["normalized_depth"]) for row in selected])
    if selected_depths.min() < 0.80 or selected_depths.max() > 0.94:
        raise RuntimeError(
            f"selected-depth range changed: {selected_depths.min()}--{selected_depths.max()}"
        )

    by_model: dict[str, list[dict[str, str]]] = {}
    for row in curves:
        if row["dev_fake_auroc"]:
            by_model.setdefault(row["model_key"], []).append(row)

    figure, axes = plt.subplots(1, 3, figsize=(7.15, 2.35), constrained_layout=True)
    depth_axis, rank_axis, increment_axis = axes

    for family in FAMILY_ORDER:
        family_keys = [row["model_key"] for row in selected if row["family"] == family]
        for key in family_keys:
            rows = sorted(by_model[key], key=lambda row: float(row["depth_fraction"]))
            values = np.asarray([float(row["dev_fake_auroc"]) for row in rows])
            depth_axis.plot(
                [float(row["depth_fraction"]) for row in rows],
                values - values.max(),
                color=COLORS[family],
                alpha=0.70,
                linewidth=0.85,
                linestyle=LINESTYLES[family],
            )
    rug_lanes = {
        "DINO": 0.985,
        "DINOv2": 0.955,
        "DINOv2 + registers": 0.925,
        "DINOv3": 0.895,
    }
    for row in selected:
        family = row["family"]
        depth_axis.scatter(
            float(row["normalized_depth"]),
            rug_lanes[family],
            transform=depth_axis.get_xaxis_transform(),
            s=12,
            marker=MARKERS[family],
            facecolor=COLORS[family],
            edgecolor="white",
            linewidth=0.35,
            clip_on=True,
            zorder=5,
        )
    depth_axis.axvspan(0.80, 0.94, color="#ECE8F8", alpha=0.8, zorder=-2)
    depth_axis.set(
        xlim=(0.0, 1.0),
        ylim=(-0.43, 0.025),
        xlabel="Normalized depth",
        ylabel="Development AUROC relative to maximum",
        title="(a) Relative depth profiles (16 encoders)",
    )
    depth_axis.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    depth_axis.text(
        0.87, -0.405, ".80--.94", ha="center", va="bottom", fontsize=7.0, color="#514080"
    )
    finish_axis(depth_axis)

    for family in FAMILY_ORDER:
        rows = sorted(
            (row for row in selected if row["family"] == family),
            key=lambda row: float(row["parameters"]),
        )
        x = [float(row["parameters"]) for row in rows]
        common = {
            "color": COLORS[family],
            "marker": MARKERS[family],
            "markersize": 3.4,
            "linewidth": 1.05,
            "linestyle": LINESTYLES[family],
            "label": family,
        }
        ranking = np.asarray([float(row["test_fake_auroc"]) for row in rows])
        rank_lower = np.asarray([float(row["test_fake_auroc_ci_low"]) for row in rows])
        rank_upper = np.asarray([float(row["test_fake_auroc_ci_high"]) for row in rows])
        rank_axis.errorbar(
            x,
            ranking,
            yerr=np.vstack((ranking - rank_lower, rank_upper - ranking)),
            capsize=1.5,
            elinewidth=0.65,
            capthick=0.65,
            **common,
        )
        increments = np.asarray([float(row["test_paired_delta"]) for row in rows])
        lower = np.asarray([float(row["test_paired_delta_ci_low"]) for row in rows])
        upper = np.asarray([float(row["test_paired_delta_ci_high"]) for row in rows])
        increment_axis.errorbar(
            x,
            increments,
            yerr=np.vstack((increments - lower, upper - increments)),
            capsize=1.5,
            elinewidth=0.65,
            capthick=0.65,
            **common,
        )
        for axis, field in ((rank_axis, "test_fake_auroc"), (increment_axis, "test_paired_delta")):
            for point_index, row in enumerate(rows):
                if row["size"] not in SIZE_LABELS[family]:
                    continue
                x_offset = -3 if point_index % 2 == 0 else 3
                y_offset = 4 if point_index % 2 == 0 else 5
                axis.annotate(
                    row["size"],
                    (float(row["parameters"]), float(row[field])),
                    xytext=(x_offset, y_offset),
                    textcoords="offset points",
                    ha="center",
                    fontsize=6.8,
                    color=COLORS[family],
                )

    rank_axis.set(
        xscale="log",
        ylim=(0.68, 0.94),
        xlabel="Parameters",
        ylabel="Edited-image patch AUROC",
        title="(b) Edited-image ranking",
    )
    increment_axis.set(
        xscale="log",
        ylim=(0.0, 0.345),
        xlabel="Parameters",
        ylabel="Edited $-$ aligned-real patch AUROC",
        title="(c) Edit-associated increment",
    )
    increment_axis.axhline(0.0, color="#777777", linewidth=0.55)
    finish_axis(rank_axis)
    finish_axis(increment_axis)

    handles, labels = rank_axis.get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="outside lower center",
        ncol=4,
        frameon=False,
        handlelength=1.5,
        columnspacing=1.1,
    )
    figure.savefig(output.with_suffix(".pdf"), dpi=300, bbox_inches="tight", pad_inches=0.02)
    figure.savefig(output.with_suffix(".png"), dpi=400, bbox_inches="tight", pad_inches=0.02)
    plt.close(figure)


def calibration_figure(
    rows: list[dict[str, str]], summary: dict[str, object], output: Path
) -> None:
    fixed = np.asarray([float(row["ours_fixed_dice"]) for row in rows])
    oracle = np.asarray([float(row["ours_oracle_dice"]) for row in rows])
    if len(rows) != 80:
        raise RuntimeError(f"expected 80 CocoGlide test rows, got {len(rows)}")

    figure, axis = plt.subplots(figsize=(3.25, 2.65), constrained_layout=True)
    axis.scatter(
        fixed,
        oracle,
        s=12,
        alpha=0.64,
        color="#4C5CC5",
        edgecolor="white",
        linewidth=0.25,
    )
    axis.plot([0, 1], [0, 1], linestyle="--", color="#666666", linewidth=0.7)
    axis.set(
        xlim=(-0.02, 1.02),
        ylim=(-0.02, 1.02),
        xlabel="Fixed-operating-point Dice",
        ylabel="Oracle Dice (ground-truth-selected)",
    )
    paired = summary["paired"]
    if not isinstance(paired, dict):
        raise TypeError("expected paired calibration summary")
    improvement = paired["oracle_minus_fixed_dice"]
    if not isinstance(improvement, dict):
        raise TypeError("expected oracle-minus-fixed summary")
    axis.text(
        0.035,
        0.96,
        (
            f"mean {fixed.mean():.3f} $\\rightarrow$ {oracle.mean():.3f}\n"
            f"paired $\\Delta$ +{float(improvement['mean']):.3f} "
            f"[{float(improvement['ci_low']):.3f}, {float(improvement['ci_high']):.3f}]"
        ),
        transform=axis.transAxes,
        va="top",
        fontsize=7.2,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 1.2},
    )
    axis.text(
        0.66,
        0.61,
        "no oracle gain",
        transform=axis.transAxes,
        rotation=45,
        ha="center",
        va="center",
        fontsize=6.7,
        color="#555555",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.72, "pad": 0.5},
    )
    axis.set_aspect("equal", adjustable="box")
    finish_axis(axis)
    figure.savefig(output.with_suffix(".pdf"), dpi=300, bbox_inches="tight", pad_inches=0.02)
    figure.savefig(output.with_suffix(".png"), dpi=400, bbox_inches="tight", pad_inches=0.02)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family-curves", type=Path, required=True)
    parser.add_argument("--family-summary", type=Path, required=True)
    parser.add_argument("--per-image", type=Path, required=True)
    parser.add_argument("--per-image-summary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    set_style()
    depth_scale_figure(
        read_csv(args.family_curves),
        read_csv(args.family_summary),
        args.output_dir / "model_family_evidence",
    )
    calibration_figure(
        read_csv(args.per_image),
        read_json(args.per_image_summary),
        args.output_dir / "localization_fixed_vs_oracle_paper",
    )


if __name__ == "__main__":
    main()
