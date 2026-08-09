#!/usr/bin/env python3
"""Rebuild compact dose and application-matrix figures from retained CSVs."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
APPLICATIONS = ("global", "local_canvas", "independent_crop")
PERTURBATIONS = ("haar", "gaussian", "blur")


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def matrix(records: list[dict[str, str]], field: str) -> np.ndarray:
    lookup = {(row["perturbation"], row["application"]): float(row[field]) for row in records}
    return np.asarray([[lookup[(p, a)] for a in APPLICATIONS] for p in PERTURBATIONS])


def main() -> None:
    output = ROOT / "figures"
    output.mkdir(exist_ok=True)
    dose = rows(ROOT / "results/alpha_dose/metrics.csv")
    figure, axis = plt.subplots(figsize=(4.8, 3.0), constrained_layout=True)
    axis.plot(
        [float(row["alpha"]) for row in dose],
        [float(row["dev_auroc"]) for row in dose],
        marker="o",
        color="#4C5CC5",
    )
    axis.axvline(0.2, color="#555555", linestyle="--", linewidth=1, label="paper setting")
    axis.set(xlabel="Haar attenuation alpha", ylabel="Development patch AUROC", ylim=(0.87, 0.92))
    axis.grid(alpha=0.25)
    axis.legend(frameon=False)
    figure.savefig(output / "alpha_dose_dev.png", dpi=250)
    plt.close(figure)

    coco_rows = rows(ROOT / "results/application_matrix/metrics.csv")
    tgif_rows = rows(ROOT / "results/application_matrix/tgif2_semantic_dev.csv")
    values = (matrix(coco_rows, "test_auroc"), matrix(tgif_rows, "tgif2_semantic_dev_auroc"))
    figure, axes = plt.subplots(1, 2, figsize=(8.2, 3.15), constrained_layout=True)
    for axis, scores, title in zip(
        axes, values, ("CocoGlide test", "TGIF2 semantic development"), strict=True
    ):
        image = axis.imshow(scores, vmin=0.4, vmax=0.92, cmap="viridis")
        for row in range(3):
            for column in range(3):
                color = "white" if scores[row, column] < 0.70 else "black"
                axis.text(
                    column, row, f"{scores[row, column]:.3f}", ha="center", va="center", color=color
                )
        axis.set_xticks(
            range(3), ("Global", "Local canvas", "Independent crop"), rotation=22, ha="right"
        )
        axis.set_yticks(range(3), ("Haar", "Noise", "Blur"))
        axis.set_title(title)
    figure.colorbar(image, ax=axes, label="Patch AUROC", shrink=0.82)
    figure.savefig(output / "application_matrix.png", dpi=250)
    plt.close(figure)


if __name__ == "__main__":
    main()
