#!/usr/bin/env python3
"""Join two per-image evaluations and compute paired source-bootstrap gaps."""

from __future__ import annotations

import argparse
import csv
import shlex
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from trail.data import write_csv, write_json
from trail.metrics import bootstrap_mean

METRICS = ("auroc", "auprc", "dice", "oracle_dice")


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def finite(value: float) -> float | None:
    return value if np.isfinite(value) else None


def paired_summary(rows: list[dict[str, object]], draws: int, seed: int) -> dict[str, object]:
    by_source: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        by_source[str(row["source_id"])].append(row)
    metrics = {}
    for metric in METRICS:
        triples = []
        for source_rows in by_source.values():
            left = np.asarray([float(row[f"left_{metric}"]) for row in source_rows])
            right = np.asarray([float(row[f"right_{metric}"]) for row in source_rows])
            valid = np.isfinite(left) & np.isfinite(right)
            if valid.any():
                triples.append((float(left[valid].mean()), float(right[valid].mean())))
        left_values = np.asarray([row[0] for row in triples])
        right_values = np.asarray([row[1] for row in triples])
        gaps = left_values - right_values
        gap, low, high = bootstrap_mean(gaps, draws=draws, seed=seed)
        metrics[metric] = {
            "n_sources": len(triples),
            "left": finite(float(left_values.mean())) if len(triples) else None,
            "right": finite(float(right_values.mean())) if len(triples) else None,
            "gap_left_minus_right": finite(gap),
            "gap_ci_low": finite(low),
            "gap_ci_high": finite(high),
        }
    return {"n_rows": len(rows), "n_sources": len(by_source), "metrics": metrics}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--left", type=Path, required=True)
    parser.add_argument("--right", type=Path, required=True)
    parser.add_argument("--left-name", default="TRAIL")
    parser.add_argument("--right-name", default="baseline")
    parser.add_argument("--strata", default="mask_type,edit_type")
    parser.add_argument("--draws", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20260804)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    left = {row["sample_id"]: row for row in read_rows(args.left)}
    right = {row["sample_id"]: row for row in read_rows(args.right)}
    if left.keys() != right.keys():
        raise RuntimeError("evaluation sample identifiers differ")
    joined: list[dict[str, object]] = []
    for sample_id in sorted(left):
        left_row, right_row = left[sample_id], right[sample_id]
        if left_row["source_id"] != right_row["source_id"]:
            raise RuntimeError(f"source mismatch for sample {sample_id}")
        row: dict[str, object] = {
            "sample_id": sample_id,
            "source_id": left_row["source_id"],
        }
        for field in ("condition", "regime", "edit_type", "generator", "mask_type"):
            if left_row.get(field):
                row[field] = left_row[field]
        for metric in METRICS:
            row[f"left_{metric}"] = float(left_row[metric])
            row[f"right_{metric}"] = float(right_row[metric])
            row[f"gap_{metric}"] = float(left_row[metric]) - float(right_row[metric])
        joined.append(row)

    output = args.output.expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise RuntimeError(f"refusing to overwrite non-empty directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "per_image_joined.csv", joined)
    summary: dict[str, object] = {
        "schema_version": 1,
        "left_method": args.left_name,
        "right_method": args.right_name,
        "bootstrap": {"draws": args.draws, "seed": args.seed, "unit": "source"},
        "overall": paired_summary(joined, args.draws, args.seed),
        "strata": {},
    }
    for field in (value.strip() for value in args.strata.split(",") if value.strip()):
        values = sorted({str(row[field]) for row in joined if row.get(field)})
        summary["strata"][field] = {
            value: paired_summary(
                [row for row in joined if row.get(field) == value], args.draws, args.seed
            )
            for value in values
        }
    write_json(output / "summary.json", summary)
    command = shlex.join(["python", "scripts/compare_methods.py", *sys.argv[1:]])
    (output / "reproduction.txt").write_text(
        "Paired method comparison with source-level bootstrap.\n\nCommand:\n  " + command + "\n"
    )


if __name__ == "__main__":
    main()
