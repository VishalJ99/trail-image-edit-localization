"""Command-line interface for mask-blind TRAIL inference and evaluation."""

from __future__ import annotations

import argparse
import json
import shlex
import shutil
import sys
from pathlib import Path

import numpy as np

from .core import IMAGE_SIZE, median3, patch_labels
from .data import (
    load_mask,
    load_rgb,
    read_manifest,
    resolve_relative,
    sha256_file,
    write_csv,
    write_json,
)
from .metrics import (
    ImageScores,
    average_precision,
    bootstrap_mean,
    dice,
    iou,
    oracle_dice,
    rank_auc,
    tune_threshold,
)
from .models import FrozenDino, load_model_specs
from .runner import Configuration, infer_configuration


def comma_strings(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def comma_ints(value: str) -> list[int]:
    try:
        return [int(part) for part in comma_strings(value)]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated integers") from exc


def require_empty(path: Path) -> None:
    if path.exists() and any(path.iterdir()):
        raise RuntimeError(f"refusing to overwrite non-empty directory: {path}")
    path.mkdir(parents=True, exist_ok=True)


def command_text() -> str:
    return shlex.join(["trail", *sys.argv[1:]])


def infer(args: argparse.Namespace) -> None:
    manifest_path = args.manifest.expanduser().resolve()
    data_root = args.data_root.expanduser().resolve()
    rows = read_manifest(manifest_path)
    allowed_splits = set(args.splits)
    rows = [row for row in rows if row["split"] in allowed_splits]
    rows = [row for index, row in enumerate(rows) if index % args.num_shards == args.shard_index]
    if args.max_samples is not None:
        rows = rows[: args.max_samples]
    if not rows:
        raise RuntimeError("the requested split/shard is empty")
    specs = load_model_specs(args.models.expanduser().resolve())
    if args.model not in specs:
        raise ValueError(f"unknown model key: {args.model}")
    spec = specs[args.model]
    layers = (
        list(range(1, int(spec["expected_depth"]) + 1))
        if args.layers == "all"
        else comma_ints(args.layers)
    )
    model = FrozenDino(
        args.model,
        spec,
        layers=layers,
        device=args.device,
        cache_dir=args.cache_dir,
        offline=args.offline,
    )
    config = Configuration(args.family, args.strength, args.application, args.replicates)
    output = args.output.expanduser().resolve()
    require_empty(output)
    records = []
    for index, row in enumerate(rows, start=1):
        if args.image_column not in row or not row[args.image_column]:
            raise ValueError(f"manifest row lacks image column {args.image_column!r}")
        image = load_rgb(resolve_relative(data_root, row[args.image_column]))
        scores, pixels = infer_configuration(
            model,
            image,
            config,
            seed_key=f"{row['sample_id']}|{args.image_column}",
            pair_batch=args.pair_batch,
        )
        filename = f"{index:05d}.npz"
        np.savez_compressed(
            output / filename,
            scores=scores,
            pixel_rms=pixels,
            layers=np.asarray(layers, dtype=np.int64),
            config_id=np.asarray(config.identifier),
        )
        records.append(
            {
                "sample_id": row["sample_id"],
                "source_id": row["source_id"],
                "split": row["split"],
                "file": filename,
                "sha256": sha256_file(output / filename),
            }
        )
        print(f"[{index}/{len(rows)}] {row['sample_id']}", flush=True)
    run = {
        "schema_version": 1,
        "method": "TRAIL",
        "mask_blind_inference": True,
        "manifest_sha256": sha256_file(manifest_path),
        "image_column": args.image_column,
        "model": model.metadata(),
        "configuration": {
            "id": config.identifier,
            "family": config.family,
            "strength": config.strength,
            "application": config.application,
            "replicates": config.replicates,
            "readout": "raw maps retained; evaluation applies reflect-padded median3",
        },
        "shard": {"index": args.shard_index, "count": args.num_shards},
        "records": records,
    }
    write_json(output / "run.json", run)
    (output / "reproduction.txt").write_text(
        "Mask-blind TRAIL inference\n\nCommand:\n  " + command_text() + "\n"
    )


def merge(args: argparse.Namespace) -> None:
    """Validate and merge independently produced inference shards."""
    output = args.output.expanduser().resolve()
    runs = []
    for directory in args.inputs:
        root = directory.expanduser().resolve()
        runs.append((root, json.loads((root / "run.json").read_text())))
    if not runs:
        raise ValueError("at least one input shard is required")
    reference = runs[0][1]
    if reference.get("mask_blind_inference") is not True:
        raise RuntimeError("inference shards must declare mask-blind inference")
    invariant_keys = (
        "mask_blind_inference",
        "manifest_sha256",
        "image_column",
        "model",
        "configuration",
    )
    for root, run in runs[1:]:
        for key in invariant_keys:
            if run.get(key) != reference.get(key):
                raise RuntimeError(f"shard invariant {key!r} differs in {root}")
    require_empty(output)
    records = []
    seen: set[str] = set()
    ordered = sorted(
        ((root, record) for root, run in runs for record in run["records"]),
        key=lambda item: (str(item[1]["source_id"]), str(item[1]["sample_id"])),
    )
    for index, (root, record) in enumerate(ordered, start=1):
        sample_id = str(record["sample_id"])
        if sample_id in seen:
            raise RuntimeError(f"duplicate sample across shards: {sample_id}")
        seen.add(sample_id)
        source = root / str(record["file"])
        if sha256_file(source) != record["sha256"]:
            raise RuntimeError(f"shard checksum mismatch: {source}")
        filename = f"{index:05d}.npz"
        shutil.copyfile(source, output / filename)
        records.append({**record, "file": filename})
    combined = {
        **{key: value for key, value in reference.items() if key not in {"records", "shard"}},
        "shard": {"index": 0, "count": 1, "merged_from": len(runs)},
        "records": records,
    }
    write_json(output / "run.json", combined)
    (output / "reproduction.txt").write_text(
        "Validated TRAIL shard merge\n\nCommand:\n  " + command_text() + "\n"
    )


def _finite(value: float) -> float | None:
    return float(value) if np.isfinite(value) else None


def _metric_summary(values: list[float]) -> dict[str, float | int | None]:
    array = np.asarray(values, dtype=np.float64)
    array = array[np.isfinite(array)]
    mean, low, high = bootstrap_mean(array)
    return {
        "n": int(array.size),
        "mean": _finite(mean),
        "ci_low": _finite(low),
        "ci_high": _finite(high),
    }


def _source_means(rows: list[dict[str, object]], field: str) -> list[float]:
    grouped: dict[str, list[float]] = {}
    for row in rows:
        grouped.setdefault(str(row["source_id"]), []).append(float(row[field]))
    return [float(np.nanmean(values)) for values in grouped.values()]


def evaluate(args: argparse.Namespace) -> None:
    manifest_path = args.manifest.expanduser().resolve()
    data_root = args.data_root.expanduser().resolve()
    run_dir = args.run_dir.expanduser().resolve()
    output = args.output.expanduser().resolve()
    rows = read_manifest(manifest_path)
    by_id = {row["sample_id"]: row for row in rows}
    run = json.loads((run_dir / "run.json").read_text())
    if run.get("manifest_sha256") != sha256_file(manifest_path):
        raise RuntimeError("run manifest checksum does not match the evaluation manifest")
    if run.get("mask_blind_inference") is not True:
        raise RuntimeError("run does not declare mask-blind inference")
    configuration = run.get("configuration")
    if not isinstance(configuration, dict) or not isinstance(configuration.get("id"), str):
        raise RuntimeError("run has no configuration identity")
    configuration_id = str(configuration["id"])
    records = run.get("records")
    if not isinstance(records, list) or not records:
        raise RuntimeError("run has no inference records")
    seen: set[str] = set()
    for record in records:
        sample_id = str(record["sample_id"])
        if sample_id in seen:
            raise RuntimeError(f"duplicate sample in run: {sample_id}")
        seen.add(sample_id)
        if sample_id not in by_id:
            raise RuntimeError(f"run sample is absent from manifest: {sample_id}")
        row = by_id[sample_id]
        for field in ("source_id", "split"):
            if str(record.get(field)) != row[field]:
                raise RuntimeError(f"run {field} differs from manifest for {sample_id}")
        checksum = record.get("sha256")
        if not isinstance(checksum, str) or not checksum:
            raise RuntimeError(f"run artifact checksum is missing for {sample_id}")
    require_empty(output)
    layers = [int(value) for value in run["model"]["layers"]]
    if args.layer not in layers:
        raise ValueError(f"layer {args.layer} is not present in run layers {layers}")
    layer_index = layers.index(args.layer)
    images: list[ImageScores] = []
    metadata: dict[str, dict[str, str]] = {}
    pixel_scores: dict[str, np.ndarray] = {}
    for record in records:
        row = by_id[str(record["sample_id"])]
        payload_path = resolve_relative(run_dir, str(record["file"]))
        if sha256_file(payload_path) != record["sha256"]:
            raise RuntimeError(f"run artifact checksum mismatch: {payload_path.name}")
        with np.load(payload_path, allow_pickle=False) as payload:
            embedded_layers = [int(value) for value in payload["layers"]]
            if embedded_layers != layers:
                raise RuntimeError(f"run layer metadata mismatch: {payload_path.name}")
            try:
                embedded_configuration = str(payload["config_id"].item())
            except KeyError as exc:
                raise RuntimeError(
                    f"run configuration metadata is missing: {payload_path.name}"
                ) from exc
            if embedded_configuration != configuration_id:
                raise RuntimeError(f"run configuration metadata mismatch: {payload_path.name}")
            score_map = np.asarray(payload["scores"][layer_index], dtype=np.float32)
            pixel_map = np.asarray(payload["pixel_rms"], dtype=np.float32)
        score_map = median3(score_map) if args.median3 else score_map
        mask = load_mask(resolve_relative(data_root, row["mask"]))
        labels, valid = patch_labels(mask, score_map.shape)
        images.append(
            ImageScores(
                row["sample_id"],
                row["source_id"],
                row["split"],
                labels[valid],
                score_map[valid],
            )
        )
        metadata[row["sample_id"]] = row
        pixel_map = median3(pixel_map) if args.median3 else pixel_map
        pixel_scores[row["sample_id"]] = pixel_map[valid]
    if args.threshold is None:
        fit = [image for image in images if image.split in set(args.fit_splits)]
        threshold, fit_dice = tune_threshold(fit)
        threshold_source = f"fit on splits {','.join(args.fit_splits)}"
    else:
        threshold, fit_dice = args.threshold, None
        threshold_source = "supplied"
    per_image = []
    for image in images:
        oracle, oracle_threshold = oracle_dice(image.labels, image.scores)
        pixels = pixel_scores[image.sample_id]
        row = metadata[image.sample_id]
        result = {
            "sample_id": image.sample_id,
            "source_id": image.source_id,
            "split": image.split,
            "auroc": rank_auc(image.labels, image.scores),
            "auprc": average_precision(image.labels, image.scores),
            "dice": dice(image.labels, image.scores, threshold),
            "iou": iou(image.labels, image.scores, threshold),
            "oracle_dice": oracle,
            "oracle_threshold": oracle_threshold,
            "pixel_auroc": rank_auc(image.labels, pixels),
            "pixel_auprc": average_precision(image.labels, pixels),
            "positive_patches": int(image.labels.sum()),
            "background_patches": int((~image.labels).sum()),
        }
        for field in ("condition", "regime", "edit_type", "generator", "mask_type"):
            if row.get(field):
                result[field] = row[field]
        per_image.append(result)
    write_csv(output / "per_image.csv", per_image)
    summary = {
        "schema_version": 1,
        "layer": args.layer,
        "median3": args.median3,
        "threshold": threshold,
        "threshold_source": threshold_source,
        "fit_macro_dice": fit_dice,
        "metrics": {
            field: {
                "image_macro": _metric_summary([float(row[field]) for row in per_image]),
                "source_macro": _metric_summary(_source_means(per_image, field)),
            }
            for field in (
                "auroc",
                "auprc",
                "dice",
                "iou",
                "oracle_dice",
                "pixel_auroc",
                "pixel_auprc",
            )
        },
    }
    write_json(output / "summary.json", summary)
    (output / "reproduction.txt").write_text(
        "TRAIL evaluation\n\nCommand:\n  " + command_text() + "\n"
    )


def self_test(_args: argparse.Namespace) -> None:
    from .core import haar_attenuate, median3, patch_rms, token_drift

    rng = np.random.default_rng(7)
    image = rng.random((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.float32)
    changed = haar_attenuate(image)
    assert changed.shape == image.shape
    assert np.isfinite(changed).all()
    assert patch_rms(image, changed, 16).shape == (28, 28)
    tokens = rng.normal(size=(2, 3, 5)).astype(np.float32)
    assert np.allclose(token_drift(tokens, tokens), 0.0, atol=1e-6)
    impulse = np.zeros((5, 5), dtype=np.float32)
    impulse[2, 2] = 1.0
    assert median3(impulse)[2, 2] == 0.0
    mask = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=bool)
    mask[:32, :32] = True
    labels, valid = patch_labels(mask, (28, 28))
    assert labels.sum() == 4 and valid.all()
    print("TRAIL core self-test passed")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="trail", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    infer_parser = commands.add_parser("infer", help="run mask-blind frozen-DINO inference")
    infer_parser.add_argument("--manifest", type=Path, required=True)
    infer_parser.add_argument("--data-root", type=Path, required=True)
    infer_parser.add_argument("--models", type=Path, default=Path("configs/models.json"))
    infer_parser.add_argument("--model", default="dinov3_vit7b16")
    infer_parser.add_argument(
        "--layers", default="36", help="comma-separated one-based layers or all"
    )
    infer_parser.add_argument("--family", choices=("haar", "gaussian", "blur"), default="haar")
    infer_parser.add_argument("--strength", type=float, default=0.2)
    infer_parser.add_argument(
        "--application",
        choices=("global", "local_canvas", "independent_crop"),
        default="global",
    )
    infer_parser.add_argument("--replicates", type=int, default=3)
    infer_parser.add_argument("--image-column", default="image")
    infer_parser.add_argument(
        "--splits", type=comma_strings, default=comma_strings("train,val,test")
    )
    infer_parser.add_argument("--device", default="cuda")
    infer_parser.add_argument("--cache-dir")
    infer_parser.add_argument("--offline", action="store_true")
    infer_parser.add_argument("--pair-batch", type=int, default=2)
    infer_parser.add_argument("--shard-index", type=int, default=0)
    infer_parser.add_argument("--num-shards", type=int, default=1)
    infer_parser.add_argument("--max-samples", type=int)
    infer_parser.add_argument("--output", type=Path, required=True)
    infer_parser.set_defaults(handler=infer)

    merge_parser = commands.add_parser("merge", help="validate and combine inference shards")
    merge_parser.add_argument("--input", dest="inputs", type=Path, action="append", required=True)
    merge_parser.add_argument("--output", type=Path, required=True)
    merge_parser.set_defaults(handler=merge)

    eval_parser = commands.add_parser("evaluate", help="score retained maps against masks")
    eval_parser.add_argument("--manifest", type=Path, required=True)
    eval_parser.add_argument("--data-root", type=Path, required=True)
    eval_parser.add_argument("--run-dir", type=Path, required=True)
    eval_parser.add_argument("--layer", type=int, required=True)
    eval_parser.add_argument("--median3", action=argparse.BooleanOptionalAction, default=True)
    eval_parser.add_argument("--threshold", type=float)
    eval_parser.add_argument("--fit-splits", type=comma_strings, default=comma_strings("train,val"))
    eval_parser.add_argument("--output", type=Path, required=True)
    eval_parser.set_defaults(handler=evaluate)

    test_parser = commands.add_parser("self-test", help="run the download-free protocol smoke test")
    test_parser.set_defaults(handler=self_test)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if hasattr(args, "num_shards") and not 0 <= args.shard_index < args.num_shards:
        raise ValueError("require 0 <= shard-index < num-shards")
    args.handler(args)


if __name__ == "__main__":
    main()
