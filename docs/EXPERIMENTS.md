# Experiment index

This file is the bridge between the paper and the runnable repository. Every
paper experiment is represented by source code, a frozen cohort definition,
and compact retained evidence. Raw images, checkpoints, and activation maps are
regenerated rather than redistributed.

| Paper experiment | Command surface | Retained evidence |
|---|---|---|
| CocoGlide headline and layer calibration | `prepare_cocoglide.py`; `trail infer`; `trail evaluate` | `results/headline/` |
| Aligned-real specificity | headline commands with `--image-column real_image` | `results/paired_real/` |
| Raw-pixel and median-filter controls | emitted by `trail infer`; `trail evaluate --no-median3` | `results/headline/` |
| Haar dose | four headline runs with strengths `.05,.1,.2,.4` | `results/alpha_dose/` |
| 3 x 3 perturbation/application matrix | `trail infer` over the grid below | `results/application_matrix/` |
| Sixteen-encoder depth/scale study | `trail infer --layers all` for every key in `configs/models.json` | `results/model_family/` |
| Detective SAM comparison | `run_detective_sam.py`; `evaluate_detective_sam.py` | `results/detective_sam/` |
| WaRPAD-stitch control | `run_warpad_stitch.py` | `results/warpad_stitch/` |
| TGIF2 supplied-splice transfer | `acquire_tgif2.py`; `prepare_tgif2.py`; headline/baseline commands | `results/tgif2/` |
| FPI/PII classical edits | `prepare_classical_edits.py`; headline/baseline commands | `results/classical_edits/` |

## Frozen TRAIL settings

The main run is:

```bash
uv run trail infer \
  --manifest work/cocoglide/manifest.csv \
  --data-root work/cocoglide \
  --model dinov3_vit7b16 --layers 36 \
  --family haar --strength .2 --application global --replicates 1 \
  --output runs/cocoglide-headline

uv run trail evaluate \
  --manifest work/cocoglide/manifest.csv \
  --data-root work/cocoglide \
  --run-dir runs/cocoglide-headline \
  --layer 36 --threshold .0026 \
  --output evaluations/cocoglide-headline
```

Omit `--threshold` only when fitting on development splits. Never refit a
threshold on a paper test or transfer cohort.

## Perturbation/application matrix

Run the Cartesian product below while leaving model, block, and filtering
unchanged:

| Family | Strength | Replicates | Applications |
|---|---:|---:|---|
| Haar | 0.2 | 1 | `global`, `local_canvas`, `independent_crop` |
| Gaussian noise | 2.0 (8-bit units) | 3 | same three |
| Gaussian blur | 2.0 pixels | 1 | same three |

Each cell is one `trail infer` call. Use a fresh output directory for every
cell. The TGIF2 development sweep uses the identical nine settings on
`data/splits/tgif2_development_80.csv`; the confirmation cohort is never used
to select a cell.

## Depth and scale

For each of the sixteen keys in `configs/models.json`, run all blocks on the
CocoGlide cohort:

```bash
uv run trail infer \
  --manifest work/cocoglide/manifest.csv --data-root work/cocoglide \
  --model MODEL_KEY --layers all \
  --family haar --strength .2 --application global \
  --output runs/models/MODEL_KEY-fake
```

Repeat with `--image-column real_image`. Select one block using development
folds only, then report that fixed block on the 80-image test split:

```bash
uv run python scripts/analyze_layer_sweep.py \
  --manifest work/cocoglide/manifest.csv --data-root work/cocoglide \
  --fake-run runs/models/MODEL_KEY-fake \
  --real-run runs/models/MODEL_KEY-real \
  --output evaluations/models/MODEL_KEY
```

The analyzer retains all development/test layer curves, records five
leave-one-fold-out selections as a stability diagnostic, chooses the final
block on all development sources, fits its threshold there, and only then
reports test metrics. The retained curves and selections from all models are in
`results/model_family/`.

## Sharding

All inference runners select samples by `row_index % num_shards`. Independent
workers therefore need no shared state:

```bash
uv run trail infer ... --num-shards 4 --shard-index 0 --output runs/shard-0
uv run trail infer ... --num-shards 4 --shard-index 1 --output runs/shard-1
uv run trail infer ... --num-shards 4 --shard-index 2 --output runs/shard-2
uv run trail infer ... --num-shards 4 --shard-index 3 --output runs/shard-3
uv run trail merge --input runs/shard-0 --input runs/shard-1 \
  --input runs/shard-2 --input runs/shard-3 --output runs/merged
```

`trail merge` verifies run invariants, source-file checksums, and sample
uniqueness before producing a combined run.

## Paired method comparison

After evaluating TRAIL and Detective SAM on the same manifest, reproduce the
paper's paired source-bootstrap comparison with:

```bash
uv run python scripts/compare_methods.py \
  --left evaluations/trail/per_image.csv \
  --right evaluations/detective-sam/per_image.csv \
  --left-name TRAIL --right-name DetectiveSAMv2 \
  --output comparisons/trail-vs-detective-sam
```

The command fails unless sample and source identities match, macro-averages
conditions within each source, and draws 10,000 paired source bootstrap samples.
For TGIF2 it also emits separate `mask_type` strata; classical edits use
`edit_type` strata.
