# Experiment index

This file indexes the runnable command surface. It is synchronized to Overleaf
commit `8148436e471f67e21434cf9b99ebfb0ef0664830`;
[PAPER_COVERAGE.md](PAPER_COVERAGE.md) distinguishes exact
reruns from retained-only analyses and figures. Raw dataset images, checkpoints,
and activation maps are regenerated rather than redistributed.

| Paper experiment | Command surface | Retained evidence |
|---|---|---|
| CocoGlide headline and layer calibration | `prepare_cocoglide.py`; `trail infer`; `trail evaluate` | `results/headline/` |
| Aligned-real specificity | headline commands with `--image-column real_image` | `results/paired_real/` |
| Raw-pixel and median-filter controls | emitted by `trail infer`; `trail evaluate --no-median3` | `results/headline/` |
| Per-image calibration and patch-grid ceiling | `analyze_per_image_diagnostics.py` after headline and Detective SAM evaluation | `results/headline/per_image_variance*` |
| Haar dose | four headline runs with strengths `.05,.1,.2,.4` | `results/alpha_dose/` |
| 3 x 3 perturbation/application matrix | `trail infer` over the grid below | `results/application_matrix/` |
| Sixteen-encoder depth/scale study | `trail infer --layers all`; `analyze_layer_sweep.py`; `combine_model_family.py` | `results/model_family/` |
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
  --splits test \
  --model dinov3_vit7b16 --layers 36 \
  --family haar --strength .2 --application global --replicates 1 \
  --output runs/cocoglide-headline

uv run trail evaluate \
  --manifest work/cocoglide/manifest.csv \
  --data-root work/cocoglide \
  --run-dir runs/cocoglide-headline \
  --layer 36 --threshold 0.0025980165154915157 \
  --output evaluations/cocoglide-headline
```

Omit `--threshold` only when fitting on development splits. Never refit a
threshold on a paper test or transfer cohort. Use the exact retained threshold
above for reproduction; `.0026` is only its rounded paper rendering.

The command above deliberately reads only the 80 held-out test images. The
frozen block, filter, and threshold come from the 320-source development cohort;
do not mix those development rows into the reported test summary. For an
aligned-real test control, repeat inference with both `--splits test` and
`--image-column real_image`.

## Haar dose

The four-dose check is development-only. For each strength in `.05`, `.1`,
`.2`, and `.4`, run global Haar inference with `--splits train,val`, then run
`trail evaluate` without `--threshold` on that development-only run. Do not use
the 80 test sources to choose the dose.

## Perturbation/application matrix

Run the Cartesian product below while leaving model, block, and filtering
unchanged:

| Family | Strength | Replicates | Applications |
|---|---:|---:|---|
| Haar | 0.2 | 1 | `global`, `local_canvas`, `independent_crop` |
| Gaussian noise | 2.0 (8-bit units) | 3 | same three |
| Gaussian blur | 2.0 pixels | 1 | same three |

Each CocoGlide cell uses two explicit runs: `--splits train,val` to fit that
cell's threshold, followed by `--splits test` and an evaluation using the frozen
cell threshold for held-out reporting. Use fresh output directories for every
cell and split role. The TGIF2 development sweep uses the identical nine
settings on `data/splits/tgif2_development_80.csv`; because that transfer table
reports threshold-free AUROC, no TGIF2 threshold is fitted. The TGIF2
confirmation cohort is never used to select a cell.

```bash
uv run trail infer \
  --manifest work/cocoglide/manifest.csv --data-root work/cocoglide \
  --splits train,val --model dinov3_vit7b16 --layers 36 \
  --family FAMILY --strength STRENGTH --application APPLICATION \
  --replicates REPLICATES --output runs/matrix/CELL-development
uv run trail evaluate \
  --manifest work/cocoglide/manifest.csv --data-root work/cocoglide \
  --run-dir runs/matrix/CELL-development --layer 36 \
  --output evaluations/matrix/CELL-development

uv run trail infer \
  --manifest work/cocoglide/manifest.csv --data-root work/cocoglide \
  --splits test --model dinov3_vit7b16 --layers 36 \
  --family FAMILY --strength STRENGTH --application APPLICATION \
  --replicates REPLICATES --output runs/matrix/CELL-test
uv run trail evaluate \
  --manifest work/cocoglide/manifest.csv --data-root work/cocoglide \
  --run-dir runs/matrix/CELL-test --layer 36 \
  --threshold FROZEN_CELL_THRESHOLD --output evaluations/matrix/CELL-test
```

## Depth and scale

For each of the sixteen keys in `configs/models.json`, run all blocks on the
CocoGlide cohort:

```bash
uv run trail infer \
  --manifest work/cocoglide/manifest.csv --data-root work/cocoglide \
  --splits train,val,test \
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
`results/model_family/`. After all sixteen per-model analyses exist, combine
them into the two family tables with one `--analysis` argument per model:

```bash
uv run python scripts/combine_model_family.py \
  --analysis dino_vits16=evaluations/models/dino_vits16 \
  --analysis dino_vitb16=evaluations/models/dino_vitb16 \
  --analysis dinov2_vits14=evaluations/models/dinov2_vits14 \
  --analysis dinov2_vitb14=evaluations/models/dinov2_vitb14 \
  --analysis dinov2_vitl14=evaluations/models/dinov2_vitl14 \
  --analysis dinov2_vitg14=evaluations/models/dinov2_vitg14 \
  --analysis dinov2_vits14_reg=evaluations/models/dinov2_vits14_reg \
  --analysis dinov2_vitb14_reg=evaluations/models/dinov2_vitb14_reg \
  --analysis dinov2_vitl14_reg=evaluations/models/dinov2_vitl14_reg \
  --analysis dinov2_vitg14_reg=evaluations/models/dinov2_vitg14_reg \
  --analysis dinov3_vits16=evaluations/models/dinov3_vits16 \
  --analysis dinov3_vits16plus=evaluations/models/dinov3_vits16plus \
  --analysis dinov3_vitb16=evaluations/models/dinov3_vitb16 \
  --analysis dinov3_vitl16=evaluations/models/dinov3_vitl16 \
  --analysis dinov3_vith16plus=evaluations/models/dinov3_vith16plus \
  --analysis dinov3_vit7b16=evaluations/models/dinov3_vit7b16 \
  --output-dir comparisons/model-family
```

Input size is always 448 pixels, so `/16` encoders produce native 28 x 28 maps
and `/14` encoders produce native 32 x 32 maps. The family study reports
per-model patch AUROC and paired edited-minus-aligned-real AUROC at each native
grid. Fixed or oracle Dice is not compared across these grid geometries. The
28 x 28 matched geometry in the main table applies to the DINOv3-/16 headline
and Detective SAM comparison, not to every encoder in this family sweep.

## Sharding

TRAIL and Detective SAM inference select samples by `row_index % num_shards`.
Independent workers therefore need no shared state:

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

After evaluating TRAIL and Detective SAM on the same explicit test-only
manifest, reproduce the paper's paired source-bootstrap comparison with:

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

## Diagnostics and paper-facing artifacts

After the explicit test-only headline and Detective SAM evaluations, rebuild
the 80-image calibration and patch-grid-ceiling analysis with:

```bash
uv run python scripts/analyze_per_image_diagnostics.py \
  --manifest work/cocoglide/manifest.csv \
  --data-root work/cocoglide \
  --trail-run runs/cocoglide-headline \
  --trail-evaluation evaluations/cocoglide-headline \
  --detective-sam-evaluation evaluations/detective-sam-cocoglide \
  --split test --expected-images 80 \
  --output comparisons/cocoglide-per-image-diagnostics
```

This analyzer requires exactly the held-out identities and cross-checks the
provided evaluation values against the underlying maps. Its oracle thresholds
and oracle Dice use ground truth and are diagnostic only.

The paper-facing CSV, Markdown, and TeX tables can be rebuilt without model
downloads from the checksummed retained evidence:

```bash
uv run python scripts/build_paper_tables.py \
  --results-dir results --output-dir comparisons/paper-tables
```

After regenerating the CocoGlide test inputs and both test-only method runs,
rebuild the fixed three-case qualitative comparison with:

```bash
uv run python scripts/build_qualitative_figure.py \
  --manifest work/cocoglide/manifest.csv \
  --data-root work/cocoglide \
  --trail-run runs/cocoglide-headline \
  --detective-run runs/detective-sam-cocoglide \
  --output-dir comparisons/cocoglide-qualitative --pdf
```

The selected cases are fixed by source ID in the script. The rendered source
pixels remain subject to upstream CocoGlide/COCO licensing; the repository MIT
license applies only to repository-authored code.
