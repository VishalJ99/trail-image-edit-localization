# Reproducibility guide

Commands below are run from the repository root. They use only repository-relative
paths; change `work/`, `runs/`, and `evaluations/` if large artifacts should live
on another volume. Those directories are ignored by Git.

## 1. Environment

Reference: Python 3.11 and the exact package versions in `uv.lock`.

```bash
uv sync --frozen --extra inference --extra data --extra dev
uv run trail self-test
uv run pytest
```

The numerical tests and self-test require no network or GPU. Inference uses CUDA
by default; smaller encoders can also be exercised with `--device cpu`.

## 2. CocoGlide

Download and prepare the exact 400-source cohort (320 development, 80 test):

```bash
uv run python scripts/prepare_cocoglide.py --output work/cocoglide
```

The script pins both the public dataset revision and parquet SHA-256, verifies
every source identity, constructs the canonical edited image, and emits a
portable manifest. The full headline inference is:

```bash
uv run trail infer \
  --manifest work/cocoglide/manifest.csv --data-root work/cocoglide \
  --splits test \
  --model dinov3_vit7b16 --layers 36 \
  --family haar --strength .2 --application global --replicates 1 \
  --output runs/cocoglide-headline

uv run trail evaluate \
  --manifest work/cocoglide/manifest.csv --data-root work/cocoglide \
  --run-dir runs/cocoglide-headline --layer 36 \
  --threshold 0.0025980165154915157 \
  --output evaluations/cocoglide-headline
```

For a real model smoke test, add `--max-samples 1`. Use a smaller model such as
`dinov3_vits16` when the headline checkpoint does not fit locally; this validates
the adapter but is not a reproduction of headline numbers.

The paper's block, median filter, and threshold were selected on the 320-source
development cohort before this command. The held-out headline summary above
must remain test-only. The paired-real test control changes only inference
input:

```bash
uv run trail infer \
  --manifest work/cocoglide/manifest.csv --data-root work/cocoglide \
  --splits test \
  --image-column real_image --model dinov3_vit7b16 --layers 36 \
  --family haar --strength .2 --application global \
  --output runs/cocoglide-real
```

Evaluation deliberately applies the edit mask only after this real-image run.
Development-only selection and the nine-cell perturbation sweep are specified
in [EXPERIMENTS.md](EXPERIMENTS.md); their outputs must not be pooled into the
held-out headline summary.

## 3. TGIF2 supplied-splice transfer

The provider packages the required testing assets as 15 archives totaling about
15.7 GB. Prepare at least 35 GB of temporary space.

```bash
uv run python scripts/acquire_tgif2.py --output work/tgif2-archives
git clone https://github.com/IDLabMedia/tgif-dataset.git work/tgif2-metadata
git -C work/tgif2-metadata checkout fc5c557bd1a2d49a5dabc3676a54cfc44798f4ea

uv run python scripts/prepare_tgif2.py \
  --archives work/tgif2-archives \
  --metadata work/tgif2-metadata \
  --cohort data/splits/tgif2_confirmation_80.csv \
  --output work/tgif2-confirmation
```

Use `work/tgif2-confirmation/fake-bundle/manifest.csv` with `trail infer` and
`--splits test`, set `--data-root` to the `fake-bundle`, and transfer block 36
plus threshold `0.0025980165154915157` unchanged. The development matrix uses
`tgif2_development_80.csv` in a separate output directory. The two cohort files
are source-disjoint.

## 4. Classical edits

Generate FPI and PII from the prepared CocoGlide test sources:

```bash
uv sync --frozen --extra classical
uv run python scripts/prepare_classical_edits.py self-test
uv run python scripts/prepare_classical_edits.py prepare \
  --source-bundle work/cocoglide --output work/classical-edits
```

Then pass `work/classical-edits/manifest.csv` through the unchanged headline
and Detective SAM commands with `--splits test`. Primary masks are
effective-change masks: pixels whose quantized RGB values actually differ from
the source.

## 5. Baselines

Baseline installation and pinned upstream revisions are documented in
[BASELINES.md](BASELINES.md). Both inference runners receive the image only;
masks are opened by their evaluation stage.

## 6. Expected resources

| Run | Practical requirement |
|---|---|
| Core tests | CPU, under one minute |
| DINOv3 small one-image smoke | CPU or modest CUDA GPU; checkpoint download |
| DINOv3 ViT-7B headline | CUDA GPU with roughly 24 GB or more; use `--pair-batch 1` if needed |
| Held-out CocoGlide headline | 80 images x two encoder passes |
| CocoGlide development selection | 320 images per candidate configuration |
| Full 16-model sweep | one all-layer fake and real run per encoder |
| TGIF2 confirmation | 720 edits plus 160 aligned-real controls; 15.7 GB source download |

No timing claim is made because throughput varies substantially by GPU and
checkpoint cache. Every runner prints per-sample progress and supports bounded
smoke runs; TRAIL and Detective SAM also support deterministic sharding.

## 7. Model-family geometry

All encoder-study inputs are 448 x 448. DINO and DINOv3 `/16` models therefore
produce 28 x 28 token maps, while DINOv2 `/14` models produce 32 x 32 maps. The
family experiment compares threshold-free AUROC within each model's native grid
and paired edited-minus-aligned-real AUROC on that same grid. It does not compare
fixed or oracle Dice across 28 x 28 and 32 x 32 maps. Main-table TRAIL and
Detective SAM results remain matched at 28 x 28.

## 8. Verify retained evidence

```bash
shasum -a 256 -c results/checksums.sha256
shasum -a 256 -c figures/checksums.sha256
```

The retained tables are evidence from the frozen paper runs, not outputs of the
download-free unit tests. Reproduction should compare regenerated summaries to
them under this concrete contract:

- sample/source identities, counts, split labels, revisions, selected layers,
  and configuration fields must match exactly;
- each finite aggregate metric may differ by at most `0.0005` absolute, half of
  one unit at the paper's three-decimal reporting precision;
- any larger difference is a reproduction mismatch requiring investigation.

Checksums verify the retained files byte-for-byte. They do not establish that a
new GPU inference run matches; use the comparison contract above and the exact
status in [PAPER_COVERAGE.md](PAPER_COVERAGE.md).
