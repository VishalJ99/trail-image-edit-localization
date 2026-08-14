# TRAIL: frozen DINO patch-drift localization

Official reproducibility repository for **“Perturb and See: Frozen DINO Localizes
Image Edits Without a Localizer.”**

TRAIL (**Tr**aining-free localization of **AI**-image edits from patch-token
drift) turns a frozen vision transformer into a dense edit localizer. It compares
corresponding patch tokens before and after one deterministic, mask-blind Haar
perturbation. The headline system has no learned localization head and performs
no parameter updates.

![TRAIL and Detective SAM examples](figures/cocoglide_pipeline_comparison.png)

## What is included

- A small installable Python package with the exact perturbation, token-drift,
  spatial filtering, patch-label, metric, threshold-selection, and bootstrap
  primitives.
- Frozen, revision-pinned adapters for all 16 DINO-family encoders in the paper.
- Public-data preparation for the exact CocoGlide and TGIF2 cohorts.
- Portable runners for TRAIL, Detective SAM, and the WaRPAD-stitch control.
- Classical FPI/PII edit generation and evaluation support.
- Compact retained per-image/per-source evidence for the paper tables and
  figures, plus SHA-256 checksums. Retained files provide an immediate audit
  surface; the prerequisites and exact rerun status of each experiment are
  listed in
  [Paper coverage](docs/PAPER_COVERAGE.md).

Raw dataset images, model checkpoints, and activation maps are intentionally not
copied into Git. The retained qualitative composite does contain rendered
CocoGlide/COCO image pixels and remains subject to the upstream dataset terms;
the MIT license does not relicense them. The scripts acquire inputs from their
original providers and write generated artifacts below a caller-selected
directory.

This repository was checked against the paper at Overleaf commit
`8148436e471f67e21434cf9b99ebfb0ef0664830`.
See [Paper coverage](docs/PAPER_COVERAGE.md) before starting a full rerun.

## Paper results at a glance

Patch AUROC at matched evaluation geometry:

| Dataset / regime | TRAIL | Detective SAM v2 | Paired gap |
|---|---:|---:|---:|
| CocoGlide GLIDE inpainting | 0.903 | 0.912 | -0.009 |
| TGIF2 semantic splices | 0.811 | 0.904 | -0.092 |
| TGIF2 random-mask splices | 0.727 | 0.758 | -0.031 |
| FPI classical edits | 0.850 | 0.894 | -0.044 |
| PII classical edits | 0.855 | 0.864 | -0.009 |

The full paired confidence intervals, fixed/oracle Dice, aligned-real controls,
and per-image measurements live in `results/`; the paper's interpretation is
more nuanced than the point estimates alone.

## Five-minute, download-free check

Python 3.11 is the reference interpreter. With
[uv](https://docs.astral.sh/uv/) installed:

```bash
git clone https://github.com/VishalJ99/trail-image-edit-localization.git
cd trail-image-edit-localization
uv sync --frozen --extra dev
uv run trail self-test
uv run pytest
```

The self-test exercises the complete numerical core without downloading a
dataset or checkpoint. See [Reproducibility](docs/REPRODUCIBILITY.md) for a
one-image inference smoke test and full experiment commands.

## Headline configuration

| Component | Frozen paper setting |
|---|---|
| Encoder | DINOv3 ViT-7B/16 |
| Input / map | 448 x 448 RGB / 28 x 28 patches |
| Readout | block 36 patch tokens; CLS and registers excluded |
| Perturbation | global two-level Haar detail attenuation, alpha = 0.2 |
| Score | cosine drift between corresponding patch tokens |
| Filter | reflect-padded 3 x 3 median |
| Fixed threshold | 0.0025980165154915157 (reported as 0.0026), fitted on CocoGlide development folds |

Inference never reads a mask. Masks enter only through the separate `trail
evaluate` command.

## Repository map

```text
configs/       pinned model identities and revisions
data/splits/   frozen public cohort definitions
docs/          experiment, data, baseline, and reproduction guides
figures/       paper figures derived from retained evidence
results/       compact paper results; no raw images or model outputs
scripts/       dataset preparation and baseline runners
src/trail/     reusable inference and evaluation implementation
tests/         download-free protocol tests
```

Start with [Paper coverage](docs/PAPER_COVERAGE.md) for the audit boundary, then
use [the experiment index](docs/EXPERIMENTS.md) for runnable commands.

## License and citation

Repository-authored code is released under the [MIT License](LICENSE). Dataset,
model, and baseline assets retain their providers' terms and are not relicensed
here; see [Dataset and model provenance](docs/DATASETS.md). Citation metadata is
provided in [`CITATION.cff`](CITATION.cff).
