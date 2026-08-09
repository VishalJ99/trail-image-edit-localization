# Dataset and model provenance

This repository contains cohort definitions and derived aggregate measurements,
not third-party images or checkpoints. Running an acquisition script does not
change the upstream license. Review and accept each provider's current terms
before downloading or redistributing its assets.

## CocoGlide

- Provider: [`nebula/CocoGlide`](https://huggingface.co/datasets/nebula/CocoGlide)
- Frozen dataset revision: `275f045df7caa2544dd28de7fa86b044ab661bd0`
- Frozen parquet SHA-256:
  `b3840c275aab610036208cdf922c42592b3ee3d558e966b7533cdd8d4c469caf`
- Paper cohort: `data/splits/cocoglide_400.csv`

`scripts/prepare_cocoglide.py` verifies the parquet and each selected row before
writing 448 x 448 images and masks. The selected 400 sources are split into 320
development and 80 held-out test sources.

## TGIF2

- Provider: [`IDLabMedia/tgif-dataset`](https://github.com/IDLabMedia/tgif-dataset)
- Frozen metadata commit: `fc5c557bd1a2d49a5dabc3676a54cfc44798f4ea`
- Confirmation cohort: `data/splits/tgif2_confirmation_80.csv`
- Source-disjoint development cohort: `data/splits/tgif2_development_80.csv`

The public release does not offer individual testing images. The bounded
acquisition script downloads only the 15 official testing archives needed for
the supplied-splice experiment, then records byte counts and SHA-256 hashes.
Training, validation, bounding-box-only, and fully regenerated archives are not
downloaded.

## Frozen encoders

`configs/models.json` is the machine-readable authority for model identifiers,
source repositories, checkpoint revisions, architectural dimensions, and
register-token counts. Runtime loading fails closed if observed architecture
does not match the manifest.

- DINO: [`facebookresearch/dino`](https://github.com/facebookresearch/dino)
- DINOv2 and register variants:
  [`facebookresearch/dinov2`](https://github.com/facebookresearch/dinov2)
- DINOv3 checkpoints:
  [`facebook/dinov3`](https://huggingface.co/facebook/dinov3)

The large headline checkpoint can require provider-side access approval. The
runner uses normal Hugging Face authentication/cache behavior and never embeds
credentials.

## Baseline assets

Detective SAM v2 is loaded from its
[`Gertlek/DetectiveSAMv2`](https://huggingface.co/Gertlek/DetectiveSAMv2)
release at the pinned revision and checksums listed in
`scripts/run_detective_sam.py`. WaRPAD-stitch uses the pinned DINOv2-L/14
checkpoint and a repository-authored adaptation of the published crop-wise
scoring design.

## Classical edits

FPI is implemented directly from its interpolation definition. PII uses
`pie-torch==0.0.1`; the preparation script verifies its version and records the
wheel hash and upstream implementation revision. These edits are generated from
the 80 CocoGlide test sources, so the underlying image terms still apply.
