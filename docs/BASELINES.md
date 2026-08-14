# Baseline reproduction

All comparisons receive identical RGB inputs without masks. Ground-truth masks
are read only by the evaluation command. The wrappers preserve upstream model
choices and record or validate the exact revisions used for the paper.

## Detective SAM v2

Clone the inference-only Hugging Face release with Git LFS and select the paper
revision:

```bash
git lfs install
git clone https://huggingface.co/Gertlek/DetectiveSAMv2 work/DetectiveSAMv2
git -C work/DetectiveSAMv2 switch --detach 0fe19cecbfa8363875a45791bda312999aade9a0
uv venv work/dsam-venv --python 3.11
uv pip install --python work/dsam-venv/bin/python \
  -r work/DetectiveSAMv2/requirements.txt
uv pip install --python work/dsam-venv/bin/python -e .
```

The wrapper refuses to run unless the checkout revision, Detective SAM
checkpoint, and SAM2.1 backbone checksum match the paper contract.

```bash
work/dsam-venv/bin/python scripts/run_detective_sam.py \
  --repo work/DetectiveSAMv2 \
  --manifest work/cocoglide/manifest.csv \
  --data-root work/cocoglide \
  --splits test \
  --output runs/detective-sam-cocoglide

work/dsam-venv/bin/python scripts/evaluate_detective_sam.py \
  --manifest work/cocoglide/manifest.csv \
  --data-root work/cocoglide \
  --run-dir runs/detective-sam-cocoglide \
  --threshold .5 \
  --output evaluations/detective-sam-cocoglide
```

The probability map is bilinearly resized to 448 x 448 and block-averaged to
the matched 28 x 28 grid before scoring. The released sigmoid threshold is 0.5.
The explicit test split is required for the paper's 80-image summary; Detective
SAM does not use the CocoGlide development cohort for fitting.

## WaRPAD-stitch

The paper includes a localization-preserving adaptation of WaRPAD's published
crop-wise DINO scoring design. It retains DINOv2-L/14, a 896 x 896 image, sixteen
non-overlapping 224 x 224 crops, Haar alpha 0.1, and final normalized CLS
features. Instead of averaging sixteen scores into one detection score, it
stitches them into a coarse 4 x 4 map.

Fit its operating threshold on development rows only:

```bash
uv run python scripts/run_warpad_stitch.py \
  --manifest work/cocoglide/manifest.csv \
  --data-root work/cocoglide \
  --splits train,val \
  --output runs/warpad-stitch-development

uv run trail evaluate \
  --manifest work/cocoglide/manifest.csv \
  --data-root work/cocoglide \
  --run-dir runs/warpad-stitch-development --layer 24 --no-median3 \
  --output evaluations/warpad-stitch-development
```

The fitted threshold should match the retained value
`0.0026307838169608525`. Report the held-out subset from a separate test run:

```bash
uv run python scripts/run_warpad_stitch.py \
  --manifest work/cocoglide/manifest.csv \
  --data-root work/cocoglide \
  --splits test \
  --output runs/warpad-stitch-test

uv run trail evaluate \
  --manifest work/cocoglide/manifest.csv \
  --data-root work/cocoglide \
  --run-dir runs/warpad-stitch-test --layer 24 --no-median3 \
  --threshold 0.0026307838169608525 \
  --output evaluations/warpad-stitch-test
```

The 4 x 4 grid and strict patch-label rule make some small masks unevaluable;
the paper therefore reports the evaluable subset and labels this control as an
adaptation, not an official WaRPAD localization model. Its paper comparison is
threshold-free AUROC on the 45 evaluable test images. Dice from this 4 x 4 map
is not compared against 28 x 28 TRAIL or Detective SAM Dice because the grid
geometries differ.
