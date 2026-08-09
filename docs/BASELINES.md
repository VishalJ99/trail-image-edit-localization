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

## WaRPAD-stitch

The paper includes a localization-preserving adaptation of WaRPAD's published
crop-wise DINO scoring design. It retains DINOv2-L/14, a 896 x 896 image, sixteen
non-overlapping 224 x 224 crops, Haar alpha 0.1, and final normalized CLS
features. Instead of averaging sixteen scores into one detection score, it
stitches them into a coarse 4 x 4 map.

```bash
uv run python scripts/run_warpad_stitch.py \
  --manifest work/cocoglide/manifest.csv \
  --data-root work/cocoglide \
  --output runs/warpad-stitch

uv run trail evaluate \
  --manifest work/cocoglide/manifest.csv \
  --data-root work/cocoglide \
  --run-dir runs/warpad-stitch --layer 24 --no-median3 \
  --output evaluations/warpad-stitch
```

The 4 x 4 grid and strict patch-label rule make some small masks unevaluable;
the paper therefore reports the evaluable subset and labels this control as an
adaptation, not an official WaRPAD localization model.
