# Paper coverage

This is the auditable bridge between the public repository and **“Perturb and
See: Frozen DINO Localizes Image Edits Without a Localizer”** at Overleaf commit
`8148436e471f67e21434cf9b99ebfb0ef0664830`. It records what can be rerun from
public inputs, what evidence is
retained, and where the paper intentionally stops. A later paper revision must
update this file before the repository can again claim full paper coverage.

## Status vocabulary

- **Rerunnable** — public acquisition/preparation, mask-blind inference,
  evaluation, and the paper-facing aggregation are available. Upstream access
  approval and suitable hardware may still be required.
- **Rerunnable core; retained aggregate** — the data, inference, and base metric
  path are public, while the exact compact paper analysis is primarily supplied
  as checksummed retained evidence.
- **Retained only** — the artifact is included for audit or presentation, but
  the inputs needed to rebuild that exact artifact are not redistributed.

All CocoGlide reporting roles are explicit: `train,val` denotes the 320-source
development cohort and `test` denotes the 80-source held-out cohort. A command
that reports a paper test number must not silently summarize all three splits.

## Eleven experiment groups

| # | Experiment and paper role | Public command/code path | Frozen cohort and retained evidence | Status |
|---:|---|---|---|---|
| 1 | **CocoGlide headline TRAIL localization.** DINOv3 ViT-7B/16, block 36, global two-level Haar attenuation at alpha .2, reflect-padded median3, fixed threshold 0.0025980165154915157 (reported as .0026). | `scripts/prepare_cocoglide.py`; `trail infer --splits test`; `trail evaluate --threshold 0.0025980165154915157` | `data/splits/cocoglide_400.csv`; `results/headline/selected_test_per_image.csv`; headline rows in `results/main_comparison.csv` | **Rerunnable**, conditional on gated DINOv3 access and a suitable CUDA GPU. |
| 2 | **Raw-map, median-filter, and raw-pixel controls.** Tests whether filtering or pixel-space perturbation magnitude explains the map. | One headline `trail infer` run retains token maps and `pixel_rms`; evaluate normally and with `--no-median3`. | `results/headline/selected_test_per_image.csv`; `results/headline/late_layers_35_40.csv` | **Rerunnable core; retained aggregate.** Do not infer again merely to switch median filtering. |
| 3 | **Aligned-real specificity.** Applies the edit mask only after mask-blind inference on the authentic source and reports edited-minus-aligned-real AUROC. | Repeat test inference with `--image-column real_image --splits test`; evaluate fake and real maps on the same manifest; use paired source aggregation. | `results/paired_real/per_source_metrics.csv`; `results/paired_real/summary.json` | **Rerunnable.** Fake and real maps must use the same encoder, layer, perturbation, and grid. |
| 4 | **Detective SAM supervised reference.** Released checkpoint and threshold .5, with probability maps block-averaged to the headline 28 x 28 grid. | Pinned external checkout plus `scripts/run_detective_sam.py --splits test`; `scripts/evaluate_detective_sam.py`; paired comparison via `scripts/compare_methods.py`. | `results/detective_sam/per_image.csv`; `results/detective_sam/summary.json`; `results/main_comparison.csv` | **Rerunnable**, conditional on the external release and checkpoints. The main comparison uses matched-grid metrics, not its native-resolution segmentation as an interchangeable result. |
| 5 | **Per-image calibration and resolution diagnostics.** Fixed versus oracle Dice, oracle-threshold spread, method win rate, mask-area associations, and the 28 x 28 patch-grid ceiling. | Regenerate headline and Detective SAM per-image maps, then run the paper diagnostic analyzer (`scripts/analyze_per_image_diagnostics.py`). Ground truth is used only in this evaluation stage. | `results/headline/per_image_variance.csv`; `results/headline/per_image_variance_summary.json`; `figures/localization_fixed_vs_oracle_paper.png` | **Rerunnable analysis.** Oracle values consume ground truth and are diagnostic, never deployable test thresholds. The analyzer emits an expanded schema-v1 summary; shared paper metrics reproduce the retained summary, while the JSON serialization is not a legacy byte-for-byte target. |
| 6 | **TGIF2 supplied-splice transfer.** Frozen CocoGlide settings on 720 variation-0 splices from 80 authentic sources, separated into 400 semantic and 320 random-mask edits, with aligned-real and Detective SAM comparisons. | `scripts/acquire_tgif2.py`; pinned metadata checkout; `scripts/prepare_tgif2.py`; test-only TRAIL/real/Detective SAM inference; evaluation and source-macro paired aggregation. | `data/splits/tgif2_confirmation_80.csv`; `data/splits/tgif2_confirmation_samples.csv`; `results/tgif2/` | **Rerunnable core; retained aggregate.** Requires about 15.7 GB of official archives and at least 35 GB temporary space. Semantic-versus-random differences are regime differences, not isolated causal effects of semantics. |
| 7 | **Generator-free FPI/PII transfer.** Tests whether the spatial response persists when edits are constructed without a generator. | `scripts/prepare_classical_edits.py`; unchanged test-only TRAIL, aligned-real, and Detective SAM inference/evaluation; paired aggregation by `edit_type`. | `results/classical_edits/`; FPI/PII rows in `results/main_comparison.csv` | **Rerunnable core; retained aggregate.** Primary evaluation uses effective-change masks after RGB quantization. |
| 8 | **Sixteen-encoder depth and scale study.** Selects one late block per DINO-family encoder on development data and reports held-out edited AUROC plus paired edited-minus-real AUROC. | `trail infer --layers all --splits train,val,test` for fake and real images; `scripts/analyze_layer_sweep.py` per model; `scripts/combine_model_family.py` across all sixteen analyses. | `configs/models.json`; `results/model_family/`; `figures/model_family_evidence.png` | **Rerunnable.** `/16` models use native 28 x 28 maps and `/14` models native 32 x 32 maps. No fixed/oracle Dice is compared across those grids. |
| 9 | **Perturbation/application 3 x 3 matrix.** Haar, Gaussian noise, and Gaussian blur under global, local-in-canvas, and independent-crop application. | Nine explicit development runs and nine test runs on CocoGlide; the identical nine threshold-free AUROC settings on the source-disjoint TGIF2 development cohort. | `results/application_matrix/`; `figures/application_matrix.png` | **Rerunnable core; retained aggregate.** Cell thresholds come only from CocoGlide development data; the TGIF2 confirmation cohort is not a selection set. |
| 10 | **Haar-dose check.** Alpha .05, .1, .2, and .4 on development data. | Four `trail infer --splits train,val` runs followed by development-only evaluation without a supplied threshold. | `results/alpha_dose/`; `figures/alpha_dose_dev.png` | **Rerunnable.** This is a robustness check, not test-set dose selection. |
| 11 | **WaRPAD-stitch localization control.** Keeps the published crop-wise DINOv2-L/14 construction as a 4 x 4 map instead of pooling it to one detection score. | `scripts/run_warpad_stitch.py` on explicit development and test splits; development threshold fit followed by frozen-threshold test evaluation; see `docs/BASELINES.md`. | `results/warpad_stitch/` | **Rerunnable.** The manuscript uses threshold-free AUROC on 45 evaluable test images. Dice is not compared across its 4 x 4 grid and the 28 x 28 headline grid. |

The mechanically assembled paper tables are retained as
`results/main_comparison.csv` and
`results/application_matrix/tgif2_semantic_dev.csv`. Use
`scripts/build_paper_tables.py` to rebuild paper-facing table authorities from
their public retained inputs. Identity/count/configuration mismatches must fail;
numeric comparisons follow the `0.0005` absolute tolerance in
[REPRODUCIBILITY.md](REPRODUCIBILITY.md).

## Qualitative and rendered artifacts

`figures/cocoglide_pipeline_comparison.png` is retained for immediate audit and
is also **rerunnable from public inputs**. The repository does not commit the
three raw CocoGlide inputs, TRAIL activation maps, or Detective SAM probability
arrays; reacquire CocoGlide and rerun both methods on the explicit test split,
then use `scripts/build_qualitative_figure.py`. The calibration, depth/scale,
dose, and application-matrix figures are rebuilt from retained compact evidence
using `results/reproduction.txt`.

The public dose and application-matrix PNGs are deterministic audit views of
the values used by the current paper. Same-named legacy PNG variants retained
in Overleaf are not included by `main.tex` and are not byte authorities for this
repository; the current tables and retained numeric evidence are authoritative.

The qualitative composite contains rendered third-party CocoGlide/COCO image
pixels. Those pixels remain governed by the upstream dataset and source-image
terms and are not relicensed by this repository's MIT license. Before republishing
or adapting the figure, confirm the applicable provider terms and preserve the
paper citation/provenance. Raw third-party images and checkpoints must not be
added to this repository.

## Interpretation and untested boundaries

The repository supports a findings/characterization claim: frozen DINO patch
tokens expose a spatial edit signal. It does not establish that TRAIL replaces a
trained localizer, that oracle thresholds are available at inference time, or
that semantic-mask versus random-mask TGIF2 differences have one isolated
cause.

The paper does not test global retouching, fully generated images as a
localization benchmark, recompression, resizing, adversarial post-processing,
or a stable cross-domain threshold-selection procedure. Native high-resolution
Detective SAM output is also outside the matched 28 x 28 main comparison. These
boundaries must remain explicit in derivative claims and README summaries.

## Verification boundary

The download-free tests validate numerical primitives, manifests, command
contracts, and retained checksums. They do not reproduce model inference.
End-to-end completion for a group requires:

1. exact cohort identities and split roles;
2. pinned dataset/model/baseline revisions and configuration;
3. mask-blind inference followed by separate mask-aware evaluation;
4. exact counts and metadata, plus aggregate metrics within `0.0005` absolute
   of retained evidence;
5. a caller-local `reproduction.txt` beside newly retained outputs.
