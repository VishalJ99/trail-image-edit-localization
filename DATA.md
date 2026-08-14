# Data manifest

- `data/splits/cocoglide_400.csv` — frozen 400-source CocoGlide development/test cohort with upstream row identities and fold assignments.
- `data/splits/tgif2_confirmation_80.csv` — frozen 80-source TGIF2 confirmation cohort.
- `data/splits/tgif2_confirmation_samples.csv` — condition-level manifest for the retained 720-image TGIF2 confirmation result.
- `data/splits/tgif2_development_80.csv` — source-disjoint 80-source TGIF2 perturbation-matrix development cohort.
- `configs/models.json` — pinned identities and architectural contracts for all sixteen DINO-family encoders.
- `results/` — compact CSV/JSON evidence exported from the frozen paper experiments; integrity is recorded in `results/checksums.sha256`, and experiment-level rerun status is recorded in `docs/PAPER_COVERAGE.md`.
- `figures/` — rendered paper figures derived from retained evidence; rebuilding and provenance are described in `results/reproduction.txt`; the qualitative CocoGlide composite includes third-party image pixels governed by upstream terms.
- `docs/PAPER_COVERAGE.md` — paper-commit-specific map from all eleven experiment groups to code, cohorts, retained evidence, and reproduction status.
- `work/`, `runs/`, `evaluations/`, and `comparisons/` — ignored caller-controlled locations for downloaded inputs and regenerated artifacts.
