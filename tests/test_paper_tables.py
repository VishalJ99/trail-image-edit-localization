import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def load_script():
    path = ROOT / "scripts" / "build_paper_tables.py"
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_rebuilt_csvs_match_retained_tables_byte_for_byte(tmp_path):
    module = load_script()
    outputs = module.build_tables(RESULTS, tmp_path)

    assert outputs["main_csv"].read_bytes() == (RESULTS / "main_comparison.csv").read_bytes()
    assert (
        outputs["application_csv"].read_bytes()
        == (RESULTS / "application_matrix/tgif2_semantic_dev.csv").read_bytes()
    )
    assert "scripts/build_paper_tables.py" in outputs["reproduction"].read_text()


def test_readable_tables_cover_five_regimes_and_full_application_grid(tmp_path):
    module = load_script()
    outputs = module.build_tables(RESULTS, tmp_path)

    main_markdown = outputs["main_markdown"].read_text()
    for label in ("CocoGlide", "TGIF2 semantic", "TGIF2 random", "FPI", "PII"):
        assert f"| {label} |" in main_markdown
    assert "† Paired 95% confidence interval includes zero." in main_markdown

    application_rows = module.build_application_rows(RESULTS)
    assert len(application_rows) == 9
    assert {(row["perturbation"], row["application"]) for row in application_rows} == {
        (perturbation, application)
        for perturbation in module.PERTURBATIONS
        for application in module.APPLICATIONS
    }
    application_markdown = outputs["application_markdown"].read_text()
    assert application_markdown.count("**") == 12
    assert "| Gaussian blur | Independent crops | .610 | .389 |" in application_markdown
