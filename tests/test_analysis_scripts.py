import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_script(name: str):
    path = ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_layer_selection_uses_development_macro_auroc():
    module = load_script("analyze_layer_sweep.py")
    rows = [
        {"layer": 1, "fake_auroc": 0.7},
        {"layer": 1, "fake_auroc": 0.8},
        {"layer": 2, "fake_auroc": 0.9},
        {"layer": 2, "fake_auroc": 0.8},
    ]
    assert module.choose_layer(rows, [1, 2]) == 2


def test_paired_summary_averages_conditions_within_source():
    module = load_script("compare_methods.py")
    rows = []
    for source, gaps in (("a", (0.2, 0.0)), ("b", (-0.1, -0.1))):
        for index, gap in enumerate(gaps):
            row = {"sample_id": f"{source}-{index}", "source_id": source}
            for metric in module.METRICS:
                row[f"left_{metric}"] = 0.5 + gap
                row[f"right_{metric}"] = 0.5
            rows.append(row)
    summary = module.paired_summary(rows, draws=100, seed=7)
    assert summary["n_sources"] == 2
    assert abs(summary["metrics"]["auroc"]["gap_left_minus_right"]) < 1e-12
