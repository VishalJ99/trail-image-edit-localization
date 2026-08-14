import csv
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MODELS_PATH = ROOT / "configs/models.json"


def load_script():
    path = ROOT / "scripts/combine_model_family.py"
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def make_analyses(tmp_path: Path, module):
    model_specs = module.load_model_specs(MODELS_PATH)
    analyses = {}
    expected_metrics = {}
    for model_index, model_key in enumerate(module.MODEL_ORDER):
        root = tmp_path / "analyses" / model_key
        root.mkdir(parents=True)
        analyses[model_key] = root
        depth = int(model_specs[model_key]["expected_depth"])
        selected_layer = depth - 1
        fake_mean = 0.70 + model_index * 0.005
        gap_mean = 0.02 + model_index * 0.001
        expected_metrics[model_key] = (fake_mean, gap_mean)
        summary = {
            "model": {"model_key": model_key, "depth": depth},
            "selected_layer": selected_layer,
            "cv_selected_layers": [selected_layer, selected_layer, depth, selected_layer, depth],
            "test_fake_auroc": fake_mean,
            "test_fake_auroc_ci_low": fake_mean - 0.01,
            "test_fake_auroc_ci_high": fake_mean + 0.01,
            "test_real_auroc": fake_mean - gap_mean,
            "test_fake_minus_real_auroc": {
                "mean": gap_mean,
                "ci_low": gap_mean - 0.005,
                "ci_high": gap_mean + 0.005,
            },
            "test_n": 80,
        }
        (root / "summary.json").write_text(json.dumps(summary))

        curves = []
        for layer in reversed(range(1, depth + 1)):
            curves.append(
                {
                    "layer": layer,
                    "depth_fraction": layer / depth,
                    "dev_fake_auroc": 0.60 + layer / (depth * 10),
                    "dev_real_auroc": 0.55 + layer / (depth * 10),
                    "dev_paired_delta": 0.05,
                    "test_fake_auroc": 0.61 + layer / (depth * 10),
                    "test_real_auroc": 0.56 + layer / (depth * 10),
                    "test_paired_delta": 0.05,
                }
            )
        write_csv(root / "layer_curves.csv", curves)
    return analyses, model_specs, expected_metrics


def test_combines_all_models_in_canonical_order_with_ci_fields(tmp_path):
    module = load_script()
    analyses, model_specs, expected_metrics = make_analyses(tmp_path, module)
    output = tmp_path / "combined"
    arguments = []
    for model_key in module.MODEL_ORDER:
        arguments.extend(["--analysis", f"{model_key}={analyses[model_key]}"])
    arguments.extend(["--models", str(MODELS_PATH), "--output-dir", str(output)])

    module.main(arguments)

    with (output / "selected_layers_all16.csv").open(newline="") as handle:
        selected = list(csv.DictReader(handle))
    with (output / "layer_curves_all16.csv").open(newline="") as handle:
        curves = list(csv.DictReader(handle))
    summary = json.loads((output / "summary_all16.json").read_text())

    assert len(selected) == 16
    assert [row["model_key"] for row in selected] == list(module.MODEL_ORDER)
    assert [row["model_key"] for row in summary] == list(module.MODEL_ORDER)
    assert all(list(row) == list(module.SELECTED_FIELDS) for row in selected)
    for row in selected:
        fake_mean, gap_mean = expected_metrics[row["model_key"]]
        assert float(row["test_fake_auroc"]) == fake_mean
        assert float(row["test_fake_auroc_ci_low"]) == fake_mean - 0.01
        assert float(row["test_fake_auroc_ci_high"]) == fake_mean + 0.01
        assert float(row["test_paired_delta"]) == gap_mean
        assert float(row["test_paired_delta_ci_low"]) == gap_mean - 0.005
        assert float(row["test_paired_delta_ci_high"]) == gap_mean + 0.005

    expected_curve_order = [
        (model_key, str(layer))
        for model_key in module.MODEL_ORDER
        for layer in range(1, int(model_specs[model_key]["expected_depth"]) + 1)
    ]
    assert len(curves) == 332
    assert all(list(row) == list(module.CURVE_FIELDS) for row in curves)
    assert [(row["model_key"], row["layer"]) for row in curves] == expected_curve_order
    assert (output / "reproduction.txt").is_file()


def test_rejects_confidence_interval_that_excludes_estimate(tmp_path):
    module = load_script()
    analyses, model_specs, _ = make_analyses(tmp_path, module)
    model_key = module.MODEL_ORDER[0]
    summary_path = analyses[model_key] / "summary.json"
    summary = json.loads(summary_path.read_text())
    summary["test_fake_auroc_ci_high"] = summary["test_fake_auroc"] - 0.1
    summary_path.write_text(json.dumps(summary))

    with pytest.raises(RuntimeError, match="interval does not contain"):
        module.combine(analyses, model_specs)
