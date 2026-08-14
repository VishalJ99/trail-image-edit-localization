import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def load_script():
    path = ROOT / "scripts" / "build_qualitative_figure.py"
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def paper_runs():
    trail = {
        "mask_blind_inference": True,
        "configuration": {"family": "haar", "strength": 0.2, "application": "global"},
        "model": {"model_key": "dinov3_vit7b16", "layers": [35, 36, 37]},
    }
    detective = {"mask_blind_inference": True, "threshold": 0.5}
    return trail, detective


def test_contract_requires_exact_paper_configuration():
    module = load_script()
    trail, detective = paper_runs()
    assert module.validate_contract(trail, detective, 36) == 1
    trail["configuration"]["application"] = "independent_crop"
    with pytest.raises(RuntimeError, match="paper configuration"):
        module.validate_contract(trail, detective, 36)


def test_probability_map_is_resized_to_matched_grid(tmp_path):
    module = load_script()
    path = tmp_path / "probability.npz"
    np.savez_compressed(path, probability=np.ones((32, 32), dtype=np.float32))
    observed = module.matched_dsam_map(path)
    assert observed.shape == (28, 28)
    assert np.allclose(observed, 1.0)


def test_robust_normalization_is_bounded():
    module = load_script()
    values = np.arange(100, dtype=np.float32).reshape(10, 10)
    observed = module.robust_normalize(values)
    assert observed.shape == values.shape
    assert observed.min() == 0.0
    assert observed.max() == 1.0


def test_output_directory_must_be_empty(tmp_path):
    module = load_script()
    output = tmp_path / "qualitative"
    module.require_empty_directory(output)
    (output / "existing.txt").write_text("keep")
    with pytest.raises(RuntimeError, match="refusing to overwrite"):
        module.require_empty_directory(output)
