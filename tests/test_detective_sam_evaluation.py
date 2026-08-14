import importlib.util
from pathlib import Path

import numpy as np
import pytest

from trail.data import sha256_file

ROOT = Path(__file__).resolve().parents[1]


def load_script():
    path = ROOT / "scripts" / "evaluate_detective_sam.py"
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def make_fixture(tmp_path):
    manifest_path = tmp_path / "manifest.csv"
    manifest_path.write_text(
        "sample_id,source_id,split,image,mask\nsample-a,source-a,test,image.png,mask.png\n"
    )
    manifest = {
        "sample-a": {
            "sample_id": "sample-a",
            "source_id": "source-a",
            "split": "test",
            "image": "image.png",
            "mask": "mask.png",
        }
    }
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    probability_path = run_dir / "probability.npz"
    np.savez_compressed(probability_path, probability=np.ones((8, 8), dtype=np.float32))
    run = {
        "manifest_sha256": sha256_file(manifest_path),
        "mask_blind_inference": True,
        "image_column": "image",
        "threshold": 0.5,
        "records": [
            {
                "sample_id": "sample-a",
                "source_id": "source-a",
                "split": "test",
                "image": "image.png",
                "probability": "probability.npz",
                "sha256": sha256_file(probability_path),
                "mask_read_during_inference": False,
            }
        ],
    }
    return manifest_path, manifest, run_dir, run


@pytest.mark.parametrize(
    ("field", "value", "match"),
    (
        ("manifest_sha256", "wrong", "manifest"),
        ("mask_blind_inference", False, "mask-blind"),
        ("threshold", 0.4, "threshold differs"),
    ),
)
def test_validate_run_requires_strict_run_metadata(tmp_path, field, value, match):
    module = load_script()
    manifest_path, manifest, run_dir, run = make_fixture(tmp_path)
    run[field] = value
    with pytest.raises(RuntimeError, match=match):
        module.validate_run(run, manifest, manifest_path, run_dir, 0.5)


def test_validate_run_rejects_duplicate_or_mismatched_records(tmp_path):
    module = load_script()
    manifest_path, manifest, run_dir, run = make_fixture(tmp_path)
    run["records"].append(dict(run["records"][0]))
    with pytest.raises(RuntimeError, match="duplicate sample"):
        module.validate_run(run, manifest, manifest_path, run_dir, 0.5)

    run["records"] = [run["records"][0]]
    run["records"][0]["source_id"] = "other-source"
    with pytest.raises(RuntimeError, match="source_id differs"):
        module.validate_run(run, manifest, manifest_path, run_dir, 0.5)


def test_validate_run_requires_record_checksum(tmp_path):
    module = load_script()
    manifest_path, manifest, run_dir, run = make_fixture(tmp_path)
    del run["records"][0]["sha256"]
    with pytest.raises(RuntimeError, match="checksum is missing"):
        module.validate_run(run, manifest, manifest_path, run_dir, 0.5)
