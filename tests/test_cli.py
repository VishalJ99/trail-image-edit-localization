import argparse
import json

import numpy as np
import pytest

from trail.cli import evaluate, merge
from trail.data import sha256_file


def test_merge_validates_and_combines_shards(tmp_path):
    inputs = []
    for shard, sample in enumerate(("b", "a")):
        root = tmp_path / f"shard-{shard}"
        root.mkdir()
        filename = "00001.npz"
        np.savez_compressed(root / filename, scores=np.ones((1, 2, 2)) * shard)
        run = {
            "mask_blind_inference": True,
            "manifest_sha256": "manifest",
            "image_column": "image",
            "model": {"layers": [1]},
            "configuration": {"id": "haar"},
            "shard": {"index": shard, "count": 2},
            "records": [
                {
                    "sample_id": sample,
                    "source_id": sample,
                    "split": "test",
                    "file": filename,
                    "sha256": sha256_file(root / filename),
                }
            ],
        }
        (root / "run.json").write_text(json.dumps(run))
        inputs.append(root)
    output = tmp_path / "merged"
    merge(argparse.Namespace(inputs=inputs, output=output))
    combined = json.loads((output / "run.json").read_text())
    assert [row["sample_id"] for row in combined["records"]] == ["a", "b"]
    assert combined["shard"] == {"count": 1, "index": 0, "merged_from": 2}


def test_merge_rejects_mixed_mask_blind_declarations(tmp_path):
    inputs = []
    for shard, mask_blind in enumerate((True, False)):
        root = tmp_path / f"shard-{shard}"
        root.mkdir()
        filename = "00001.npz"
        np.savez_compressed(root / filename, scores=np.ones((1, 2, 2)))
        run = {
            "mask_blind_inference": mask_blind,
            "manifest_sha256": "manifest",
            "image_column": "image",
            "model": {"layers": [1]},
            "configuration": {"id": "haar"},
            "records": [
                {
                    "sample_id": f"sample-{shard}",
                    "source_id": f"source-{shard}",
                    "split": "test",
                    "file": filename,
                    "sha256": sha256_file(root / filename),
                }
            ],
        }
        (root / "run.json").write_text(json.dumps(run))
        inputs.append(root)

    output = tmp_path / "merged"
    with pytest.raises(RuntimeError, match="mask_blind_inference"):
        merge(argparse.Namespace(inputs=inputs, output=output))
    assert not output.exists()


def _evaluation_args(tmp_path, manifest, run_dir, output_name):
    return argparse.Namespace(
        manifest=manifest,
        data_root=tmp_path,
        run_dir=run_dir,
        output=tmp_path / output_name,
        layer=36,
        median3=True,
        threshold=0.0025980165154915157,
        fit_splits=["train", "val"],
    )


def _write_evaluation_fixture(tmp_path):
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "sample_id,source_id,split,image,mask\nsample-a,source-a,test,image.png,mask.png\n"
    )
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    run = {
        "manifest_sha256": sha256_file(manifest),
        "mask_blind_inference": True,
        "model": {"layers": [36]},
        "configuration": {"id": "haar-0.2-global"},
        "records": [
            {
                "sample_id": "sample-a",
                "source_id": "source-a",
                "split": "test",
                "file": "00001.npz",
            }
        ],
    }
    return manifest, run_dir, run


def test_evaluate_rejects_mismatched_manifest_before_creating_output(tmp_path):
    manifest, run_dir, run = _write_evaluation_fixture(tmp_path)
    run["manifest_sha256"] = "not-the-manifest-hash"
    (run_dir / "run.json").write_text(json.dumps(run))

    args = _evaluation_args(tmp_path, manifest, run_dir, "evaluation")
    with pytest.raises(RuntimeError, match="manifest checksum"):
        evaluate(args)
    assert not args.output.exists()


def test_evaluate_requires_mask_blind_run(tmp_path):
    manifest, run_dir, run = _write_evaluation_fixture(tmp_path)
    run["mask_blind_inference"] = False
    (run_dir / "run.json").write_text(json.dumps(run))

    args = _evaluation_args(tmp_path, manifest, run_dir, "evaluation")
    with pytest.raises(RuntimeError, match="mask-blind"):
        evaluate(args)
    assert not args.output.exists()


def test_evaluate_rejects_record_identity_mismatch(tmp_path):
    manifest, run_dir, run = _write_evaluation_fixture(tmp_path)
    run["records"][0]["source_id"] = "other-source"
    (run_dir / "run.json").write_text(json.dumps(run))

    args = _evaluation_args(tmp_path, manifest, run_dir, "evaluation")
    with pytest.raises(RuntimeError, match="source_id differs"):
        evaluate(args)
    assert not args.output.exists()


def test_evaluate_requires_artifact_checksum(tmp_path):
    manifest, run_dir, run = _write_evaluation_fixture(tmp_path)
    (run_dir / "run.json").write_text(json.dumps(run))

    args = _evaluation_args(tmp_path, manifest, run_dir, "evaluation")
    with pytest.raises(RuntimeError, match="checksum is missing"):
        evaluate(args)
    assert not args.output.exists()


def test_evaluate_rejects_embedded_layer_mismatch(tmp_path):
    manifest, run_dir, run = _write_evaluation_fixture(tmp_path)
    artifact = run_dir / "00001.npz"
    np.savez_compressed(
        artifact,
        scores=np.ones((1, 2, 2), dtype=np.float32),
        pixel_rms=np.ones((2, 2), dtype=np.float32),
        layers=np.asarray([35], dtype=np.int64),
    )
    run["records"][0]["sha256"] = sha256_file(artifact)
    (run_dir / "run.json").write_text(json.dumps(run))

    args = _evaluation_args(tmp_path, manifest, run_dir, "evaluation")
    with pytest.raises(RuntimeError, match="layer metadata mismatch"):
        evaluate(args)
    assert args.output.is_dir() and not any(args.output.iterdir())


def test_evaluate_rejects_embedded_configuration_mismatch(tmp_path):
    manifest, run_dir, run = _write_evaluation_fixture(tmp_path)
    artifact = run_dir / "00001.npz"
    np.savez_compressed(
        artifact,
        scores=np.ones((1, 2, 2), dtype=np.float32),
        pixel_rms=np.ones((2, 2), dtype=np.float32),
        layers=np.asarray([36], dtype=np.int64),
        config_id=np.asarray("other-configuration"),
    )
    run["records"][0]["sha256"] = sha256_file(artifact)
    (run_dir / "run.json").write_text(json.dumps(run))

    args = _evaluation_args(tmp_path, manifest, run_dir, "evaluation")
    with pytest.raises(RuntimeError, match="configuration metadata mismatch"):
        evaluate(args)
    assert args.output.is_dir() and not any(args.output.iterdir())
