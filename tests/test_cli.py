import argparse
import json

import numpy as np

from trail.cli import merge
from trail.data import sha256_file


def test_merge_validates_and_combines_shards(tmp_path):
    inputs = []
    for shard, sample in enumerate(("b", "a")):
        root = tmp_path / f"shard-{shard}"
        root.mkdir()
        filename = "00001.npz"
        np.savez_compressed(root / filename, scores=np.ones((1, 2, 2)) * shard)
        run = {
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
