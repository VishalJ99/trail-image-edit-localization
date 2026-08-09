import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_csv(relative: str) -> list[dict[str, str]]:
    with (ROOT / relative).open(newline="") as handle:
        return list(csv.DictReader(handle))


def test_frozen_cohort_contracts():
    coco = read_csv("data/splits/cocoglide_400.csv")
    assert len(coco) == 400
    assert Counter(row["split"] for row in coco) == {"train": 240, "val": 80, "test": 80}
    assert len({row["source_id"] for row in coco}) == 400

    confirmation = read_csv("data/splits/tgif2_confirmation_80.csv")
    development = read_csv("data/splits/tgif2_development_80.csv")
    confirmation_ids = {row["authentic_source_id"] for row in confirmation}
    development_ids = {row["authentic_source_id"] for row in development}
    assert len(confirmation_ids) == len(development_ids) == 80
    assert confirmation_ids.isdisjoint(development_ids)
    assert len(read_csv("data/splits/tgif2_confirmation_samples.csv")) == 720


def test_model_manifest_has_all_sixteen_encoders():
    payload = json.loads((ROOT / "configs/models.json").read_text())
    assert len(payload["models"]) == 16
    for spec in payload["models"].values():
        assert int(spec["expected_depth"]) > 0
        assert int(spec["expected_patch_size"]) in {14, 16}
