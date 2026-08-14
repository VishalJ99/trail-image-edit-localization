import pytest

from trail.data import comma_strings, select_manifest_splits

ROWS = [
    {
        "sample_id": "dev-a",
        "source_id": "a",
        "split": "train",
        "image": "a.png",
        "mask": "a-mask.png",
    },
    {
        "sample_id": "dev-b",
        "source_id": "b",
        "split": "val",
        "image": "b.png",
        "mask": "b-mask.png",
    },
    {
        "sample_id": "test-c",
        "source_id": "c",
        "split": "test",
        "image": "c.png",
        "mask": "c-mask.png",
    },
]


def test_comma_strings_trims_and_omits_empty_fields() -> None:
    assert comma_strings(" train, val ,,test ") == ["train", "val", "test"]


def test_select_manifest_splits_preserves_manifest_order() -> None:
    selected = select_manifest_splits(ROWS, comma_strings("train,val"))
    assert [row["sample_id"] for row in selected] == ["dev-a", "dev-b"]


def test_select_manifest_splits_rejects_empty_selection() -> None:
    with pytest.raises(RuntimeError, match="requested splits are empty"):
        select_manifest_splits(ROWS, ["confirmation"])


def test_select_manifest_splits_requires_a_named_split() -> None:
    with pytest.raises(ValueError, match="at least one split"):
        select_manifest_splits(ROWS, [])
