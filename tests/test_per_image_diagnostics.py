import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load_script():
    path = ROOT / "scripts" / "analyze_per_image_diagnostics.py"
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_average_rank_correlation_handles_ties():
    module = load_script()
    result = module.correlation([1.0, 2.0, 2.0, 4.0], [10.0, 20.0, 20.0, 40.0])
    assert result["pearson"] == 1.0
    assert result["spearman"] == 1.0


def test_paper_contract_rejects_rounded_threshold():
    module = load_script()
    run = {
        "mask_blind_inference": True,
        "image_column": "image",
        "model": {"model_key": module.PAPER_MODEL},
        "configuration": dict(module.PAPER_CONFIGURATION),
    }
    evaluation = {"layer": module.PAPER_LAYER, "median3": True, "threshold": 0.0026}
    with np.testing.assert_raises_regex(RuntimeError, "require threshold"):
        module.validate_paper_contract(run, evaluation, "test")
    evaluation["threshold"] = module.PAPER_THRESHOLD
    module.validate_paper_contract(run, evaluation, "test")


def test_diagnostic_row_recomputes_metrics_and_patch_ceiling():
    module = load_script()
    mask = np.zeros((4, 4), dtype=bool)
    mask[:2] = True
    scores = np.asarray([[0.9, 0.8], [0.2, 0.1]], dtype=np.float32)
    trail = {
        "sample_id": "sample-a",
        "source_id": "source-a",
        "auroc": 1.0,
        "auprc": 1.0,
        "dice": 1.0,
        "oracle_dice": 1.0,
        "oracle_threshold": 0.8,
    }
    detective_sam = {
        "sample_id": "sample-a",
        "source_id": "source-a",
        "auroc": 0.75,
        "auprc": 0.7,
        "dice": 0.8,
        "mask_fraction": 0.5,
    }
    row = module.diagnostic_row(
        {
            "sample_id": "sample-a",
            "source_id": "source-a",
            "selection_rank": "7",
        },
        mask,
        scores,
        trail,
        detective_sam,
        0.5,
    )
    assert tuple(row) == module.CSV_FIELDS
    assert row["selection_rank"] == 7
    assert row["ours_fixed_dice"] == 1.0
    assert np.isclose(row["dice_gap_ours_minus_detectivesamv2"], 0.2)
    assert row["mask_area_fraction"] == 0.5
    assert row["patch_ceiling_pixel_dice"] == 1.0


def test_summary_reports_threshold_spread_win_rate_and_small_area_claims():
    module = load_script()

    def row(
        source_id,
        ours_auroc,
        dsam_auroc,
        ours_dice,
        dsam_dice,
        oracle_dice,
        oracle_threshold,
        mask_area,
        ceiling,
    ):
        return {
            "source_id": source_id,
            "selection_rank": int(source_id),
            "ours_auroc": ours_auroc,
            "detectivesamv2_auroc": dsam_auroc,
            "auroc_gap_ours_minus_detectivesamv2": ours_auroc - dsam_auroc,
            "ours_auprc": ours_auroc - 0.1,
            "detectivesamv2_auprc": dsam_auroc - 0.1,
            "auprc_gap_ours_minus_detectivesamv2": ours_auroc - dsam_auroc,
            "ours_fixed_dice": ours_dice,
            "detectivesamv2_fixed_dice": dsam_dice,
            "dice_gap_ours_minus_detectivesamv2": ours_dice - dsam_dice,
            "ours_oracle_threshold_diagnostic": oracle_threshold,
            "ours_oracle_dice": oracle_dice,
            "ours_oracle_minus_fixed_dice": oracle_dice - ours_dice,
            "mask_area_fraction": mask_area,
            "patch_ceiling_pixel_dice": ceiling,
        }

    rows = [
        row("1", 0.91, 0.90, 0.8, 0.7, 0.9, 0.1, 0.20, 0.95),
        row("2", 0.82, 0.84, 0.2, 0.4, 0.3, 0.3, 0.03, 1.0),
        row("3", 0.88, 0.87, 0.7, 0.6, 0.8, 0.15, 0.05, 0.9),
        row("4", 0.79, 0.81, 0.3, 0.5, 0.6, 0.4, 0.10, 0.85),
    ]
    summary = module.summarize_diagnostics(
        rows,
        threshold=0.2,
        draws=200,
        seed=7,
    )
    assert summary["paired"]["ours_dice_win_rate"] == 0.5
    assert summary["oracle_threshold_diagnostic"] == {
        "minimum": 0.1,
        "maximum": 0.4,
        "below_frozen_threshold": 2,
        "above_frozen_threshold": 2,
        "equal_to_frozen_threshold": 0,
    }
    small_area = summary["small_area_grid_ceiling_diagnostic"]
    assert small_area["low_recovery_images"] == 1
    assert small_area["low_recovery_source_ids"] == ["2"]
    assert small_area["small_area_band_images"] == 2
    assert small_area["all_low_recovery_images_in_small_area_band"] is True
