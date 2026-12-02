"""Unit tests for Step 4 controlled one-shot test evaluation (no real test data touched)."""
import json

import numpy as np
import pytest

from forecasting.aligned_inputs import AlignedSplit
from forecasting.fair_eval_test import MARKER_FILENAME, evaluate_frozen_on_test, load_frozen_best
from tests.test_fair_neural_and_hpo import make_synthetic_splits


def _make_splits_with_test():
    train, selection, evaluation = make_synthetic_splits()
    origins = evaluation.origin_unix + 500 * 3600
    test_split = AlignedSplit(
        evaluation.inputs,
        evaluation.actual.copy(),
        origins,
        origins[:, None] + np.arange(6, dtype=np.int64) * 3600,
        dict(evaluation.metadata, split="test", sample_hash="synth-test-hash"),
        evaluation.target.copy(),
    )
    return train, selection, test_split


def test_fair_eval_test_refuses_missing_frozen_best(tmp_path):
    with pytest.raises(FileNotFoundError, match="missing frozen_best.json"):
        load_frozen_best(tmp_path / "frozen_best.json", expected_model="mlp")


def test_fair_eval_test_refuses_model_mismatch(tmp_path):
    frozen = tmp_path / "frozen_best.json"
    frozen.write_text(json.dumps({"model": "patchtst", "params": {"learning_rate": 1e-3}}))
    with pytest.raises(ValueError, match="Model mismatch"):
        load_frozen_best(frozen, expected_model="mlp")


def test_fair_eval_test_runs_once_saves_predictions_and_records_ledger(tmp_path):
    train, selection, test_split = _make_splits_with_test()
    frozen = tmp_path / "frozen_best.json"
    frozen.write_text(json.dumps({
        "model": "mlp",
        "selected_trial": 2,
        "selected_hpo_rank": 1,
        "params": {
            "learning_rate": 1e-3,
            "weight_decay": 1e-4,
            "hidden": 32,
            "layers": 1,
            "dropout": 0.0,
            "use_layer_norm": False,
            "lr_scheduler": "none",
        },
    }))
    out_dir = tmp_path / "test_out"
    ledger_path = tmp_path / "test_ledger.json"
    cfg = {"training": {"weight_decay": 1e-4}}

    res = evaluate_frozen_on_test(
        "mlp", frozen, train, selection, test_split, cfg,
        output_dir=out_dir,
        ledger_path=ledger_path,
        seeds=(2026, 2027),
        device="cpu",
        early_stop_mode="selection_60pct",
        neural_overrides={"epochs": 2, "patience": 2, "batch_size": 8},
    )
    assert res["test_sample_hash"] == "synth-test-hash"
    assert res["early_stop_mode"] == "selection_60pct"
    assert res["early_stop_sample_hash"] != selection.metadata["sample_hash"]
    assert res["git_commit"]
    assert (out_dir / "seed2026.npz").is_file()
    assert (out_dir / "seed2027.npz").is_file()
    assert (out_dir / "test_metrics.json").is_file()
    assert (out_dir / MARKER_FILENAME).is_file()

    ledger = json.loads(ledger_path.read_text())
    assert len(ledger["entries"]) == 1
    assert ledger["entries"][0]["test_sample_hash"] == "synth-test-hash"
    assert ledger["entries"][0]["git_commit"] == res["git_commit"]

    # Second call must refuse duplicate execution and leave ledger untouched
    with pytest.raises(FileExistsError, match="Refusing duplicate test evaluation"):
        evaluate_frozen_on_test(
            "mlp", frozen, train, selection, test_split, cfg,
            output_dir=out_dir,
            ledger_path=ledger_path,
            seeds=(2026, 2027),
            device="cpu",
            neural_overrides={"epochs": 2, "patience": 2, "batch_size": 8},
        )
    assert len(json.loads(ledger_path.read_text())["entries"]) == 1


def test_fair_eval_test_supports_frozen_rolling_lear_cp(tmp_path):
    from forecasting.aligned_inputs import AlignedSplit
    from tests.test_rolling_lear import make_regime_shift_timeline

    tr, sel, cal = make_regime_shift_timeline()
    origins = cal.origin_unix + (cal.origin_unix[-1] - cal.origin_unix[0]) + 6 * 3600
    # Append a tiny synthetic 4-day test tail by wrapping calibration values shifted in time
    # Wait: test_split uses timeline up to cal; instead slice cal into cal_prefix + test_tail
    cut = len(cal) - 16
    cal_prefix = AlignedSplit(
        {k: v[:cut] for k, v in cal.inputs.items()},
        cal.actual[:cut], cal.origin_unix[:cut], cal.target_time_unix[:cut],
        dict(cal.metadata, split="calibration"), cal.target[:cut],
    )
    test_tail = AlignedSplit(
        {k: v[cut:] for k, v in cal.inputs.items()},
        cal.actual[cut:], cal.origin_unix[cut:], cal.target_time_unix[cut:],
        dict(cal.metadata, split="test", sample_hash="synth-rolling-test"), cal.target[cut:],
    )
    frozen = tmp_path / "rolling_frozen_best.json"
    frozen.write_text(json.dumps({
        "model": "rolling_lear_cp",
        "params": {"window_preset": "dual_84_365", "refit_days": 7, "cp_window_days": 28},
    }))
    out_dir = tmp_path / "rolling_test_out"
    ledger = tmp_path / "ledger.json"
    res = evaluate_frozen_on_test(
        "rolling_lear_cp", frozen, tr, sel, test_tail, {},
        output_dir=out_dir, ledger_path=ledger, calibration=cal_prefix,
        seeds=(2026,),
    )
    assert res["model"] == "rolling_lear_cp"
    assert (out_dir / "seed2026.npz").is_file()
    assert (out_dir / MARKER_FILENAME).is_file()
