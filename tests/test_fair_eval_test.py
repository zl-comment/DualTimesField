"""Unit tests for Step 4 controlled one-shot test evaluation (no real test data touched)."""
import json
from pathlib import Path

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

    # Every run leaves a 'started' entry before scoring and a 'completed' entry afterwards.
    ledger = json.loads(ledger_path.read_text())
    assert [e["status"] for e in ledger["entries"]] == ["started", "completed"]
    started, completed = ledger["entries"]
    assert started["model"] == "mlp" and started["test_sample_hash"] == "synth-test-hash"
    assert started["timestamp_utc"] <= completed["timestamp_utc"]
    assert completed["test_sample_hash"] == "synth-test-hash"
    assert completed["git_commit"] == res["git_commit"]
    assert completed["qs_mean"] == res["qs_mean"]
    assert json.loads((out_dir / MARKER_FILENAME).read_text())["status"] == "completed"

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
    assert len(json.loads(ledger_path.read_text())["entries"]) == 2


def test_record_failure_marks_an_in_progress_run_failed(tmp_path):
    from forecasting.fair_eval_test import record_failure

    out = tmp_path / "cell"
    ledger = tmp_path / "ledger.json"
    # Failure before the marker was written: nothing to record.
    assert record_failure(out, ledger, RuntimeError("boom")) is False
    assert not ledger.exists()

    out.mkdir()
    marker = out / MARKER_FILENAME
    marker.write_text(json.dumps({
        "status": "in_progress", "model": "mlp", "region": "NSW1", "seeds": [2026],
        "git_commit": "abc", "git_short_commit": "a", "git_dirty": False,
    }))
    assert record_failure(out, ledger, RuntimeError("boom")) is True
    failed = json.loads(marker.read_text())
    assert failed["status"] == "failed" and failed["error"] == "RuntimeError: boom"
    entries = json.loads(ledger.read_text())["entries"]
    assert [e["status"] for e in entries] == ["failed"]
    assert entries[0]["model"] == "mlp" and entries[0]["git_short_commit"] == "a"

    # A completed cell is never rewritten, and no extra entry appears.
    marker.write_text(json.dumps({"status": "completed", "model": "mlp", "region": "NSW1"}))
    assert record_failure(out, ledger, RuntimeError("late")) is False
    assert json.loads(marker.read_text())["status"] == "completed"
    assert len(json.loads(ledger.read_text())["entries"]) == 1


def test_cli_failure_leaves_started_then_failed_in_the_ledger(tmp_path, monkeypatch):
    import sys

    import forecasting.fair_eval_test as mod

    train, selection, test_split = _make_splits_with_test()
    frozen = tmp_path / "frozen_best.json"
    frozen.write_text(json.dumps({"model": "mlp", "params": {"learning_rate": 1e-3}}))
    ledger = tmp_path / "ledger.json"
    out = tmp_path / "cli_out"
    monkeypatch.setattr(mod, "load_test_eval_config", lambda path: {})
    monkeypatch.setattr(mod, "build_aligned_splits", lambda *args, **kwargs: {
        "train": train, "selection": selection, "calibration": selection, "test": test_split})
    monkeypatch.setattr(mod, "_git_provenance", lambda *args, **kwargs: {
        "git_commit": "c" * 40, "git_short_commit": "c", "git_dirty": False})

    def boom(*args, **kwargs):
        raise RuntimeError("training exploded")

    monkeypatch.setattr(mod, "_run_single_trial", boom)
    monkeypatch.setattr(sys, "argv", [
        "fair_eval_test", "--config", "x.yaml", "--region", "NSW1", "--model", "mlp",
        "--frozen-best", str(frozen), "--output", str(out), "--ledger", str(ledger),
        "--device", "cpu",
    ])

    with pytest.raises(RuntimeError, match="training exploded"):
        mod.main()
    assert [e["status"] for e in json.loads(ledger.read_text())["entries"]] == ["started", "failed"]
    assert json.loads((out / MARKER_FILENAME).read_text())["status"] == "failed"
    assert not (out / "test_metrics.json").exists()


def test_load_test_eval_config_lifts_cutoff_through_test():
    """The dev config stops loading at 2023-01-01; the evaluator must extend it to the test end (YAML only)."""
    from forecasting.datasets import load_forecast_config
    from forecasting.fair_eval_test import load_test_eval_config

    path = Path("configs/fair_sota/fair_baseline_v1.yaml")
    raw = load_forecast_config(path)
    test_end = raw["data"]["split_boundaries"]["test"]["end_exclusive"]
    assert raw["data"]["load_end_exclusive"] < test_end
    cfg = load_test_eval_config(path)
    assert cfg["data"]["load_end_exclusive"] == str(test_end)
    # Nothing else in the data section may change.
    assert {k: v for k, v in cfg["data"].items() if k != "load_end_exclusive"} == \
        {k: v for k, v in raw["data"].items() if k != "load_end_exclusive"}


def _ledger_worker(args):
    path, index = args
    from forecasting.fair_eval_test import append_test_ledger

    append_test_ledger(path, {"status": "completed", "worker": index})
    return index


def test_append_test_ledger_keeps_every_entry_under_parallel_writers(tmp_path):
    import multiprocessing

    from forecasting.fair_eval_test import append_test_ledger

    path = tmp_path / "nested" / "ledger.json"
    workers = 12
    with multiprocessing.get_context("fork").Pool(workers) as pool:
        pool.map(_ledger_worker, [(path, i) for i in range(workers)], chunksize=1)
    entries = json.loads(path.read_text())["entries"]
    assert sorted(e["entry_id"] for e in entries) == list(range(1, workers + 1))
    assert sorted(e["worker"] for e in entries) == list(range(workers))
    # A plain list payload is still accepted and converted to the dict format.
    legacy = tmp_path / "legacy.json"
    legacy.write_text(json.dumps([{"model": "old"}]))
    assert len(append_test_ledger(legacy, {"model": "new"})) == 2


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
