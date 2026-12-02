"""Tests for Problem 1: opt-in VST (asinh) target & inverse transform in aligned pipelines."""
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from forecasting.aligned_baselines import fit_predict
from forecasting.aligned_experiment import validate_config
from forecasting.aligned_inputs import AlignedSplit, INPUT_KEYS, build_aligned_splits, invert_target_values
from forecasting.aligned_runner import fit_neural


@pytest.fixture
def vst_config(tmp_path):
    delivery = pd.date_range("2019-12-31", periods=96, freq="h", tz="Australia/Brisbane")
    values = np.arange(96, dtype=float)
    # Inject strong spike outliers in training prices to exercise non-trivial asinh scaling.
    prices = 30.0 + 5.0 * np.sin(values / 3.0)
    prices[15] = 5000.0
    prices[35] = -200.0
    prices[60] = 3500.0
    frame = pd.DataFrame({
        "delivery": delivery, "available": delivery + pd.Timedelta(hours=1),
        "region": "NSW1", "split": ["train"] * 48 + ["selection"] * 24 + ["test"] * 24,
        "price": prices, "demand": 100 + values * 3 + np.sin(values),
    })
    frame.to_csv(tmp_path / "prices.csv", index=False)
    origins = delivery.tz_convert("UTC").to_numpy(dtype="datetime64[s]").astype(np.int64)
    forecasts = values[:, None] + np.arange(3)[None, :] * 0.3
    np.savez(tmp_path / "exo.npz", forecast_origin_unix=origins,
             source_run_unix=origins - 60, source_last_changed_unix=origins - 30,
             load=forecasts)
    dates = pd.date_range("2019-12-20", "2020-01-04", freq="D")
    pd.DataFrame({"Gas_Date": dates, "Price": np.arange(len(dates)) + 1}).to_csv(
        tmp_path / "gas.csv", index=False)
    exo = {"enabled": True, "features": ["load"], "region_files": {"NSW1": "exo.npz"}}
    return {
        "project_root": str(tmp_path),
        "aligned_protocol": {"id": "fair-vst-test-v1", "allow_price_transform": True},
        "data": {
            "timezone": "Australia/Brisbane", "delivery_column": "delivery",
            "available_column": "available", "region_column": "region", "split_column": "split",
            "history_columns": ["price", "demand"], "target_column": "price",
            "price_transform": "asinh", "quantile_target": "transformed",
            "region_files": {"NSW1": "prices.csv"},
            "split_names": ["train", "selection", "test"],
            "split_boundaries": {
                "train": {"start": "2019-12-31", "end_exclusive": "2020-01-02"},
                "selection": {"start": "2020-01-02", "end_exclusive": "2020-01-03"},
                "test": {"start": "2020-01-03", "end_exclusive": "2020-01-04"},
            },
        },
        "forecast_protocol": {"input_hours": 4, "output_hours": 3, "stride_hours": 1,
                              "calendar_features": ["hour_sin", "year_standardized"]},
        "origin_context": {"enabled": True, "path": "gas.csv", "window_days": 3},
        "future_exogenous": copy.deepcopy(exo), "ctf_exogenous": copy.deepcopy(exo),
        "quantile_exogenous": copy.deepcopy(exo),
    }


def test_asinh_opt_in_roundtrips_actual_and_preserves_legacy_default(vst_config):
    splits = build_aligned_splits(vst_config, "NSW1", max_origins=5)
    for split in splits.values():
        assert split.metadata["price_transform"] == "asinh"
        assert split.metadata["price_transform_scale"] > 0.0
        restored = invert_target_values(split.target, split.metadata)
        np.testing.assert_allclose(restored, split.actual, rtol=1e-4, atol=1e-3)

    # Without allow_price_transform, legacy behavior still forces identity.
    legacy = copy.deepcopy(vst_config)
    legacy["aligned_protocol"].pop("allow_price_transform")
    legacy_splits = build_aligned_splits(legacy, "NSW1", max_origins=5)
    assert legacy_splits["train"].metadata["price_transform"] == "identity"


def test_fit_neural_and_tree_with_asinh_splits(vst_config):
    splits = build_aligned_splits(vst_config, "NSW1", max_origins=6)
    train, selection, test = splits["train"], splits["selection"], splits["test"]
    q_neural, _, meta_neural = fit_neural(
        "linear", train, selection, test, {"training": {"weight_decay": 0.0}},
        epochs=2, batch_size=3, learning_rate=1e-2, selection_metric="pinball",
    )
    assert meta_neural["price_transform"] == "asinh"
    assert q_neural.shape == (6, 3, 5)
    assert np.isfinite(q_neural).all()

    res_lgb = fit_predict(
        "lightgbm", train, selection, test,
        params={"n_estimators": 5, "early_stopping_rounds": 2, "min_child_samples": 2, "n_jobs": 1},
    )
    assert res_lgb.metadata["price_transform"] == "asinh"
    assert res_lgb.metadata["target_training_space"] == "shared_standardized_asinh_price"
    assert res_lgb.quantiles.shape == (6, 3, 5)
    assert np.isfinite(res_lgb.quantiles).all()

    # Mismatched price_transform across splits is rejected.
    bad_test = copy.copy(test)
    bad_test.metadata = dict(test.metadata, price_transform="identity")
    with pytest.raises(ValueError, match="target scaler"):
        fit_neural("linear", train, selection, bad_test, {"training": {}})


def test_validate_config_allows_asinh_only_when_opted_in():
    import yaml
    cfg = yaml.safe_load(Path("configs/experiments/aemo_forecast_aligned_20261012.yaml").read_text())
    cfg["data"]["price_transform"] = "asinh"
    with pytest.raises(ValueError, match="affine"):
        validate_config(cfg)
    cfg["aligned_protocol"]["allow_price_transform"] = True
    validate_config(cfg)
