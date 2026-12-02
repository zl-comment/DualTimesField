"""Tests for Problem 3: faithful LEAR+CP baseline with VST, structured ARX lags, and HPO."""
from dataclasses import replace

import numpy as np
import pytest

from forecasting.aligned_baselines import baseline_availability, fit_predict
from forecasting.aligned_inputs import AlignedSplit, INPUT_KEYS
from forecasting.fair_hpo import run_equal_budget_hpo
from forecasting.lear.model import build_lear_horizon_features


def make_spike_splits(n_train=120, n_sel=48, n_cal=48, n_eval=40):
    rng = np.random.default_rng(123)
    L, H = 48, 6

    def build(start, n):
        # True latent signal in asinh space
        hv_price = rng.normal(0.0, 0.6, size=(n, L, 1)).astype(np.float32)
        hv_dem = rng.normal(0.0, 1.0, size=(n, L, 1)).astype(np.float32)
        hv = np.concatenate([hv_price, hv_dem], axis=-1)
        hc = rng.normal(size=(n, L, 2)).astype(np.float32)
        fc = rng.normal(size=(n, H, 2)).astype(np.float32)
        oc = rng.normal(size=(n, 1)).astype(np.float32)
        fe = rng.normal(size=(n, H, 2)).astype(np.float32)
        ce = rng.normal(size=(n, H, 1)).astype(np.float32)
        qe = rng.normal(size=(n, H, 1)).astype(np.float32)
        # Target depends on same-hour lag-24 price + horizon predispatch feature + mild noise
        latent = (
            0.7 * hv[:, L - 24 : L - 24 + H, 0]
            + 0.8 * fe[:, :, 0]
            + 0.25 * fc[:, :, 0]
            + rng.normal(0.0, 0.25, size=(n, H))
        ).astype(np.float64)
        # Inject rare extreme spike outliers via sinh scaling (~3000-8000 $/MWh)
        actual = (np.sinh(latent * 1.4) * 25.0 + 60.0).astype(np.float64)
        origins = np.arange(start, start + n * H, H, dtype=np.int64) * 3600
        return AlignedSplit(
            {
                "history_values": hv,
                "history_calendar": hc,
                "future_calendar": fc,
                "origin_context": oc,
                "future_exogenous": fe,
                "ctf_exogenous": ce,
                "quantile_exogenous": qe,
            },
            actual,
            origins,
            origins[:, None] + np.arange(H, dtype=np.int64) * 3600,
            {
                "protocol_id": "lear-test-v1",
                "region": "NSW1",
                "preprocessing_hash": "lear-hash",
                "input_hash": f"in-{start}",
                "sample_hash": f"sa-{start}",
                "target_mean": 60.0,
                "target_std": 500.0,
                "price_transform": "identity",
            },
            ((actual - 60.0) / 500.0).astype(np.float32),
        )

    return build(0, n_train), build(1000, n_sel), build(2000, n_cal), build(3000, n_eval)


def test_lear_is_registered_and_beats_raw_lasso_on_heavy_tailed_spikes():
    assert baseline_availability()["lear_cp"]["implemented"] is True
    train, sel, cal, ev = make_spike_splits()

    feats_h0 = build_lear_horizon_features(train, 0)
    assert feats_h0.ndim == 2 and feats_h0.shape[0] == len(train)

    old_lasso = fit_predict(
        "lasso_arx72_cp", train, sel, ev, calibration=cal,
        params={"alphas": [0.001, 0.01, 0.1, 1.0], "max_iter": 3000},
    )
    lear = fit_predict(
        "lear_cp", train, sel, ev, calibration=cal,
        params={"calibration_mode": "asinh_cp"},
    )
    assert lear.metadata["paper_lear_recipe"] is False
    assert lear.metadata["lear_adaptation"] == "rolling_24h_asinh_per_horizon_lasso_cp"
    assert lear.metadata["vst_mode"] == "internal_train_asinh"
    assert len(lear.metadata["selected_alphas"]) == 6
    assert np.isfinite(lear.quantiles).all()

    # Check both MAE and QS against raw lasso_arx72_cp
    lear_mae = float(np.mean(np.abs(lear.point - ev.actual)))
    old_mae = float(np.mean(np.abs(old_lasso.point - ev.actual)))
    assert lear_mae < old_mae

    q_levels = np.array([0.05, 0.10, 0.50, 0.90, 0.95])
    err_lear = ev.actual[..., None] - np.sort(lear.quantiles, axis=-1)
    err_old = ev.actual[..., None] - np.sort(old_lasso.quantiles, axis=-1)
    qs_lear = float(np.maximum(q_levels * err_lear, (q_levels - 1) * err_lear).mean() * 2.0)
    qs_old = float(np.maximum(q_levels * err_old, (q_levels - 1) * err_old).mean() * 2.0)
    assert qs_lear < qs_old


def test_lear_works_with_shared_asinh_splits_and_equal_budget_hpo(tmp_path):
    train, sel, cal, ev = make_spike_splits()
    # Convert target & metadata to shared asinh space cleanly
    from forecasting.datasets import _fit_price_transform
    pt = _fit_price_transform("asinh", train.actual.ravel())
    tr_a = pt.forward(train.actual)
    mean, std = float(tr_a.mean()), float(tr_a.std())
    asinh_splits = []
    for sp in (train, sel, cal, ev):
        meta = dict(
            sp.metadata,
            price_transform="asinh",
            price_transform_location=float(pt.location),
            price_transform_scale=float(pt.scale),
            target_mean=mean,
            target_std=std,
        )
        asinh_splits.append(replace(sp, metadata=meta, target=((pt.forward(sp.actual) - mean) / std).astype(np.float32)))
    tr_s, sel_s, cal_s, ev_s = asinh_splits

    res = fit_predict("lear_cp", tr_s, sel_s, ev_s, calibration=cal_s,
                      params={"calibration_mode": "asinh_signed_cp"})
    assert res.metadata["vst_mode"] == "shared_split_asinh"
    assert res.quantiles.shape == (len(ev_s), 6, 5)
    assert np.isfinite(res.quantiles).all()

    hpo = run_equal_budget_hpo(
        "lear_cp", tr_s, sel_s, {}, budget=3, seed=2026,
        output_dir=tmp_path / "lear_hpo",
        tree_overrides={"alphas": [0.1, 0.01, 0.001]},
    )
    assert hpo["trials_executed"] == 3
    assert (tmp_path / "lear_hpo/best_params.json").is_file()
