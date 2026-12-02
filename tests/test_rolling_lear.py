"""Tests for Step 3: rolling-recalibrated LEAR+CP with per-window asinh and rolling CP."""
import numpy as np
import pytest

from forecasting.aligned_inputs import AlignedSplit
from forecasting.lear.rolling import (
    WINDOW_PRESETS,
    combine_splits_chronologically,
    run_rolling_lear,
)


def make_regime_shift_timeline():
    """Create a 500-day hourly timeline with a sharp level jump from 60 to 300 $/MWh."""
    rng = np.random.default_rng(2026)
    L, H = 24, 4
    n_days = 460
    origins_list = np.arange(0, n_days * 24, 6, dtype=np.int64) * 3600  # 4 origins/day -> 1840 origins
    n = len(origins_list)
    # Latent signal + smooth regime shift after day 320
    day = origins_list / (24 * 3600)
    regime_level = np.where(day < 320, 60.0, 280.0)
    regime_scale = np.where(day < 320, 15.0, 55.0)

    hv_raw = rng.normal(0.0, 1.0, size=(n, L, 1))
    # History matches recent regime level
    hv_price = regime_level[:, None, None] + regime_scale[:, None, None] * 0.4 * hv_raw
    hv_dem = rng.normal(0.0, 1.0, size=(n, L, 1))
    hv = np.concatenate([(hv_price - 60.0) / 15.0, hv_dem], axis=-1).astype(np.float32)

    fc = rng.normal(size=(n, H, 2)).astype(np.float32)
    hc = rng.normal(size=(n, L, 2)).astype(np.float32)
    oc = rng.normal(size=(n, 1)).astype(np.float32)
    fe = rng.normal(size=(n, H, 2)).astype(np.float32)
    ce = rng.normal(size=(n, H, 1)).astype(np.float32)
    qe = rng.normal(size=(n, H, 1)).astype(np.float32)

    latent = 0.7 * hv_raw[:, -H:, 0] + 0.6 * fe[:, :, 0] + rng.normal(0.0, 0.25, size=(n, H))
    actual = (regime_level[:, None] + regime_scale[:, None] * np.sinh(latent * 0.5)).astype(np.float64)

    # Split at day 300 (train), day 360 (selection), day 460 (eval)
    m_tr = day < 300
    m_sel = (day >= 300) & (day < 360)
    m_ev = day >= 360

    splits = []
    for name, mask in (("train", m_tr), ("selection", m_sel), ("calibration", m_ev)):
        idx = np.flatnonzero(mask)
        splits.append(AlignedSplit(
            {
                "history_values": hv[idx],
                "history_calendar": hc[idx],
                "future_calendar": fc[idx],
                "origin_context": oc[idx],
                "future_exogenous": fe[idx],
                "ctf_exogenous": ce[idx],
                "quantile_exogenous": qe[idx],
            },
            actual[idx],
            origins_list[idx],
            origins_list[idx, None] + np.arange(H, dtype=np.int64) * 3600,
            {
                "protocol_id": "rolling-test",
                "region": "NSW1",
                "preprocessing_hash": "h",
                "input_hash": f"i-{name}",
                "sample_hash": f"s-{name}",
                "target_mean": 60.0,
                "target_std": 15.0,
                "price_transform": "identity",
            },
            ((actual[idx] - 60.0) / 15.0).astype(np.float32),
        ))
    return splits


def test_rolling_lear_adapts_asinh_scale_and_tracks_regime_shift():
    assert set(WINDOW_PRESETS) == {"dual_84_365", "single_3y", "lago_4w"}
    splits = make_regime_shift_timeline()
    timeline = combine_splits_chronologically(splits)
    ev = splits[2]

    res = run_rolling_lear(
        timeline,
        int(ev.origin_unix[0]),
        int(ev.origin_unix[-1]) + 1,
        window_preset="dual_84_365",
        refit_days=14,
        cp_window_days=42,
        alphas=(0.1, 0.01, 0.001),
        max_iter=2000,
    )
    assert res["quantiles"].shape == (len(ev), 4, 5)
    assert np.isfinite(res["quantiles"]).all()
    assert res["metadata"]["asinh_refit"] == "per_rolling_window_median_mad"
    assert res["metadata"]["recalibration"] == "rolling_periodic_refit_and_rolling_cp"
    assert "static baselines" in res["metadata"]["asymmetry_vs_static_baselines"]

    # Ensure rolling asinh location actually shifted upward after the day-320 regime change
    locations = [b["pt_location"] for b in res["blocks"]]
    assert max(locations) > 200.0
    # Predictions track the shifted ~280 regime without exploding
    assert 150.0 < float(np.median(res["point"])) < 450.0
    assert res["metrics"]["qs"] < 80.0
    assert res["metrics"]["coverage_90"] >= 0.70


def test_combine_splits_uses_full_future_exogenous_standardizer_for_appended_blocks():
    from types import SimpleNamespace
    from forecasting.datasets import Standardizer

    splits = make_regime_shift_timeline()
    raw_pd = np.linspace(40.0, 220.0, splits[0].inputs["future_exogenous"].shape[0], dtype=np.float64)
    pd_mean, pd_std = 85.0, 25.0
    # Mimic datasets.py: base block stdzr has len 1, while full stdzr covers appended predispatch_rrp at index 1.
    for split in splits:
        n, h, _ = split.inputs["future_exogenous"].shape
        col0 = split.inputs["future_exogenous"][..., :1]
        pd_vals = ((np.broadcast_to(raw_pd[:n, None], (n, h)) - pd_mean) / pd_std)[..., None].astype(np.float32)
        extra = np.zeros((n, h, 1), dtype=np.float32)
        split.inputs["future_exogenous"] = np.concatenate([col0, pd_vals, extra], axis=-1)
        split.dataset = SimpleNamespace(
            future_exogenous_feature_names=("max_spare_capacity_mw", "predispatch_rrp", "predispatch_total_demand_mw"),
            future_exogenous_standardizer=Standardizer(mean=np.array([1000.0]), std=np.array([200.0])),
            future_exogenous_full_standardizer=Standardizer(
                mean=np.array([1000.0, pd_mean, 5000.0]),
                std=np.array([200.0, pd_std, 800.0]),
            ),
        )

    timeline = combine_splits_chronologically(splits)
    assert timeline.predispatch_rrp_index == 1
    assert timeline.raw_predispatch_rrp is not None
    expected_first = np.broadcast_to(raw_pd[: len(splits[0]), None], (len(splits[0]), 4))
    np.testing.assert_allclose(timeline.raw_predispatch_rrp[: len(splits[0])], expected_first, rtol=1e-5, atol=1e-3)
