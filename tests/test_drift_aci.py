"""Unit tests for Route 2 asymmetric location-scale online conformal calibrators."""
import numpy as np
import pytest

from forecasting.drift_adaptation import (
    assert_no_test_split_path,
    calibrate_trajectory_identity,
    calibrate_trajectory_ls_aci,
    calibrate_trajectory_ls_cqr,
    calibrate_trajectory_r28,
    paired_block_bootstrap_ci,
)


def _make_synthetic_regime_stream(n: int = 1600, h: int = 6):
    rng = np.random.default_rng(2026)
    origins = np.arange(n, dtype=np.int64) * 3600
    shift_pt = n // 2
    level = np.where(np.arange(n)[:, None] < shift_pt, 60.0, 210.0)
    scale = np.where(np.arange(n)[:, None] < shift_pt, 15.0, 65.0)
    actual = level + scale * rng.normal(size=(n, h))

    # Base model predicts stagnant ~60 level with under-covered narrow spreads after shift
    base_med = 60.0 + 10.0 * rng.normal(size=(n, h))
    z_offsets = np.array([-1.2, -0.7, 0.0, 0.7, 1.2]) * 12.0
    base_q = base_med[..., None] + z_offsets[None, None, :]
    return base_q, actual, origins


def _pinball_qs(q: np.ndarray, y: np.ndarray) -> float:
    levels = np.array([0.05, 0.10, 0.50, 0.90, 0.95])
    err = y[..., None] - q
    return float(2.0 * np.mean(np.maximum(levels * err, (levels - 1.0) * err)))


def test_test_path_guard_blocks_test_paths():
    with pytest.raises(RuntimeError, match="Refusing to touch test-split path"):
        assert_no_test_split_path("outputs/fair_hpo_v3_test/NSW1/lightgbm/seed2026.npz")
    assert_no_test_split_path("outputs/fair_hpo_v3/NSW1/lightgbm/frozen_best.json")


def test_strict_causality_under_future_actual_perturbation():
    base_q, actual, origins = _make_synthetic_regime_stream(n=900, h=4)
    k = 600
    actual_perturbed = actual.copy()
    actual_perturbed[k:] += 1e6

    # Origin t cannot observe origin k until origin[k] + 24h <= origin[t]
    unobservable_end = k + 24  # hourly origins

    for fn, kwargs in (
        (calibrate_trajectory_r28, {"window_days": 14}),
        (calibrate_trajectory_ls_cqr, {"w_loc": 14, "w_scale": 21, "scale_stride_hours": 1, "min_scale_origins": 24}),
        (calibrate_trajectory_ls_aci, {"w_loc": 14, "eta": 0.08}),
    ):
        res_clean = fn(base_q, actual, origins, **kwargs)
        res_pert = fn(base_q, actual_perturbed, origins, **kwargs)
        q_clean = res_clean[0] if isinstance(res_clean, tuple) else res_clean
        q_pert = res_pert[0] if isinstance(res_pert, tuple) else res_pert
        np.testing.assert_array_equal(q_clean[:unobservable_end], q_pert[:unobservable_end])


def test_zero_change_identity_limits():
    base_q, actual, origins = _make_synthetic_regime_stream(n=300, h=4)
    q_id = calibrate_trajectory_identity(base_q, actual, origins)
    q_cqr, _ = calibrate_trajectory_ls_cqr(base_q, actual, origins, beta_loc=0.0, lambda_scale=0.0)
    q_aci, _ = calibrate_trajectory_ls_aci(base_q, actual, origins, beta_loc=0.0, eta=0.0)
    np.testing.assert_array_equal(q_cqr, q_id)
    np.testing.assert_array_equal(q_aci, q_id)


def test_monotonicity_under_extreme_spikes_and_negative_prices():
    base_q, actual, origins = _make_synthetic_regime_stream(n=400, h=4)
    actual[150:170] = -1000.0
    actual[250:260] = 16600.0
    for fn, kwargs in (
        (calibrate_trajectory_ls_cqr, {"w_loc": 7, "w_scale": 14, "min_scale_origins": 24}),
        (calibrate_trajectory_ls_aci, {"w_loc": 7, "eta": 0.12}),
    ):
        q_out, _ = fn(base_q, actual, origins, **kwargs)
        assert np.isfinite(q_out).all()
        assert np.all(np.diff(q_out, axis=-1) >= -1e-12)


def test_ls_cqr_and_ls_aci_improve_post_shift_qs_and_coverage():
    base_q, actual, origins = _make_synthetic_regime_stream(n=2600, h=6)
    sl = slice(1600, 2600)
    q_id = calibrate_trajectory_identity(base_q, actual, origins)
    q_r28 = calibrate_trajectory_r28(base_q, actual, origins, window_days=14, clip_val=200.0)
    q_cqr, _ = calibrate_trajectory_ls_cqr(
        base_q, actual, origins, w_loc=14, beta_loc=1.0, c_loc=200.0, w_scale=28, lambda_scale=1.0
    )
    q_aci, _ = calibrate_trajectory_ls_aci(
        base_q, actual, origins, w_loc=14, beta_loc=1.0, c_loc=200.0, eta=0.08
    )

    qs_id = _pinball_qs(q_id[sl], actual[sl])
    qs_r28 = _pinball_qs(q_r28[sl], actual[sl])
    qs_cqr = _pinball_qs(q_cqr[sl], actual[sl])
    qs_aci = _pinball_qs(q_aci[sl], actual[sl])
    assert qs_cqr < qs_r28 < qs_id
    assert qs_aci < qs_r28 < qs_id

    cov90_r28 = float(np.mean((actual[sl] >= q_r28[sl][..., 0]) & (actual[sl] <= q_r28[sl][..., 4])))
    cov90_cqr = float(np.mean((actual[sl] >= q_cqr[sl][..., 0]) & (actual[sl] <= q_cqr[sl][..., 4])))
    cov90_aci = float(np.mean((actual[sl] >= q_aci[sl][..., 0]) & (actual[sl] <= q_aci[sl][..., 4])))
    assert abs(cov90_cqr - 0.90) < abs(cov90_r28 - 0.90)
    assert abs(cov90_aci - 0.90) < abs(cov90_r28 - 0.90)


def test_paired_block_bootstrap_ci_detects_clear_improvement():
    n = 480
    origins = np.arange(n, dtype=np.int64) * 3600
    ref = {r: np.full(n, 40.0) for r in ("NSW1", "QLD1", "TAS1")}
    cand = {r: np.full(n, 35.0) for r in ("NSW1", "QLD1", "TAS1")}
    ci = paired_block_bootstrap_ci(cand, ref, origins, block_days=7, n_boot=200, seed=2026)
    assert ci["mean_diff"] == pytest.approx(-5.0)
    assert ci["ci_high"] < 0.0
