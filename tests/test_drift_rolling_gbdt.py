"""Unit tests for Route 1 dual-window weighted rolling GBDT and Route 2 stacking."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from forecasting.drift_adaptation import (
    TimelineMemmapCache,
    calibrate_trajectory_ls_aci,
    compute_dual_window_weights,
    create_spawn_pool,
    run_causal_gbdt_trajectory,
)

QUANTILE_LEVELS = np.array([0.05, 0.10, 0.50, 0.90, 0.95], dtype=np.float64)


def _pinball_qs(quantiles: np.ndarray, actual: np.ndarray) -> float:
    q = np.sort(quantiles, axis=-1)
    err = actual[..., None] - q
    pb = 2.0 * np.maximum(QUANTILE_LEVELS * err, (QUANTILE_LEVELS - 1.0) * err)
    return float(pb.mean())


def _coverage(quantiles: np.ndarray, actual: np.ndarray) -> tuple[float, float]:
    q = np.sort(quantiles, axis=-1)
    c80 = float(np.mean((actual >= q[..., 1]) & (actual <= q[..., 3])))
    c90 = float(np.mean((actual >= q[..., 0]) & (actual <= q[..., 4])))
    return c80, c90


def test_route1_test_path_guard(tmp_path: Path) -> None:
    arr = np.zeros((4, 24), dtype=np.float64)
    o = np.arange(4, dtype=np.int64) * 3600 + 1_600_000_000
    t = o[:, None] + np.arange(1, 25, dtype=np.int64)[None, :] * 3600
    with pytest.raises(RuntimeError, match="test-split"):
        TimelineMemmapCache.from_arrays(
            x_flat=np.zeros((4, 6), dtype=np.float32),
            y_scaled=arr,
            actual=arr,
            origin_unix=o,
            target_time_unix=t,
            cache_dir="/tmp/outputs/fair_hpo_v3_test/NSW1",
            region="NSW1",
            timeline_id="bad",
            target_mean=0.0,
            target_std=1.0,
        )

    fake_test_split = SimpleNamespace(
        metadata={
            "split": "test",
            "region": "NSW1",
            "target_mean": 0.0,
            "target_std": 1.0,
            "price_transform": "identity",
            "preprocessing_hash": "h",
        },
        inputs={},
        actual=arr,
        target=arr,
        origin_unix=o,
        target_time_unix=t,
    )
    with pytest.raises(RuntimeError, match="held-out test split"):
        TimelineMemmapCache.from_splits(
            [fake_test_split],
            tmp_path / "cache",
            region="NSW1",
            timeline_id="bad2",
            fold_bounds={},
            warmup_bounds={},
        )


def test_dual_window_weights_limits_and_monotonicity() -> None:
    refit_u = 1_700_000_000
    origins = refit_u - np.arange(1000, 0, -1, dtype=np.int64) * 3600

    w_unif = compute_dual_window_weights(
        origins,
        refit_u,
        tau_slow_days=1e9,
        tau_fast_days=1e9,
        alpha_fast=0.0,
        min_weight=0.05,
    )
    assert np.allclose(w_unif, 1.0, atol=1e-4)

    w_dual = compute_dual_window_weights(
        origins,
        refit_u,
        tau_slow_days=540.0,
        tau_fast_days=14.0,
        alpha_fast=0.5,
        min_weight=0.05,
    )
    assert np.isclose(float(np.mean(w_dual)), 1.0, atol=1e-4)
    assert float(np.min(w_dual)) >= 0.05 - 1e-5
    assert np.all(np.diff(w_dual) >= -1e-7)
    assert w_dual[-1] > w_dual[0]


def test_rolling_gbdt_strict_24h_causality(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    n, h_cnt, d = 600, 24, 12
    origin = 1_600_000_000 + np.arange(n, dtype=np.int64) * 3600
    target_time = origin[:, None] + np.arange(1, h_cnt + 1, dtype=np.int64)[None, :] * 3600
    x = rng.normal(size=(n, d)).astype(np.float32)
    actual = (50.0 + 15.0 * x[:, [0]] + rng.normal(scale=2.0, size=(n, h_cnt))).astype(np.float64)

    eval_idx_start = 480
    sim_start = int(origin[eval_idx_start])
    eval_end = int(origin[eval_idx_start + 48])  # 48h eval window

    clean_cache = TimelineMemmapCache.from_arrays(
        x_flat=x,
        y_scaled=actual,
        actual=actual,
        origin_unix=origin,
        target_time_unix=target_time,
        cache_dir=tmp_path / "clean",
        region="NSW1",
        timeline_id="syn_clean",
        target_mean=0.0,
        target_std=1.0,
    )

    corrupt_actual = actual.copy()
    future_mask = target_time[:, -1] > (sim_start - 24 * 3600)
    corrupt_actual[future_mask] += 1e6
    corrupt_cache = TimelineMemmapCache.from_arrays(
        x_flat=x,
        y_scaled=corrupt_actual,
        actual=corrupt_actual,
        origin_unix=origin,
        target_time_unix=target_time,
        cache_dir=tmp_path / "corrupt",
        region="NSW1",
        timeline_id="syn_corrupt",
        target_mean=0.0,
        target_std=1.0,
    )

    lgb_params = {
        "learning_rate": 0.08,
        "num_leaves": 15,
        "min_child_samples": 20,
        "subsample": 1.0,
        "colsample_bytree": 1.0,
        "reg_lambda": 1.0,
    }
    pool = create_spawn_pool(n_workers=2, threads_per_worker=1)
    try:
        res_clean = run_causal_gbdt_trajectory(
            clean_cache,
            sim_start,
            eval_end,
            lgb_params=lgb_params,
            seed=2026,
            mode="rolling_weighted",
            window_long_days=30,
            refit_days=7,
            tau_slow_days=14.0,
            tau_fast_days=3.0,
            alpha_fast=0.5,
            val_days=3,
            max_rounds=60,
            min_rounds=20,
            pool=pool,
            threads_per_worker=1,
        )
        res_corrupt = run_causal_gbdt_trajectory(
            corrupt_cache,
            sim_start,
            eval_end,
            lgb_params=lgb_params,
            seed=2026,
            mode="rolling_weighted",
            window_long_days=30,
            refit_days=7,
            tau_slow_days=14.0,
            tau_fast_days=3.0,
            alpha_fast=0.5,
            val_days=3,
            max_rounds=60,
            min_rounds=20,
            pool=pool,
            threads_per_worker=1,
        )
    finally:
        pool.close()
        pool.join()

    assert np.array_equal(res_clean["quantiles"], res_corrupt["quantiles"])
    assert res_clean["selected_rounds"] == res_corrupt["selected_rounds"]


def test_rolling_gbdt_regime_shift_and_aci_stack(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    n, h_cnt, d = 1200, 24, 10
    origin = 1_600_000_000 + np.arange(n, dtype=np.int64) * 3600
    target_time = origin[:, None] + np.arange(1, h_cnt + 1, dtype=np.int64)[None, :] * 3600
    x = rng.normal(size=(n, d)).astype(np.float32)

    shift_idx = 700
    actual = np.empty((n, h_cnt), dtype=np.float64)
    actual[:shift_idx] = 30.0 + 2.0 * x[:shift_idx, [0]] + rng.normal(scale=2.0, size=(shift_idx, h_cnt))
    actual[shift_idx:] = 95.0 + 2.0 * x[shift_idx:, [0]] + rng.normal(scale=8.0, size=(n - shift_idx, h_cnt))

    cache = TimelineMemmapCache.from_arrays(
        x_flat=x,
        y_scaled=actual,
        actual=actual,
        origin_unix=origin,
        target_time_unix=target_time,
        cache_dir=tmp_path / "drift",
        region="NSW1",
        timeline_id="syn_drift",
        target_mean=0.0,
        target_std=1.0,
    )

    sim_start = int(origin[650])
    eval_end = int(origin[-1]) + 1
    eval_split_u = int(origin[850])  # post-shift scoring slice after transition
    lgb_params = {
        "learning_rate": 0.08,
        "num_leaves": 15,
        "min_child_samples": 15,
        "subsample": 1.0,
        "colsample_bytree": 1.0,
        "reg_lambda": 0.0,
    }

    pool = create_spawn_pool(n_workers=2, threads_per_worker=1)
    try:
        res_static = run_causal_gbdt_trajectory(
            cache,
            sim_start,
            eval_end,
            lgb_params=lgb_params,
            seed=2026,
            mode="static_uniform",
            window_long_days=None,
            refit_days=None,
            val_days=4,
            max_rounds=80,
            min_rounds=20,
            pool=pool,
            threads_per_worker=1,
        )
        res_roll = run_causal_gbdt_trajectory(
            cache,
            sim_start,
            eval_end,
            lgb_params=lgb_params,
            seed=2026,
            mode="rolling_weighted",
            window_long_days=45,
            refit_days=3,
            tau_slow_days=14.0,
            tau_fast_days=3.0,
            alpha_fast=0.65,
            min_weight=0.05,
            val_days=4,
            max_rounds=80,
            min_rounds=20,
            pool=pool,
            threads_per_worker=1,
        )
    finally:
        pool.close()
        pool.join()

    mask = res_static["origin_unix"] >= eval_split_u
    qs_static = _pinball_qs(res_static["quantiles"][mask], res_static["actual"][mask])
    qs_roll = _pinball_qs(res_roll["quantiles"][mask], res_roll["actual"][mask])
    assert qs_roll < qs_static

    stacked_q, _ = calibrate_trajectory_ls_aci(
        res_roll["quantiles"],
        res_roll["actual"],
        res_roll["origin_unix"],
        w_loc=14,
        beta_loc=1.0,
        c_loc=40.0,
        eta=0.05,
        rho=0.001,
    )
    assert np.isfinite(stacked_q).all()
    assert np.all(np.diff(stacked_q, axis=-1) >= -1e-12)
    qs_stack = _pinball_qs(stacked_q[mask], res_roll["actual"][mask])
    c80_roll, _ = _coverage(res_roll["quantiles"][mask], res_roll["actual"][mask])
    c80_stack, _ = _coverage(stacked_q[mask], res_roll["actual"][mask])
    assert qs_stack <= qs_roll
    assert abs(c80_stack - 0.80) <= abs(c80_roll - 0.80) + 0.05


def test_multi_cadence_shared_kernel_exactness(tmp_path: Path) -> None:
    from forecasting.drift_adaptation import KernelRunSpec, run_batched_kernel_specs

    rng = np.random.default_rng(123)
    n, h_cnt, d = 900, 6, 10
    origin = 1_600_000_000 + np.arange(n, dtype=np.int64) * 3600
    target_time = origin[:, None] + np.arange(1, h_cnt + 1, dtype=np.int64)[None, :] * 3600
    x = rng.normal(size=(n, d)).astype(np.float32)
    actual = (40.0 + 5.0 * x[:, [0]] - 2.0 * x[:, [1]] + rng.normal(scale=3.0, size=(n, h_cnt))).astype(np.float64)

    cache = TimelineMemmapCache.from_arrays(
        x_flat=x,
        y_scaled=actual,
        actual=actual,
        origin_unix=origin,
        target_time_unix=target_time,
        cache_dir=tmp_path / "exact",
        region="NSW1",
        timeline_id="syn_exact",
        target_mean=0.0,
        target_std=1.0,
    )

    sim_start = int(origin[700])
    eval_end = int(origin[-1]) + 1  # ~8.3 days -> covers >2 blocks of 4d and >4 blocks of 2d
    lgb_params = {
        "learning_rate": 0.08,
        "num_leaves": 15,
        "min_child_samples": 15,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
    }

    spec = KernelRunSpec(
        spec_id="k1",
        timeline=cache,
        sim_start_unix=sim_start,
        eval_end_unix=eval_end,
        lgb_params=lgb_params,
        seed=2026,
        mode="weighted",
        cadence_to_name={None: "cand_static", 4: "cand_roll4", 2: "cand_roll2"},
        window_long_days=20,
        tau_slow_days=14.0,
        tau_fast_days=3.0,
        alpha_fast=0.45,
        min_weight=0.05,
    )

    batched = run_batched_kernel_specs(
        [spec],
        preds_dir=tmp_path / "preds",
        val_days=4,
        max_rounds=80,
        min_rounds=20,
        interval=10,
        patience=50,
        min_train_rows=100,
        n_workers=2,
        threads_per_worker=1,
    )

    pool = create_spawn_pool(n_workers=2, threads_per_worker=1)
    try:
        ref_static = run_causal_gbdt_trajectory(
            cache, sim_start, eval_end, lgb_params=lgb_params, seed=2026,
            mode="static_weighted", window_long_days=20, refit_days=None,
            tau_slow_days=14.0, tau_fast_days=3.0, alpha_fast=0.45, min_weight=0.05,
            val_days=4, max_rounds=80, min_rounds=20, interval=10, patience=50,
            min_train_rows=100, pool=pool, threads_per_worker=1,
        )
        ref_roll4 = run_causal_gbdt_trajectory(
            cache, sim_start, eval_end, lgb_params=lgb_params, seed=2026,
            mode="rolling_weighted", window_long_days=20, refit_days=4,
            tau_slow_days=14.0, tau_fast_days=3.0, alpha_fast=0.45, min_weight=0.05,
            val_days=4, max_rounds=80, min_rounds=20, interval=10, patience=50,
            min_train_rows=100, pool=pool, threads_per_worker=1,
        )
        ref_roll2 = run_causal_gbdt_trajectory(
            cache, sim_start, eval_end, lgb_params=lgb_params, seed=2026,
            mode="rolling_weighted", window_long_days=20, refit_days=2,
            tau_slow_days=14.0, tau_fast_days=3.0, alpha_fast=0.45, min_weight=0.05,
            val_days=4, max_rounds=80, min_rounds=20, interval=10, patience=50,
            min_train_rows=100, pool=pool, threads_per_worker=1,
        )
    finally:
        pool.close()
        pool.join()

    for cname, ref in (("cand_static", ref_static), ("cand_roll4", ref_roll4), ("cand_roll2", ref_roll2)):
        assert batched[cname]["selected_rounds"] == ref["selected_rounds"]
        assert np.allclose(batched[cname]["quantiles"], ref["quantiles"], atol=1e-10, rtol=0.0)


def test_batched_kernel_checkpoint_resume_exactness(tmp_path: Path) -> None:
    from forecasting.drift_adaptation import KernelRunSpec, run_batched_kernel_specs

    rng = np.random.default_rng(999)
    n, h_cnt, d = 700, 4, 8
    origin = 1_600_000_000 + np.arange(n, dtype=np.int64) * 3600
    target_time = origin[:, None] + np.arange(1, h_cnt + 1, dtype=np.int64)[None, :] * 3600
    x = rng.normal(size=(n, d)).astype(np.float32)
    actual = (25.0 + 3.0 * x[:, [0]] + rng.normal(scale=2.0, size=(n, h_cnt))).astype(np.float64)

    cache = TimelineMemmapCache.from_arrays(
        x_flat=x,
        y_scaled=actual,
        actual=actual,
        origin_unix=origin,
        target_time_unix=target_time,
        cache_dir=tmp_path / "ckpt_cache",
        region="NSW1",
        timeline_id="syn_ckpt",
        target_mean=0.0,
        target_std=1.0,
    )
    sim_start = int(origin[550])
    eval_end = int(origin[-1]) + 1
    lgb_params = {
        "learning_rate": 0.08,
        "num_leaves": 15,
        "min_child_samples": 15,
        "subsample": 1.0,
        "colsample_bytree": 1.0,
        "reg_lambda": 1.0,
    }
    spec = KernelRunSpec(
        spec_id="ckpt_spec",
        timeline=cache,
        sim_start_unix=sim_start,
        eval_end_unix=eval_end,
        lgb_params=lgb_params,
        seed=2026,
        mode="weighted",
        cadence_to_name={None: "c_static", 2: "c_roll2"},
        window_long_days=18,
        tau_slow_days=14.0,
        tau_fast_days=3.0,
        alpha_fast=0.45,
        min_weight=0.05,
    )
    preds_dir = tmp_path / "preds_ckpt"
    first = run_batched_kernel_specs(
        [spec],
        preds_dir=preds_dir,
        val_days=3,
        max_rounds=50,
        min_rounds=20,
        interval=10,
        patience=30,
        min_train_rows=80,
        n_workers=2,
        threads_per_worker=1,
    )
    assert any((preds_dir / "_ckpt_rounds").glob("*.json"))
    blk_files = sorted((preds_dir / "_ckpt_blocks").glob("*.npy"))
    assert len(blk_files) >= 2

    # Simulate partial crash: remove final npz + delete one block checkpoint, keep round checkpoint + remaining blocks
    for npz_file in preds_dir.glob("*.npz"):
        npz_file.unlink()
    blk_files[-1].unlink()

    resumed = run_batched_kernel_specs(
        [spec],
        preds_dir=preds_dir,
        val_days=3,
        max_rounds=50,
        min_rounds=20,
        interval=10,
        patience=30,
        min_train_rows=80,
        n_workers=2,
        threads_per_worker=1,
    )
    for cname in ("c_static", "c_roll2"):
        assert resumed[cname]["selected_rounds"] == first[cname]["selected_rounds"]
        assert np.array_equal(resumed[cname]["quantiles"], first[cname]["quantiles"])
