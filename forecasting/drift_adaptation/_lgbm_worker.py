"""Torch-free LightGBM worker functions for multiprocessing (spawn) rolling GBDT fits.

Do NOT import torch or forecasting.aligned_inputs here so spawned workers keep clean
OpenMP thread pools without parent OpenMP state or C++ threading segfaults.
"""
from __future__ import annotations

import os
from typing import Any

import lightgbm as lgb
import numpy as np

QUANTILE_LEVELS = (0.05, 0.10, 0.50, 0.90, 0.95)


def compute_dual_window_weights(
    origin_unix: np.ndarray,
    refit_origin_unix: int,
    *,
    tau_slow_days: float,
    tau_fast_days: float,
    alpha_fast: float,
    min_weight: float = 0.05,
) -> np.ndarray:
    """Compute dual-timescale exponential-mixture sample weights normalized to mean 1.0."""
    orig = np.asarray(origin_unix, dtype=np.float64)
    if orig.ndim != 1 or orig.size == 0:
        raise ValueError("origin_unix must be a non-empty 1D array")
    if tau_slow_days <= 0.0 or tau_fast_days <= 0.0:
        raise ValueError("tau_slow_days and tau_fast_days must be positive")
    if not (0.0 <= alpha_fast <= 1.0):
        raise ValueError("alpha_fast must be in [0, 1]")
    if not (0.0 < min_weight <= 1.0):
        raise ValueError("min_weight must be in (0, 1]")

    age_days = np.maximum(0.0, (float(refit_origin_unix) - orig) / 86400.0)
    u = (1.0 - float(alpha_fast)) * np.exp(-age_days / float(tau_slow_days)) + float(alpha_fast) * np.exp(
        -age_days / float(tau_fast_days)
    )
    u_mean = float(np.mean(u))
    if not np.isfinite(u_mean) or u_mean <= 0.0:
        raise ValueError("Non-finite or non-positive raw weight mean")
    u = u / u_mean
    u = np.maximum(u, float(min_weight))
    u = u / float(np.mean(u))
    return u.astype(np.float32)


def _select_rounds_single_horizon_from_datasets(
    dtr: lgb.Dataset,
    dva: lgb.Dataset,
    y_val: np.ndarray,
    h: int,
    *,
    lgb_params: dict[str, Any],
    seed: int,
    n_threads: int,
    max_rounds: int,
    min_rounds: int,
    interval: int,
    patience: int,
) -> int:
    base_params = dict(
        bagging_freq=1,
        verbosity=-1,
        metric="None",
        force_col_wise=True,
        feature_pre_filter=False,
        num_threads=n_threads,
        seed=seed,
    )
    base_params.update(lgb_params)

    boosters = []
    for level in QUANTILE_LEVELS:
        p = dict(base_params, objective="quantile", alpha=float(level))
        booster = lgb.Booster(params=p, train_set=dtr)
        booster.add_valid(dva, "selection")
        boosters.append(booster)

    q_arr = np.asarray(QUANTILE_LEVELS, dtype=np.float64)
    best_score = np.inf
    best_round = min_rounds
    for rounds in range(1, max_rounds + 1):
        for booster in boosters:
            booster.update()
        if rounds != 1 and rounds != max_rounds and (rounds % interval) != 0:
            continue
        cached: list[np.ndarray] = []

        def _capture(predicted: np.ndarray, dataset: lgb.Dataset) -> tuple[str, float, bool]:
            cached.append(np.array(predicted, copy=True))
            return "cache_only", 0.0, False

        for booster in boosters:
            booster.eval_valid(feval=_capture)
        vals = np.sort(np.column_stack(cached), axis=-1)
        res = y_val[:, None] - vals
        score = float(np.maximum(q_arr * res, (q_arr - 1.0) * res).mean())
        if not np.isfinite(score):
            raise FloatingPointError(f"Non-finite validation pinball score for h={h}")
        if score < best_score:
            best_score = score
            best_round = rounds
        if rounds >= min_rounds and (rounds - best_round) >= patience:
            break

    return int(np.clip(best_round, min_rounds, max_rounds))


def select_horizon_rounds_task(task: dict[str, Any]) -> tuple[int, int]:
    """Select best boosting round for a single horizon on a causal validation block."""
    n_threads = int(task["num_threads"])
    os.environ["OMP_NUM_THREADS"] = str(n_threads)
    os.environ["MKL_NUM_THREADS"] = str(n_threads)

    h = int(task["h"])
    fit_idx = np.asarray(task["fit_idx"], dtype=np.int64)
    val_idx = np.asarray(task["val_idx"], dtype=np.int64)
    w_fit = np.asarray(task["w_fit"], dtype=np.float32)

    X = np.load(task["x_path"], mmap_mode="r")
    Y = np.load(task["y_path"], mmap_mode="r")

    x_fit = np.ascontiguousarray(X[fit_idx], dtype=np.float32)
    y_fit = np.ascontiguousarray(Y[fit_idx, h], dtype=np.float64)
    x_val = np.ascontiguousarray(X[val_idx], dtype=np.float32)
    y_val = np.ascontiguousarray(Y[val_idx, h], dtype=np.float64)

    dtr = lgb.Dataset(
        x_fit, label=y_fit, weight=w_fit, params=dict(force_col_wise=True, feature_pre_filter=False, min_data_in_leaf=int(task['lgb_params'].get('min_child_samples', 20))), free_raw_data=False
    ).construct()
    dva = lgb.Dataset(x_val, label=y_val, reference=dtr, free_raw_data=False).construct()
    best_round = _select_rounds_single_horizon_from_datasets(
        dtr,
        dva,
        y_val,
        h,
        lgb_params=task["lgb_params"],
        seed=int(task["seed"]),
        n_threads=n_threads,
        max_rounds=int(task.get("max_rounds", 400)),
        min_rounds=int(task.get("min_rounds", 40)),
        interval=int(task.get("interval", 10)),
        patience=int(task.get("patience", 50)),
    )
    return h, best_round


def select_all_horizons_rounds_task(task: dict[str, Any]) -> tuple[Any, list[int]]:
    """Select best boosting rounds for all horizons in one worker via Dataset.set_label reuse."""
    n_threads = int(task["num_threads"])
    os.environ["OMP_NUM_THREADS"] = str(n_threads)
    os.environ["MKL_NUM_THREADS"] = str(n_threads)

    fit_idx = np.asarray(task["fit_idx"], dtype=np.int64)
    val_idx = np.asarray(task["val_idx"], dtype=np.int64)
    w_fit = np.asarray(task["w_fit"], dtype=np.float32)
    horizon = int(task["horizon"])

    X = np.load(task["x_path"], mmap_mode="r")
    Y = np.load(task["y_path"], mmap_mode="r")

    x_fit = np.ascontiguousarray(X[fit_idx], dtype=np.float32)
    y_fit_all = np.ascontiguousarray(Y[fit_idx], dtype=np.float64)
    x_val = np.ascontiguousarray(X[val_idx], dtype=np.float32)
    y_val_all = np.ascontiguousarray(Y[val_idx], dtype=np.float64)

    dtr = lgb.Dataset(
        x_fit,
        label=np.ascontiguousarray(y_fit_all[:, 0]),
        weight=w_fit,
        params=dict(force_col_wise=True, feature_pre_filter=False, min_data_in_leaf=int(task['lgb_params'].get('min_child_samples', 20))),
        free_raw_data=False,
    ).construct()
    dva = lgb.Dataset(
        x_val,
        label=np.ascontiguousarray(y_val_all[:, 0]),
        reference=dtr,
        free_raw_data=False,
    ).construct()

    selected: list[int] = []
    for h in range(horizon):
        if h > 0:
            dtr.set_label(np.ascontiguousarray(y_fit_all[:, h]))
            dva.set_label(np.ascontiguousarray(y_val_all[:, h]))
        selected.append(
            _select_rounds_single_horizon_from_datasets(
                dtr,
                dva,
                y_val_all[:, h],
                h,
                lgb_params=task["lgb_params"],
                seed=int(task["seed"]),
                n_threads=n_threads,
                max_rounds=int(task.get("max_rounds", 550)),
                min_rounds=int(task.get("min_rounds", 60)),
                interval=int(task.get("interval", 20)),
                patience=int(task.get("patience", 60)),
            )
        )
    return task["job_key"], selected


def fit_predict_block_horizon_task(task: dict[str, Any]) -> tuple[int, int, np.ndarray]:
    """Fit 5 quantile boosters for one (block, horizon) and return raw-space sorted predictions."""
    n_threads = int(task["num_threads"])
    os.environ["OMP_NUM_THREADS"] = str(n_threads)
    os.environ["MKL_NUM_THREADS"] = str(n_threads)

    block_id = int(task["block_id"])
    h = int(task["h"])
    n_rounds = int(task["n_rounds"])
    tr_idx = np.asarray(task["tr_idx"], dtype=np.int64)
    ev_idx = np.asarray(task["ev_idx"], dtype=np.int64)
    w_tr = np.asarray(task["w_tr"], dtype=np.float32)

    X = np.load(task["x_path"], mmap_mode="r")
    Y = np.load(task["y_path"], mmap_mode="r")

    x_tr = np.ascontiguousarray(X[tr_idx], dtype=np.float32)
    y_tr = np.ascontiguousarray(Y[tr_idx, h], dtype=np.float64)
    x_ev = np.ascontiguousarray(X[ev_idx], dtype=np.float32)

    dtr = lgb.Dataset(x_tr, label=y_tr, weight=w_tr, params=dict(force_col_wise=True, feature_pre_filter=False, min_data_in_leaf=int(task['lgb_params'].get('min_child_samples', 20))), free_raw_data=True)

    base_params = dict(
        bagging_freq=1,
        verbosity=-1,
        force_col_wise=True,
        feature_pre_filter=False,
        num_threads=n_threads,
        seed=int(task["seed"]),
    )
    base_params.update(task["lgb_params"])

    preds = []
    for level in QUANTILE_LEVELS:
        p = dict(base_params, objective="quantile", alpha=float(level))
        booster = lgb.train(params=p, train_set=dtr, num_boost_round=n_rounds)
        preds.append(booster.predict(x_ev, num_threads=n_threads))

    target_mean = float(task["target_mean"])
    target_std = float(task["target_std"])
    out = np.column_stack(preds).astype(np.float64) * target_std + target_mean
    if not np.isfinite(out).all():
        raise FloatingPointError(f"Non-finite prediction for block={block_id}, h={h}")
    return block_id, h, np.sort(out, axis=-1)


def fit_predict_full_block_multi_slice_task(task: dict[str, Any]) -> dict[str, Any]:
    """Fit all H horizons of one block reusing one binned Dataset via set_label."""
    n_threads = int(task["num_threads"])
    os.environ["OMP_NUM_THREADS"] = str(n_threads)
    os.environ["MKL_NUM_THREADS"] = str(n_threads)

    tr_idx = np.asarray(task["tr_idx"], dtype=np.int64)
    ev_idx = np.asarray(task["ev_idx"], dtype=np.int64)
    w_tr = np.asarray(task["w_tr"], dtype=np.float32)
    selected_rounds = [int(r) for r in task["selected_rounds"]]
    horizon = len(selected_rounds)

    X = np.load(task["x_path"], mmap_mode="r")
    Y = np.load(task["y_path"], mmap_mode="r")

    x_tr = np.ascontiguousarray(X[tr_idx], dtype=np.float32)
    y_tr_all = np.ascontiguousarray(Y[tr_idx], dtype=np.float64)
    x_ev = np.ascontiguousarray(X[ev_idx], dtype=np.float32)

    dtr = lgb.Dataset(
        x_tr,
        label=np.ascontiguousarray(y_tr_all[:, 0]),
        weight=w_tr,
        params=dict(force_col_wise=True, feature_pre_filter=False, min_data_in_leaf=int(task['lgb_params'].get('min_child_samples', 20))),
        free_raw_data=False,
    ).construct()

    base_params = dict(
        bagging_freq=1,
        verbosity=-1,
        force_col_wise=True,
        feature_pre_filter=False,
        num_threads=n_threads,
        seed=int(task["seed"]),
    )
    base_params.update(task["lgb_params"])

    target_mean = float(task["target_mean"])
    target_std = float(task["target_std"])
    out = np.empty((len(ev_idx), horizon, len(QUANTILE_LEVELS)), dtype=np.float64)

    for h in range(horizon):
        if h > 0:
            dtr.set_label(np.ascontiguousarray(y_tr_all[:, h]))
        n_rounds = selected_rounds[h]
        preds = []
        for level in QUANTILE_LEVELS:
            p = dict(base_params, objective="quantile", alpha=float(level))
            booster = lgb.train(params=p, train_set=dtr, num_boost_round=n_rounds)
            preds.append(booster.predict(x_ev, num_threads=n_threads))
        out_h = np.column_stack(preds).astype(np.float64) * target_std + target_mean
        if not np.isfinite(out_h).all():
            raise FloatingPointError(f"Non-finite prediction for job={task['job_id']}, h={h}")
        out[:, h, :] = np.sort(out_h, axis=-1)

    return {"job_id": task["job_id"], "quantiles": out}
