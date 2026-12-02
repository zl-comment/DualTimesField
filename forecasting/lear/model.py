"""LEAR (Lago et al., 2021) adaptation with VST, structured ARX lags, and CP calibration."""
from __future__ import annotations

from typing import Any

import numpy as np

from ..aligned_inputs import invert_target_values
from ..common.calibration import absolute_residual_cp
from ..datasets import PriceTransform, _fit_price_transform

DEFAULT_QUANTILES = (0.05, 0.10, 0.50, 0.90, 0.95)
DEFAULT_ALPHA_GRID = tuple(np.geomspace(1.0, 1e-4, 25).tolist())


def _safe_zscore_fit(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = x.mean(axis=0, dtype=np.float64)
    std = x.std(axis=0, dtype=np.float64)
    std = np.where(std > 1e-8, std, 1.0)
    return mean, std


def _safe_zscore_apply(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((x - mean) / std).astype(np.float64, copy=False)


def build_lear_horizon_features(split: Any, horizon: int, *, include_daily_stats: bool = True) -> np.ndarray:
    """Build structured LEAR-style covariates [N, F_h] for one horizon without future price leakage."""
    hv = np.asarray(split.inputs["history_values"], dtype=np.float64)  # [N, L, C_h]
    n, input_hours, _ = hv.shape
    output_hours = np.asarray(split.inputs["future_calendar"]).shape[1]
    if not (0 <= horizon < output_hours):
        raise ValueError(f"horizon {horizon} out of bounds for output_hours={output_hours}")

    parts: list[np.ndarray] = []
    # 1. Most recent 24h profile (or full window if <=24h)
    recent = min(input_hours, 24)
    parts.append(hv[:, -recent:, :].reshape(n, -1))

    # 2. Same-hour and adjacent-hour multi-day AR lags (d-1, d-2, d-3, ...)
    if input_hours > 24:
        lag_indices: list[int] = []
        days = input_hours // 24
        for d in range(1, days + 1):
            base = input_hours - 24 * d + (horizon % 24)
            for offset in (-1, 0, 1):
                idx = base + offset
                if 0 <= idx < input_hours - recent and idx not in lag_indices:
                    lag_indices.append(idx)
        if lag_indices:
            parts.append(hv[:, lag_indices, :].reshape(n, -1))

    # 3. Daily min/max/mean/std summary stats over the history window
    if include_daily_stats:
        if input_hours >= 24:
            days = input_hours // 24
            tail = hv[:, input_hours - 24 * days :, :].reshape(n, days, 24, hv.shape[2])
            parts.extend([
                tail.mean(axis=2).reshape(n, -1),
                tail.min(axis=2).reshape(n, -1),
                tail.max(axis=2).reshape(n, -1),
                tail.std(axis=2).reshape(n, -1),
            ])
        else:
            parts.extend([hv.mean(axis=1), hv.min(axis=1), hv.max(axis=1), hv.std(axis=1)])

    # 4. Target-hour calendar & most-recent origin calendar
    fc = np.asarray(split.inputs["future_calendar"], dtype=np.float64)
    if fc.shape[2] > 0:
        parts.append(fc[:, horizon, :])
    hc = np.asarray(split.inputs["history_calendar"], dtype=np.float64)
    if hc.shape[2] > 0:
        parts.append(hc[:, -1, :])

    # 5. Origin context (gas price)
    oc = np.asarray(split.inputs["origin_context"], dtype=np.float64).reshape(n, -1)
    if oc.shape[1] > 0:
        parts.append(oc)

    # 6. Target-hour exogenous covariates + cross-horizon daily summaries
    for key in ("future_exogenous", "ctf_exogenous", "quantile_exogenous"):
        arr = np.asarray(split.inputs[key], dtype=np.float64)
        if arr.shape[2] == 0:
            continue
        parts.append(arr[:, horizon, :])
        if include_daily_stats and key in ("future_exogenous", "ctf_exogenous"):
            parts.extend([arr.mean(axis=1), arr.min(axis=1), arr.max(axis=1)])

    return np.concatenate(parts, axis=1)


def _signed_residual_cp(
    pred: np.ndarray,
    cal_pred: np.ndarray,
    cal_actual: np.ndarray,
    quantile_levels: np.ndarray,
) -> np.ndarray:
    """Per-horizon signed residual quantile calibration in transformed space."""
    residuals = cal_actual - cal_pred  # [N_cal, H]
    offsets = np.quantile(residuals, quantile_levels, axis=0, method="linear").T  # [H, Q]
    return pred[..., None] + offsets[None, ...]


def fit_lear(
    train: Any,
    selection: Any,
    calibration: Any,
    evaluation: Any,
    *,
    q: np.ndarray,
    task: str,
    metric: str,
    p: dict[str, Any],
    metadata: dict[str, Any],
    artifacts: Any,
) -> Any:
    from sklearn.linear_model import Lasso
    from ..aligned_baselines import BaselinePrediction

    alphas = np.asarray(p.pop("alphas", DEFAULT_ALPHA_GRID), dtype=float)
    if alphas.ndim != 1 or not len(alphas) or not np.isfinite(alphas).all() or np.any(alphas <= 0):
        raise ValueError("LEAR alphas must be nonempty positive finite values")
    # Sort descending so warm_start follows the regularization path cleanly.
    alphas = np.sort(alphas)[::-1]
    max_iter = int(p.pop("max_iter", 5000))
    tol = float(p.pop("tol", 1e-4))
    calibration_mode = str(p.pop("calibration_mode", "asinh_cp"))
    if calibration_mode not in {"asinh_cp", "asinh_signed_cp", "raw_cp"}:
        raise ValueError(f"Unsupported LEAR calibration_mode: {calibration_mode}")
    include_daily_stats = bool(p.pop("include_daily_stats", True))
    fit_internal_asinh = bool(p.pop("fit_internal_asinh", True))
    if p:
        raise ValueError(f"Unsupported LEAR parameters: {sorted(p)}")

    split_transform = str(train.metadata.get("price_transform", "identity"))
    if split_transform == "asinh":
        vst_mode = "shared_split_asinh"
        y_train_t = np.asarray(train.target, dtype=np.float64)
        y_cal_t = np.asarray(calibration.target, dtype=np.float64)

        def to_raw(arr: np.ndarray) -> np.ndarray:
            return invert_target_values(arr, train.metadata, dtype=np.float64)
    elif fit_internal_asinh:
        vst_mode = "internal_train_asinh"
        pt: PriceTransform = _fit_price_transform("asinh", np.asarray(train.actual, dtype=np.float64).ravel())
        train_asinh = pt.forward(np.asarray(train.actual, dtype=np.float64))
        t_mean = float(train_asinh.mean())
        t_std = float(train_asinh.std())
        if not np.isfinite(t_std) or t_std <= 0.0:
            t_std = 1.0
        y_train_t = (train_asinh - t_mean) / t_std
        y_cal_t = (pt.forward(np.asarray(calibration.actual, dtype=np.float64)) - t_mean) / t_std

        def to_raw(arr: np.ndarray) -> np.ndarray:
            return pt.inverse(np.asarray(arr, dtype=np.float64) * t_std + t_mean)
    else:
        vst_mode = "identity"
        y_train_t = np.asarray(train.target, dtype=np.float64)
        y_cal_t = np.asarray(calibration.target, dtype=np.float64)

        def to_raw(arr: np.ndarray) -> np.ndarray:
            return invert_target_values(arr, train.metadata, dtype=np.float64)

    horizon_count = train.actual.shape[1]
    selected_alphas: list[float] = []
    selection_losses: list[float] = []
    feature_counts: list[int] = []
    pred_eval_t = np.zeros((len(evaluation), horizon_count), dtype=np.float64)
    pred_cal_t = np.zeros((len(calibration), horizon_count), dtype=np.float64)

    for h in range(horizon_count):
        x_tr_raw = build_lear_horizon_features(train, h, include_daily_stats=include_daily_stats)
        x_sel_raw = build_lear_horizon_features(selection, h, include_daily_stats=include_daily_stats)
        x_cal_raw = build_lear_horizon_features(calibration, h, include_daily_stats=include_daily_stats)
        x_ev_raw = build_lear_horizon_features(evaluation, h, include_daily_stats=include_daily_stats)
        f_mean, f_std = _safe_zscore_fit(x_tr_raw)
        x_tr = np.asfortranarray(_safe_zscore_apply(x_tr_raw, f_mean, f_std))
        x_sel = _safe_zscore_apply(x_sel_raw, f_mean, f_std)
        x_cal = _safe_zscore_apply(x_cal_raw, f_mean, f_std)
        x_ev = _safe_zscore_apply(x_ev_raw, f_mean, f_std)
        feature_counts.append(int(x_tr.shape[1]))

        best_score = np.inf
        best_model = None
        best_alpha = float(alphas[0])
        model = Lasso(alpha=float(alphas[0]), max_iter=max_iter, tol=tol, warm_start=True, copy_X=True)
        for alpha in alphas:
            model.set_params(alpha=float(alpha))
            model.fit(x_tr, y_train_t[:, h])
            sel_pred_raw = to_raw(model.predict(x_sel))
            score = float(np.mean(np.abs(sel_pred_raw - selection.actual[:, h])))
            if score < best_score:
                best_score = score
                best_alpha = float(alpha)
                # Refit fresh copy at chosen alpha or clone coefficients cleanly
                best_model = (model.coef_.copy(), float(model.intercept_))

        coef, intercept = best_model
        pred_cal_t[:, h] = x_cal @ coef + intercept
        pred_eval_t[:, h] = x_ev @ coef + intercept
        selected_alphas.append(best_alpha)
        selection_losses.append(best_score)
        artifacts.progress("fit_lear_horizon", horizon=h, horizon_count=horizon_count,
                           selected_alpha=best_alpha, selection_mae=best_score)

    point = to_raw(pred_eval_t)
    cal_point = to_raw(pred_cal_t)
    if task == "quantile":
        if calibration_mode == "raw_cp":
            quantiles = absolute_residual_cp(point, cal_point, calibration.actual, q)
        elif calibration_mode == "asinh_signed_cp":
            q_t = _signed_residual_cp(pred_eval_t, pred_cal_t, y_cal_t, q)
            quantiles = to_raw(q_t)
        else:
            q_t = absolute_residual_cp(pred_eval_t, pred_cal_t, y_cal_t, q)
            quantiles = to_raw(q_t)
    else:
        quantiles = None

    artifacts.save(
        "lear_calibration.npz",
        dict(
            pred_cal_t=pred_cal_t,
            y_cal_t=y_cal_t,
            cal_point_raw=cal_point,
            origin_unix=calibration.origin_unix,
            target_time_unix=calibration.target_time_unix,
        ),
        "numpy",
    )
    metadata.update(
        selected_alphas=selected_alphas,
        selection_mae_per_horizon=selection_losses,
        feature_count_per_horizon=feature_counts,
        seed_effect="none_deterministic_coordinate_descent",
        point_definition="lear_center_before_asinh_cp" if calibration_mode != "raw_cp" else "lear_center_equals_cp_q50",
        paper_lear_recipe=False,
        lear_adaptation="rolling_24h_asinh_per_horizon_lasso_cp",
        recalibration="static_split_no_rolling_recalibration",
        ensemble="single_window_no_multi_window_ensemble",
        vst_mode=vst_mode,
        calibration_mode=calibration_mode,
        calibration_count=len(cal_point),
        calibration_last_target=int(np.max(calibration.target_time_unix)),
    )
    artifacts.finish(metadata, train, selection, calibration)
    return BaselinePrediction(point, quantiles, metadata)
