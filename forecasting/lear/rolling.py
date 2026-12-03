"""Rolling-recalibrated LEAR+CP baseline (Lago et al., 2021 adaptation).

Unlike the static 2015-2021 fit in ``forecasting.lear.model``, rolling LEAR:
1. Refits L1 per-horizon models periodically (default every 7 days; configurable to 1 day)
   using only strictly causal trailing windows (e.g. dual [84, 365] days or single 1095 days).
2. Re-fits the asinh location/scale (median & MAD) inside EVERY rolling window and
   maps both price-history lags and predispatch price covariates into that rolling
   window's asinh space before Lasso fitting.
3. Calibrates conformal prediction intervals on a rolling window of trailing
   out-of-sample rolling residuals (default 56 days), strictly ending before each block.

Methodological disclosure: rolling recalibration uses post-2021 realized prices up to
t - 1h for scheduled refits; static baselines fitted once on 2015-2021 do not. Any
comparison against static baselines must state this recalibration asymmetry explicitly.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ..aligned_inputs import AlignedSplit, INPUT_KEYS, build_aligned_splits, invert_target_values
from ..aligned_scoring import QUANTILE_LEVELS, make_prediction_artifact, score_predictions
from ..common.calibration import absolute_residual_cp
from ..datasets import PriceTransform, _fit_price_transform
from .model import DEFAULT_ALPHA_GRID, _safe_zscore_apply, _safe_zscore_fit, build_lear_horizon_features

DAY_SECONDS = 86400
WINDOW_PRESETS: dict[str, tuple[int, ...]] = {
    "dual_84_365": (84, 365),
    "single_3y": (1095,),
    "lago_4w": (56, 84, 1092, 1456),
}


@dataclass
class CombinedTimeline:
    """Chronologically concatenated aligned splits for causal rolling refits."""

    inputs: dict[str, np.ndarray]
    actual: np.ndarray
    origin_unix: np.ndarray
    target_time_unix: np.ndarray
    raw_history_price: np.ndarray
    predispatch_rrp_index: int | None = None
    raw_predispatch_rrp: np.ndarray | None = None


def combine_splits_chronologically(splits: Sequence[AlignedSplit]) -> CombinedTimeline:
    if not splits:
        raise ValueError("At least one AlignedSplit is required")
    inputs = {
        key: np.concatenate([np.asarray(s.inputs[key], dtype=np.float32) for s in splits], axis=0)
        for key in INPUT_KEYS
    }
    actual = np.concatenate([np.asarray(s.actual, dtype=np.float64) for s in splits], axis=0)
    origin_unix = np.concatenate([np.asarray(s.origin_unix, dtype=np.int64) for s in splits], axis=0)
    target_time_unix = np.concatenate([np.asarray(s.target_time_unix, dtype=np.int64) for s in splits], axis=0)
    if not np.all(np.diff(origin_unix) > 0):
        raise ValueError("Combined splits must have strictly increasing origin_unix")

    raw_hist_parts = [invert_target_values(s.inputs["history_values"][..., 0], s.metadata, dtype=np.float64) for s in splits]
    raw_history_price = np.concatenate(raw_hist_parts, axis=0)

    pd_idx: int | None = None
    raw_pd_rrp: np.ndarray | None = None
    first_ds = getattr(splits[0], "dataset", None)
    if first_ds is not None and "predispatch_rrp" in getattr(first_ds, "future_exogenous_feature_names", ()):
        pd_idx = list(first_ds.future_exogenous_feature_names).index("predispatch_rrp")
        stdzr = getattr(first_ds, "future_exogenous_full_standardizer", None)
        if stdzr is None:
            stdzr = getattr(first_ds, "future_exogenous_standardizer", None)
        if stdzr is not None:
            if pd_idx >= len(stdzr.mean) or pd_idx >= len(stdzr.std):
                raise ValueError(
                    f"future_exogenous standardizer length ({len(stdzr.mean)}) does not cover "
                    f"predispatch_rrp column index {pd_idx}; expected full concatenated standardizer."
                )
            raw_pd_std = inputs["future_exogenous"][..., pd_idx].astype(np.float64) * float(stdzr.std[pd_idx]) + float(stdzr.mean[pd_idx])
            # In identity splits raw_pd_std is already raw AUD/MWh; in asinh splits invert the split's PriceTransform.
            if splits[0].metadata.get("price_transform", "identity") == "asinh":
                loc = float(splits[0].metadata.get("price_transform_location", 0.0))
                scale = float(splits[0].metadata.get("price_transform_scale", 1.0))
                raw_pd_rrp = np.sinh(raw_pd_std) * scale + loc
            else:
                raw_pd_rrp = raw_pd_std

    return CombinedTimeline(
        inputs=inputs,
        actual=actual,
        origin_unix=origin_unix,
        target_time_unix=target_time_unix,
        raw_history_price=raw_history_price,
        predispatch_rrp_index=pd_idx,
        raw_predispatch_rrp=raw_pd_rrp,
    )


class _TimelineView:
    """Lightweight view compatible with ``build_lear_horizon_features``."""

    def __init__(self, inputs: dict[str, np.ndarray]):
        self.inputs = inputs


def _transform_inputs_for_window(
    timeline: CombinedTimeline,
    indices: np.ndarray,
    pt: PriceTransform,
    hist_mean: float,
    hist_std: float,
    pd_mean: float,
    pd_std: float,
) -> _TimelineView:
    sliced = {key: timeline.inputs[key][indices].copy() for key in INPUT_KEYS}
    hist_a = (pt.forward(timeline.raw_history_price[indices]) - hist_mean) / hist_std
    sliced["history_values"][..., 0] = hist_a.astype(np.float32)
    if timeline.predispatch_rrp_index is not None and timeline.raw_predispatch_rrp is not None:
        pd_a = (pt.forward(timeline.raw_predispatch_rrp[indices]) - pd_mean) / pd_std
        sliced["future_exogenous"][..., timeline.predispatch_rrp_index] = pd_a.astype(np.float32)
    return _TimelineView(sliced)


def _fit_window_point_block_clean(
    timeline: CombinedTimeline,
    train_idx: np.ndarray,
    eval_idx: np.ndarray,
    *,
    alphas: np.ndarray,
    max_iter: int,
    tol: float,
    include_daily_stats: bool,
) -> tuple[np.ndarray, PriceTransform, float, float]:
    """Fit one rolling window with per-horizon alpha selection and full-window refit."""
    import warnings

    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import Lasso

    raw_y_tr = timeline.actual[train_idx]
    pt = _fit_price_transform("asinh", raw_y_tr.ravel())

    y_asinh = pt.forward(raw_y_tr)
    y_mean = float(y_asinh.mean())
    y_std = float(y_asinh.std())
    if not np.isfinite(y_std) or y_std <= 1e-8:
        y_std = 1.0

    hist_a = pt.forward(timeline.raw_history_price[train_idx])
    h_mean = float(hist_a.mean())
    h_std = float(hist_a.std())
    if not np.isfinite(h_std) or h_std <= 1e-8:
        h_std = 1.0

    if timeline.predispatch_rrp_index is not None and timeline.raw_predispatch_rrp is not None:
        pd_a = pt.forward(timeline.raw_predispatch_rrp[train_idx])
        p_mean = float(pd_a.mean())
        p_std = float(pd_a.std())
        if not np.isfinite(p_std) or p_std <= 1e-8:
            p_std = 1.0
    else:
        p_mean, p_std = 0.0, 1.0

    n_tr = len(train_idx)
    cut = max(1, int(n_tr * 0.8))
    max_t_plus = int(np.max(timeline.target_time_unix[train_idx[:cut]])) + 3600
    later = np.flatnonzero(timeline.origin_unix[train_idx] >= max_t_plus)
    later = later[later >= cut]
    has_internal_val = len(later) >= 8 and cut >= 16
    if has_internal_val:
        fit_sub = train_idx[:cut]
        val_sub = train_idx[int(later[0]) :]
    else:
        fit_sub = train_idx
        val_sub = train_idx

    fit_view = _transform_inputs_for_window(timeline, fit_sub, pt, h_mean, h_std, p_mean, p_std)
    val_view = _transform_inputs_for_window(timeline, val_sub, pt, h_mean, h_std, p_mean, p_std)
    full_view = _transform_inputs_for_window(timeline, train_idx, pt, h_mean, h_std, p_mean, p_std) if has_internal_val else fit_view
    ev_view = _transform_inputs_for_window(timeline, eval_idx, pt, h_mean, h_std, p_mean, p_std)

    y_fit_a = (pt.forward(timeline.actual[fit_sub]) - y_mean) / y_std
    y_full_a = (y_asinh - y_mean) / y_std
    y_val_raw = timeline.actual[val_sub]

    horizon_count = timeline.actual.shape[1]
    pred_eval_raw = np.zeros((len(eval_idx), horizon_count), dtype=np.float64)
    alphas_desc = np.sort(np.asarray(alphas, dtype=np.float64))[::-1]

    for h in range(horizon_count):
        x_f_raw = build_lear_horizon_features(fit_view, h, include_daily_stats=include_daily_stats)
        x_v_raw = build_lear_horizon_features(val_view, h, include_daily_stats=include_daily_stats)
        x_e_raw = build_lear_horizon_features(ev_view, h, include_daily_stats=include_daily_stats)
        f_mean, f_std = _safe_zscore_fit(x_f_raw)
        x_f = np.asfortranarray(_safe_zscore_apply(x_f_raw, f_mean, f_std))
        x_v = _safe_zscore_apply(x_v_raw, f_mean, f_std)

        best_score = np.inf
        best_alpha = float(alphas_desc[0])
        best_coef = None
        best_intercept = 0.0
        model = Lasso(alpha=float(alphas_desc[0]), max_iter=max_iter, tol=tol, warm_start=True, copy_X=True)
        for alpha in alphas_desc:
            model.set_params(alpha=float(alpha))
            model.fit(x_f, y_fit_a[:, h])
            val_pred_t = model.predict(x_v) * y_std + y_mean
            val_pred_raw = pt.inverse(np.clip(val_pred_t, -12.0, 12.0))
            score = float(np.mean(np.abs(val_pred_raw - y_val_raw[:, h])))
            if score < best_score:
                best_score = score
                best_alpha = float(alpha)
                best_coef = model.coef_.copy()
                best_intercept = float(model.intercept_)

        if has_internal_val:
            x_all_raw = build_lear_horizon_features(full_view, h, include_daily_stats=include_daily_stats)
            all_mean, all_std = _safe_zscore_fit(x_all_raw)
            x_all = np.asfortranarray(_safe_zscore_apply(x_all_raw, all_mean, all_std))
            x_e = _safe_zscore_apply(x_e_raw, all_mean, all_std)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                final_model = Lasso(alpha=best_alpha, max_iter=max_iter, tol=tol, copy_X=True).fit(x_all, y_full_a[:, h])
            for warning in caught:
                # The refit that produces the forecast must converge; make any miss visible in the log.
                print(f"[rolling_lear] final refit NOT converged: horizon={h} alpha={best_alpha:g} {warning.message}", flush=True)
            coef, intercept = final_model.coef_, float(final_model.intercept_)
        else:
            x_e = _safe_zscore_apply(x_e_raw, f_mean, f_std)
            coef, intercept = best_coef, best_intercept

        pred_t = (x_e @ coef + intercept) * y_std + y_mean
        pred_eval_raw[:, h] = pt.inverse(np.clip(pred_t, -12.0, 12.0))

    return pred_eval_raw, pt, y_mean, y_std


def run_rolling_lear(
    timeline: CombinedTimeline,
    eval_start_unix: int,
    eval_end_unix: int,
    *,
    window_preset: str = "dual_84_365",
    window_days: Sequence[int] | None = None,
    refit_days: int = 7,
    cp_window_days: int = 56,
    alphas: Sequence[float] = DEFAULT_ALPHA_GRID,
    max_iter: int = 5000,
    tol: float = 1e-4,
    include_daily_stats: bool = True,
    quantile_levels: Sequence[float] = QUANTILE_LEVELS,
) -> dict[str, Any]:
    """Run causal rolling-recalibrated LEAR + rolling asinh CP over [eval_start_unix, eval_end_unix)."""
    if window_days is None:
        if window_preset not in WINDOW_PRESETS:
            raise ValueError(f"Unknown window_preset: {window_preset}")
        windows = WINDOW_PRESETS[window_preset]
    else:
        windows = tuple(int(w) for w in window_days)
    if not windows or any(w < 1 for w in windows):
        raise ValueError("Rolling window lengths must be positive")
    if refit_days < 1 or cp_window_days < 1:
        raise ValueError("refit_days and cp_window_days must be positive")

    eval_mask = (timeline.origin_unix >= eval_start_unix) & (timeline.origin_unix < eval_end_unix)
    eval_indices = np.flatnonzero(eval_mask)
    if not len(eval_indices):
        raise ValueError("No origins fall inside the requested evaluation range")

    warmup_start_unix = int(eval_start_unix) - int(cp_window_days) * DAY_SECONDS
    sim_mask = (timeline.origin_unix >= warmup_start_unix) & (timeline.origin_unix < eval_end_unix)
    sim_indices = np.flatnonzero(sim_mask)
    sim_origins = timeline.origin_unix[sim_indices]
    step = int(refit_days) * DAY_SECONDS
    total_blocks = (int(eval_end_unix) - int(sim_origins[0]) + step - 1) // step
    blocks_done = 0

    q = np.asarray(quantile_levels, dtype=np.float64)
    horizon_count = timeline.actual.shape[1]
    block_step = int(refit_days) * DAY_SECONDS
    alpha_arr = np.asarray(alphas, dtype=np.float64)

    oos_origins: list[np.ndarray] = []
    oos_target_end: list[np.ndarray] = []
    oos_point_raw: list[np.ndarray] = []
    oos_actual_raw: list[np.ndarray] = []

    eval_point_chunks: list[np.ndarray] = []
    eval_quantiles_chunks: list[np.ndarray] = []
    eval_idx_chunks: list[np.ndarray] = []
    block_records: list[dict[str, Any]] = []

    started = time.monotonic()
    cursor = int(sim_origins[0])
    while cursor < int(eval_end_unix):
        block_started = time.monotonic()
        block_end = min(cursor + block_step, int(eval_end_unix))
        block_mask = (timeline.origin_unix >= cursor) & (timeline.origin_unix < block_end)
        block_idx = np.flatnonzero(block_mask)
        if not len(block_idx):
            blocks_done += 1
            cursor = block_end
            continue

        # Causal cutoff: all labels must have realized strictly before this block's earliest origin.
        earliest_origin = int(timeline.origin_unix[block_idx[0]])
        causal_eligible = timeline.target_time_unix[:, -1] <= (earliest_origin - 3600)

        window_preds: list[np.ndarray] = []
        window_pts: list[tuple[int, PriceTransform]] = []
        for w_days in windows:
            win_start = earliest_origin - int(w_days) * DAY_SECONDS
            tr_idx = np.flatnonzero(causal_eligible & (timeline.origin_unix >= win_start))
            if len(tr_idx) < 12:
                # Fallback to all causal history if trailing window is shorter than minimum samples
                tr_idx = np.flatnonzero(causal_eligible)
            if len(tr_idx) < 8:
                raise ValueError(f"Insufficient causal training rows ({len(tr_idx)}) before origin {earliest_origin}")
            pred_w, pt_w, _, _ = _fit_window_point_block_clean(
                timeline, tr_idx, block_idx,
                alphas=alpha_arr, max_iter=max_iter, tol=tol,
                include_daily_stats=include_daily_stats,
            )
            window_preds.append(pred_w)
            window_pts.append((int(w_days), pt_w))
        # Use the shortest (most recent) window's PriceTransform to anchor rolling CP scale.
        _, cp_anchor_pt = min(window_pts, key=lambda item: item[0])

        block_point = np.mean(np.stack(window_preds, axis=0), axis=0)
        block_actual = timeline.actual[block_idx]

        # Calibrate quantiles for origins inside [eval_start_unix, eval_end_unix) using trailing OOS residuals.
        in_eval = timeline.origin_unix[block_idx] >= int(eval_start_unix)
        if np.any(in_eval):
            eval_sub = block_idx[in_eval]
            eval_sub_pt = block_point[in_eval]
            if oos_point_raw:
                all_oos_end = np.concatenate(oos_target_end)
                all_oos_orig = np.concatenate(oos_origins)
                all_oos_pred = np.concatenate(oos_point_raw, axis=0)
                all_oos_act = np.concatenate(oos_actual_raw, axis=0)
                cp_start = earliest_origin - int(cp_window_days) * DAY_SECONDS
                cal_mask = (all_oos_end <= earliest_origin - 3600) & (all_oos_orig >= cp_start)
                if np.count_nonzero(cal_mask) >= 12:
                    cal_pred_raw = all_oos_pred[cal_mask]
                    cal_act_raw = all_oos_act[cal_mask]
                    cp_pt = cp_anchor_pt
                    q_asinh = absolute_residual_cp(
                        cp_pt.forward(eval_sub_pt),
                        cp_pt.forward(cal_pred_raw),
                        cp_pt.forward(cal_act_raw),
                        q,
                    )
                    eval_sub_q = cp_pt.inverse(np.clip(q_asinh, -12.0, 12.0))
                else:
                    eval_sub_q = np.repeat(eval_sub_pt[..., None], len(q), axis=-1)
            else:
                eval_sub_q = np.repeat(eval_sub_pt[..., None], len(q), axis=-1)

            eval_idx_chunks.append(eval_sub)
            eval_point_chunks.append(eval_sub_pt)
            eval_quantiles_chunks.append(eval_sub_q)
            block_records.append({
                "block_start_unix": cursor,
                "block_end_unix": block_end,
                "eval_origins": int(len(eval_sub)),
                "pt_location": float(cp_anchor_pt.location),
                "pt_scale": float(cp_anchor_pt.scale),
                "window_transforms": [
                    {"window_days": w, "location": float(pt.location), "scale": float(pt.scale)}
                    for w, pt in window_pts
                ],
            })

        oos_origins.append(timeline.origin_unix[block_idx])
        oos_target_end.append(timeline.target_time_unix[block_idx, -1])
        oos_point_raw.append(block_point)
        oos_actual_raw.append(block_actual)
        blocks_done += 1
        # Progress line for long rolling runs: block position and timing only.
        print(
            f"[rolling_lear] block {blocks_done}/{total_blocks} up to "
            f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(int(block_end)))} "
            f"eval_origins={int(np.count_nonzero(in_eval))} in {time.monotonic() - block_started:.0f}s",
            flush=True,
        )
        cursor = block_end

    order_idx = np.concatenate(eval_idx_chunks)
    if not np.array_equal(order_idx, eval_indices):
        raise RuntimeError("Rolling evaluation indices do not match expected evaluation split exactly")
    point = np.concatenate(eval_point_chunks, axis=0)
    quantiles = np.concatenate(eval_quantiles_chunks, axis=0)
    actual = timeline.actual[eval_indices]
    origins = timeline.origin_unix[eval_indices]
    target_times = timeline.target_time_unix[eval_indices]

    artifact = make_prediction_artifact(
        actual=actual,
        origin_unix=origins,
        target_time_unix=target_times,
        quantiles=np.sort(quantiles, axis=-1),
        point=point,
        quantile_levels=tuple(float(x) for x in q),
        metadata={
            "model": "rolling_lear_cp",
            "protocol_id": "rolling-lear-v1",
            "split": "dev_rolling_eval",
            "region": "unknown",
            "seed": 2026,
            "source": "rolling_lear_cp",
            "input_hash": "rolling_timeline",
            "sample_hash": "rolling_timeline",
            "preprocessing_hash": "rolling_per_window_asinh",
            "prediction_space": "raw_rrp",
            "output_type": "quantile",
        },
    )
    scores = score_predictions(artifact)
    return {
        "point": point,
        "quantiles": quantiles,
        "actual": actual,
        "origin_unix": origins,
        "target_time_unix": target_times,
        "metrics": {
            "qs": float(scores["quantile_score_proxy"]),
            "mae": float(scores["mae"]),
            "rmse_pooled": float(scores["rmse_pooled"]),
            "coverage_80": float(scores["coverage_80"]),
            "coverage_90": float(scores["coverage_90"]),
        },
        "metadata": {
            "model": "rolling_lear_cp",
            "window_preset": window_preset if window_days is None else "custom",
            "window_days": list(windows),
            "refit_days": int(refit_days),
            "cp_window_days": int(cp_window_days),
            "recalibration": "rolling_periodic_refit_and_rolling_cp",
            "asinh_refit": "per_rolling_window_median_mad",
            "asymmetry_vs_static_baselines": (
                "Rolling LEAR refits parameters, asinh location/scale, and CP residual widths "
                "periodically over time; static baselines are fitted once on 2015-2021."
            ),
            "blocks_evaluated": len(block_records),
            "seconds": time.monotonic() - started,
        },
        "blocks": block_records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--region", required=True, choices=("NSW1", "QLD1", "TAS1"))
    parser.add_argument("--eval-split", default="calibration", choices=("selection", "calibration"))
    parser.add_argument("--window-preset", default="dual_84_365", choices=tuple(WINDOW_PRESETS))
    parser.add_argument("--refit-days", type=int, default=7)
    parser.add_argument("--cp-window-days", type=int, default=56)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    splits = build_aligned_splits(
        args.config,
        args.region,
        split_names=("train", "selection", "calibration"),
        end_exclusive=None,
    )
    timeline = combine_splits_chronologically([splits["train"], splits["selection"], splits["calibration"]])
    ev_split = splits[args.eval_split]
    eval_start = int(ev_split.origin_unix[0])
    eval_end = int(ev_split.origin_unix[-1]) + 1
    res = run_rolling_lear(
        timeline, eval_start, eval_end,
        window_preset=args.window_preset, refit_days=args.refit_days,
        cp_window_days=args.cp_window_days,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output / f"{args.eval_split}.npz",
        point=res["point"], quantiles=res["quantiles"], actual=res["actual"],
        origin_unix=res["origin_unix"], target_time_unix=res["target_time_unix"],
    )
    (args.output / f"{args.eval_split}_metrics.json").write_text(
        json.dumps({"metrics": res["metrics"], "metadata": res["metadata"]}, indent=2) + "\n"
    )
    print(f"[rolling_lear] {args.region}/{args.eval_split} metrics={res['metrics']}", flush=True)


if __name__ == "__main__":
    main()
