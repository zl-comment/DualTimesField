"""Route 2: Causal asymmetric location-scale online conformal calibrators (LS-CQR & LS-ACI).

All methods enforce strict 24-hour full-window causal maturity: at forecast origin t,
historical origin j is observable iff origin_unix[j] + 24 * 3600 <= origin_unix[t].
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

DAY_SECONDS = 86400
MATURITY_LAG_SECONDS = 24 * 3600
QUANTILE_LEVELS = (0.05, 0.10, 0.50, 0.90, 0.95)


def assert_no_test_split_path(path: str | Path) -> None:
    """Guard preventing accidental loading/scoring of held-out 2023-2024 test files."""
    s = str(path)
    norm = s.replace("\\", "/")
    if "fair_hpo_v3_test" in norm or "/test/" in norm or norm.endswith("/test") or "/test." in norm:
        raise RuntimeError(f"Refusing to touch test-split path during pre-2023 development: {s}")


def _validate_inputs(
    base_quantiles: np.ndarray,
    actual: np.ndarray,
    origin_unix: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    q = np.sort(np.asarray(base_quantiles, dtype=np.float64), axis=-1)
    y = np.asarray(actual, dtype=np.float64)
    orig = np.asarray(origin_unix, dtype=np.int64)
    if q.ndim != 3 or q.shape[-1] != 5:
        raise ValueError(f"Expected quantiles shape [N, H, 5], got {q.shape}")
    if y.shape != q.shape[:2]:
        raise ValueError(f"Expected actual shape {q.shape[:2]}, got {y.shape}")
    if orig.shape != (q.shape[0],):
        raise ValueError(f"Expected origin_unix shape ({q.shape[0]},), got {orig.shape}")
    if len(orig) > 1 and not np.all(np.diff(orig) > 0):
        raise ValueError("origin_unix must be strictly increasing")
    return q, y, orig


def _project_monotonic_from_median(quantiles: np.ndarray) -> np.ndarray:
    """Enforce q05 <= q10 <= q50 <= q90 <= q95 outward from q50 without mutating q50."""
    out = quantiles.copy()
    out[..., 1] = np.minimum(out[..., 1], out[..., 2])
    out[..., 0] = np.minimum(out[..., 0], out[..., 1])
    out[..., 3] = np.maximum(out[..., 3], out[..., 2])
    out[..., 4] = np.maximum(out[..., 4], out[..., 3])
    return out


def _rolling_location_shift(
    q_median: np.ndarray,
    actual: np.ndarray,
    origin_unix: np.ndarray,
    *,
    window_days: int,
    beta_loc: float,
    clip_loc: float,
) -> np.ndarray:
    """Per-lead causal median residual shift over (t - window_days*86400, t - 24h]."""
    n, h = q_median.shape
    shift = np.zeros((n, h), dtype=np.float64)
    if beta_loc == 0.0 or clip_loc <= 0.0:
        return shift

    resid = actual - q_median
    win_sec = int(window_days) * DAY_SECONDS
    left_arr = np.searchsorted(origin_unix, origin_unix - win_sec, side="right")
    right_arr = np.searchsorted(origin_unix, origin_unix - MATURITY_LAG_SECONDS, side="right")

    for t in range(n):
        l_idx = int(left_arr[t])
        r_idx = min(int(right_arr[t]), t)
        if r_idx > l_idx:
            med = np.median(resid[l_idx:r_idx], axis=0)
            shift[t] = float(beta_loc) * np.clip(med, -float(clip_loc), float(clip_loc))
    return shift


def calibrate_trajectory_identity(
    base_quantiles: np.ndarray,
    actual: np.ndarray,
    origin_unix: np.ndarray,
) -> np.ndarray:
    q, _, _ = _validate_inputs(base_quantiles, actual, origin_unix)
    return q.copy()


def calibrate_trajectory_r28(
    base_quantiles: np.ndarray,
    actual: np.ndarray,
    origin_unix: np.ndarray,
    *,
    window_days: int = 28,
    beta: float = 1.0,
    clip_val: float = 30.0,
) -> np.ndarray:
    """Exact reproduction of mature_residual_controls R28 location-only median shift."""
    q, y, orig = _validate_inputs(base_quantiles, actual, origin_unix)
    shift = _rolling_location_shift(
        q[..., 2], y, orig,
        window_days=window_days, beta_loc=beta, clip_loc=clip_val,
    )
    return q + shift[..., None]


def calibrate_trajectory_ls_cqr(
    base_quantiles: np.ndarray,
    actual: np.ndarray,
    origin_unix: np.ndarray,
    *,
    w_loc: int = 28,
    beta_loc: float = 1.0,
    c_loc: float = 40.0,
    w_scale: int = 56,
    lambda_scale: float = 0.65,
    s_min: float = 2.0,
    kappa_bounds: tuple[float, float] = (0.65, 2.2),
    scale_stride_hours: int = 6,
    min_scale_origins: int = 48,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Asymmetric Location-Scale Rolling Conformal Calibration (LS-CQR)."""
    q, y, orig = _validate_inputs(base_quantiles, actual, origin_unix)
    n, h, _ = q.shape
    k_min, k_max = float(kappa_bounds[0]), float(kappa_bounds[1])

    shift = _rolling_location_shift(
        q[..., 2], y, orig,
        window_days=w_loc, beta_loc=beta_loc, clip_loc=c_loc,
    )
    m_tilde = q[..., 2] + shift
    s_neg = np.maximum(q[..., 2:3] - q[..., :2], float(s_min))  # [N, H, 2] for q05, q10
    s_pos = np.maximum(q[..., 3:] - q[..., 2:3], float(s_min))  # [N, H, 2] for q90, q95

    kappa_neg = np.ones((n, 2), dtype=np.float64)
    kappa_pos = np.ones((n, 2), dtype=np.float64)

    if lambda_scale != 0.0:
        r_neg = (m_tilde[..., None] - y[..., None]) / s_neg
        r_pos = (y[..., None] - m_tilde[..., None]) / s_pos
        scale_sec = int(w_scale) * DAY_SECONDS
        left_arr = np.searchsorted(orig, orig - scale_sec, side="right")
        right_arr = np.searchsorted(orig, orig - MATURITY_LAG_SECONDS, side="right")
        stride_sec = max(1, int(scale_stride_hours)) * 3600

        last_refresh_unix = -10**18
        cur_k_neg = np.ones(2, dtype=np.float64)
        cur_k_pos = np.ones(2, dtype=np.float64)

        for t in range(n):
            if orig[t] - last_refresh_unix >= stride_sec:
                l_idx = int(left_arr[t])
                r_idx = min(int(right_arr[t]), t)
                if r_idx - l_idx >= int(min_scale_origins):
                    q_neg_raw = np.array([
                        float(np.quantile(r_neg[l_idx:r_idx, :, 0], 0.95)),
                        float(np.quantile(r_neg[l_idx:r_idx, :, 1], 0.90)),
                    ])
                    q_pos_raw = np.array([
                        float(np.quantile(r_pos[l_idx:r_idx, :, 0], 0.90)),
                        float(np.quantile(r_pos[l_idx:r_idx, :, 1], 0.95)),
                    ])
                    cur_k_neg = np.clip(1.0 + float(lambda_scale) * (q_neg_raw - 1.0), k_min, k_max)
                    cur_k_pos = np.clip(1.0 + float(lambda_scale) * (q_pos_raw - 1.0), k_min, k_max)
                else:
                    cur_k_neg = np.ones(2, dtype=np.float64)
                    cur_k_pos = np.ones(2, dtype=np.float64)
                last_refresh_unix = int(orig[t])
            kappa_neg[t] = cur_k_neg
            kappa_pos[t] = cur_k_pos

    out = np.empty_like(q)
    out[..., 2] = m_tilde
    out[..., :2] = m_tilde[..., None] - kappa_neg[:, None, :] * s_neg
    out[..., 3:] = m_tilde[..., None] + kappa_pos[:, None, :] * s_pos
    out = _project_monotonic_from_median(out)
    return out, {"kappa_neg": kappa_neg, "kappa_pos": kappa_pos, "loc_shift": shift}


def calibrate_trajectory_ls_aci(
    base_quantiles: np.ndarray,
    actual: np.ndarray,
    origin_unix: np.ndarray,
    *,
    w_loc: int = 28,
    beta_loc: float = 1.0,
    c_loc: float = 40.0,
    eta: float = 0.06,
    rho: float = 0.001,
    s_min: float = 2.0,
    kappa_bounds: tuple[float, float] = (0.65, 2.2),
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Asymmetric Location + Online ACI Scale Feedback (LS-ACI)."""
    q, y, orig = _validate_inputs(base_quantiles, actual, origin_unix)
    n, h, _ = q.shape
    k_min, k_max = float(kappa_bounds[0]), float(kappa_bounds[1])
    log_min, log_max = math.log(k_min), math.log(k_max)

    shift = _rolling_location_shift(
        q[..., 2], y, orig,
        window_days=w_loc, beta_loc=beta_loc, clip_loc=c_loc,
    )
    m_tilde = q[..., 2] + shift
    s_neg = np.maximum(q[..., 2:3] - q[..., :2], float(s_min))
    s_pos = np.maximum(q[..., 3:] - q[..., 2:3], float(s_min))

    out = np.empty_like(q)
    out[..., 2] = m_tilde

    if eta == 0.0:
        out[..., :2] = m_tilde[..., None] - s_neg
        out[..., 3:] = m_tilde[..., None] + s_pos
        out = _project_monotonic_from_median(out)
        ones = np.ones((n, 2), dtype=np.float64)
        return out, {"kappa_neg": ones, "kappa_pos": ones.copy(), "loc_shift": shift}

    ell_neg = np.zeros(2, dtype=np.float64)
    ell_pos = np.zeros(2, dtype=np.float64)
    alpha_neg = np.array([0.05, 0.10], dtype=np.float64)
    alpha_pos = np.array([0.10, 0.05], dtype=np.float64)
    kappa_neg_hist = np.ones((n, 2), dtype=np.float64)
    kappa_pos_hist = np.ones((n, 2), dtype=np.float64)

    j_ptr = 0
    keep = 1.0 - float(rho)
    lr = float(eta)
    for t in range(n):
        cutoff = int(orig[t]) - MATURITY_LAG_SECONDS
        while j_ptr < t and int(orig[j_ptr]) <= cutoff:
            u_neg = np.mean(y[j_ptr, :, None] < out[j_ptr, :, :2], axis=0)
            u_pos = np.mean(y[j_ptr, :, None] > out[j_ptr, :, 3:], axis=0)
            ell_neg = np.clip(keep * ell_neg + lr * (u_neg - alpha_neg), log_min, log_max)
            ell_pos = np.clip(keep * ell_pos + lr * (u_pos - alpha_pos), log_min, log_max)
            j_ptr += 1

        kn = np.exp(ell_neg)
        kp = np.exp(ell_pos)
        kappa_neg_hist[t] = kn
        kappa_pos_hist[t] = kp
        row_q = np.empty((h, 5), dtype=np.float64)
        row_q[:, 2] = m_tilde[t]
        row_q[:, :2] = m_tilde[t, :, None] - kn[None, :] * s_neg[t]
        row_q[:, 3:] = m_tilde[t, :, None] + kp[None, :] * s_pos[t]
        out[t] = _project_monotonic_from_median(row_q)

    return out, {"kappa_neg": kappa_neg_hist, "kappa_pos": kappa_pos_hist, "loc_shift": shift}


def paired_block_bootstrap_ci(
    cand_losses: Mapping[str, np.ndarray],
    ref_losses: Mapping[str, np.ndarray],
    origin_unix: Mapping[str, np.ndarray] | np.ndarray,
    *,
    regions: Sequence[str] = ("NSW1", "QLD1", "TAS1"),
    block_days: int = 7,
    n_boot: int = 2000,
    seed: int = 2026,
) -> dict[str, float]:
    """Calendar-synchronized paired block bootstrap 95% CI on macro loss difference (cand - ref)."""
    block_sec = int(block_days) * DAY_SECONDS
    orig_map = (
        {r: np.asarray(origin_unix, dtype=np.int64) for r in regions}
        if isinstance(origin_unix, np.ndarray)
        else {r: np.asarray(origin_unix[r], dtype=np.int64) for r in regions}
    )
    t0 = min(int(orig_map[r][0]) for r in regions)
    block_ids_all = sorted({int((int(orig_map[r][i]) - t0) // block_sec) for r in regions for i in range(len(orig_map[r]))})
    id_to_pos = {bid: idx for idx, bid in enumerate(block_ids_all)}
    n_blocks = len(block_ids_all)

    reg_diff_sums = np.zeros((len(regions), n_blocks), dtype=np.float64)
    reg_counts = np.zeros((len(regions), n_blocks), dtype=np.float64)
    for r_idx, r in enumerate(regions):
        diff = np.asarray(cand_losses[r], dtype=np.float64) - np.asarray(ref_losses[r], dtype=np.float64)
        bids = (orig_map[r] - t0) // block_sec
        pos = np.array([id_to_pos[int(b)] for b in bids], dtype=np.int64)
        np.add.at(reg_diff_sums[r_idx], pos, diff)
        np.add.at(reg_counts[r_idx], pos, 1.0)

    point_est = float(np.mean([float(np.mean(np.asarray(cand_losses[r]) - np.asarray(ref_losses[r]))) for r in regions]))
    rng = np.random.default_rng(seed)
    boot_diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        draw = rng.integers(0, n_blocks, size=n_blocks)
        reg_means = []
        for r_idx in range(len(regions)):
            denom = float(np.sum(reg_counts[r_idx, draw]))
            reg_means.append(float(np.sum(reg_diff_sums[r_idx, draw])) / denom if denom > 0 else 0.0)
        boot_diffs[b] = float(np.mean(reg_means))

    return {
        "mean_diff": point_est,
        "ci_low": float(np.percentile(boot_diffs, 2.5)),
        "ci_high": float(np.percentile(boot_diffs, 97.5)),
        "p_value_one_sided": float(np.mean(boot_diffs >= 0.0)),
        "n_blocks": int(n_blocks),
    }
