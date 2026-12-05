"""Route 1: Dual-window weighted rolling GBDT orchestrator (strictly pre-2023)."""
from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ._lgbm_worker import (
    compute_dual_window_weights,
    fit_predict_block_horizon_task,
    fit_predict_full_block_multi_slice_task,
    select_all_horizons_rounds_task,
    select_horizon_rounds_task,
)
from .online_calibrator import assert_no_test_split_path

DAY_SECONDS = 86400
MATURITY_LAG_SECONDS = 24 * 3600


def _atomic_save_npy(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".npy.tmp")
    with open(tmp, "wb") as handle:
        np.save(handle, array)
    tmp.replace(path)


def _atomic_save_npz(path: Path, **arrays: np.ndarray) -> None:
    assert_no_test_split_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".npz.tmp")
    with open(tmp, "wb") as handle:
        np.savez_compressed(handle, **arrays)
    tmp.replace(path)


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


@dataclass
class TimelineMemmapCache:
    """Disk-backed flattened feature/target timeline safe for spawn worker mmap reads."""

    cache_dir: Path
    region: str
    timeline_id: str
    target_mean: float
    target_std: float
    preprocessing_hash: str
    n_origins: int
    horizon: int
    n_features: int
    fold_bounds: dict[str, tuple[int, int]]
    warmup_bounds: dict[str, tuple[int, int]]

    @property
    def x_path(self) -> Path:
        return self.cache_dir / "X_flat.npy"

    @property
    def y_path(self) -> Path:
        return self.cache_dir / "Y_scaled.npy"

    @property
    def actual_path(self) -> Path:
        return self.cache_dir / "actual.npy"

    @property
    def origin_path(self) -> Path:
        return self.cache_dir / "origin_unix.npy"

    @property
    def target_time_path(self) -> Path:
        return self.cache_dir / "target_time_unix.npy"

    @property
    def meta_path(self) -> Path:
        return self.cache_dir / "meta.json"

    def load_origin_unix(self) -> np.ndarray:
        assert_no_test_split_path(self.origin_path)
        return np.asarray(np.load(self.origin_path), dtype=np.int64)

    def load_target_time_unix(self) -> np.ndarray:
        assert_no_test_split_path(self.target_time_path)
        return np.asarray(np.load(self.target_time_path), dtype=np.int64)

    def load_actual(self) -> np.ndarray:
        assert_no_test_split_path(self.actual_path)
        return np.asarray(np.load(self.actual_path), dtype=np.float64)

    @classmethod
    def from_arrays(
        cls,
        *,
        x_flat: np.ndarray,
        y_scaled: np.ndarray,
        actual: np.ndarray,
        origin_unix: np.ndarray,
        target_time_unix: np.ndarray,
        cache_dir: str | Path,
        region: str,
        timeline_id: str,
        target_mean: float,
        target_std: float,
        preprocessing_hash: str = "synthetic",
        fold_bounds: Mapping[str, tuple[int, int]] | None = None,
        warmup_bounds: Mapping[str, tuple[int, int]] | None = None,
    ) -> "TimelineMemmapCache":
        cdir = Path(cache_dir)
        assert_no_test_split_path(cdir)

        x_arr = np.ascontiguousarray(x_flat, dtype=np.float32)
        y_arr = np.ascontiguousarray(y_scaled, dtype=np.float64)
        a_arr = np.ascontiguousarray(actual, dtype=np.float64)
        o_arr = np.ascontiguousarray(origin_unix, dtype=np.int64)
        t_arr = np.ascontiguousarray(target_time_unix, dtype=np.int64)

        n = len(o_arr)
        if n < 2 or not np.all(np.diff(o_arr) > 0):
            raise ValueError("Timeline origin_unix must have >= 2 strictly increasing entries")
        if x_arr.ndim != 2 or x_arr.shape[0] != n:
            raise ValueError(f"Invalid X_flat shape {x_arr.shape} for n={n}")
        if y_arr.ndim != 2 or y_arr.shape != a_arr.shape or t_arr.shape != a_arr.shape or a_arr.shape[0] != n:
            raise ValueError("Mismatched Y_scaled/actual/target_time_unix shapes")
        if not (np.isfinite(x_arr).all() and np.isfinite(y_arr).all() and np.isfinite(a_arr).all()):
            raise ValueError("Timeline arrays must be finite")
        if float(target_std) <= 0.0 or not np.isfinite(target_std) or not np.isfinite(target_mean):
            raise ValueError("Invalid target scaler parameters")

        _atomic_save_npy(cdir / "X_flat.npy", x_arr)
        _atomic_save_npy(cdir / "Y_scaled.npy", y_arr)
        _atomic_save_npy(cdir / "actual.npy", a_arr)
        _atomic_save_npy(cdir / "origin_unix.npy", o_arr)
        _atomic_save_npy(cdir / "target_time_unix.npy", t_arr)

        f_bounds = {str(k): [int(v[0]), int(v[1])] for k, v in (fold_bounds or {}).items()}
        w_bounds = {str(k): [int(v[0]), int(v[1])] for k, v in (warmup_bounds or {}).items()}
        meta = {
            "region": str(region),
            "timeline_id": str(timeline_id),
            "target_mean": float(target_mean),
            "target_std": float(target_std),
            "preprocessing_hash": str(preprocessing_hash),
            "n_origins": int(n),
            "horizon": int(a_arr.shape[1]),
            "n_features": int(x_arr.shape[1]),
            "fold_bounds": f_bounds,
            "warmup_bounds": w_bounds,
        }
        _atomic_write_json(cdir / "meta.json", meta)
        return cls(
            cache_dir=cdir,
            region=str(region),
            timeline_id=str(timeline_id),
            target_mean=float(target_mean),
            target_std=float(target_std),
            preprocessing_hash=str(preprocessing_hash),
            n_origins=int(n),
            horizon=int(a_arr.shape[1]),
            n_features=int(x_arr.shape[1]),
            fold_bounds={k: (int(v[0]), int(v[1])) for k, v in f_bounds.items()},
            warmup_bounds={k: (int(v[0]), int(v[1])) for k, v in w_bounds.items()},
        )

    @classmethod
    def from_splits(
        cls,
        splits: Sequence[Any],
        cache_dir: str | Path,
        *,
        region: str,
        timeline_id: str,
        fold_bounds: Mapping[str, tuple[int, int]],
        warmup_bounds: Mapping[str, tuple[int, int]],
        allow_test: bool = False,
    ) -> "TimelineMemmapCache":
        from forecasting.aligned_inputs import flatten_inputs, target_scaler_signature

        assert_no_test_split_path(cache_dir)
        if not splits:
            raise ValueError("At least one AlignedSplit is required")

        ref_meta = splits[0].metadata
        t_mean, t_std, t_kind, _, _ = target_scaler_signature(ref_meta)
        if t_kind != "identity":
            raise ValueError(f"Expected identity raw-price target space, got {t_kind}")
        p_hash = str(ref_meta.get("preprocessing_hash", ""))
        reg = str(ref_meta.get("region", region))
        if reg != region:
            raise ValueError(f"Split region {reg} does not match expected {region}")

        x_parts, y_parts, a_parts, o_parts, t_parts = [], [], [], [], []
        for s in splits:
            if not allow_test and s.metadata.get("split") == "test":
                raise RuntimeError("Refusing to cache held-out test split during Route 1 dev")
            if target_scaler_signature(s.metadata)[:3] != (t_mean, t_std, t_kind):
                raise ValueError("Splits must share identical target scaler")
            if str(s.metadata.get("preprocessing_hash", "")) != p_hash:
                raise ValueError("Splits must share identical preprocessing_hash")
            x_parts.append(np.asarray(flatten_inputs(s), dtype=np.float32))
            y_parts.append(np.asarray(s.target, dtype=np.float64))
            a_parts.append(np.asarray(s.actual, dtype=np.float64))
            o_parts.append(np.asarray(s.origin_unix, dtype=np.int64))
            t_parts.append(np.asarray(s.target_time_unix, dtype=np.int64))

        return cls.from_arrays(
            x_flat=np.concatenate(x_parts, axis=0),
            y_scaled=np.concatenate(y_parts, axis=0),
            actual=np.concatenate(a_parts, axis=0),
            origin_unix=np.concatenate(o_parts, axis=0),
            target_time_unix=np.concatenate(t_parts, axis=0),
            cache_dir=cache_dir,
            region=region,
            timeline_id=timeline_id,
            target_mean=float(t_mean),
            target_std=float(t_std),
            preprocessing_hash=p_hash,
            fold_bounds=fold_bounds,
            warmup_bounds=warmup_bounds,
        )

    @classmethod
    def load(cls, cache_dir: str | Path) -> "TimelineMemmapCache":
        cdir = Path(cache_dir)
        assert_no_test_split_path(cdir)
        meta = json.loads((cdir / "meta.json").read_text())
        req = ("X_flat.npy", "Y_scaled.npy", "actual.npy", "origin_unix.npy", "target_time_unix.npy")
        for fn in req:
            if not (cdir / fn).is_file():
                raise FileNotFoundError(f"Incomplete cache {cdir}: missing {fn}")
        return cls(
            cache_dir=cdir,
            region=str(meta["region"]),
            timeline_id=str(meta["timeline_id"]),
            target_mean=float(meta["target_mean"]),
            target_std=float(meta["target_std"]),
            preprocessing_hash=str(meta["preprocessing_hash"]),
            n_origins=int(meta["n_origins"]),
            horizon=int(meta["horizon"]),
            n_features=int(meta["n_features"]),
            fold_bounds={k: (int(v[0]), int(v[1])) for k, v in meta["fold_bounds"].items()},
            warmup_bounds={k: (int(v[0]), int(v[1])) for k, v in meta["warmup_bounds"].items()},
        )


def build_pre2023_timelines(
    config_path: str | Path,
    cache_root: str | Path,
    *,
    regions: Sequence[str] = ("NSW1", "QLD1", "TAS1"),
    fair_dev_root: str | Path = Path("outputs/fair_hpo_v3"),
) -> dict[str, dict[str, TimelineMemmapCache]]:
    """Build or load leak-free 2015-2021 and 2015-2022 memmap caches for pre-2023 dev."""
    from forecasting.aligned_inputs import build_aligned_splits
    from forecasting.datasets import load_forecast_config

    assert_no_test_split_path(config_path)
    assert_no_test_split_path(cache_root)
    assert_no_test_split_path(fair_dev_root)
    c_root = Path(cache_root)
    f_root = Path(fair_dev_root)

    out: dict[str, dict[str, TimelineMemmapCache]] = {}
    for reg in regions:
        reg_caches: dict[str, TimelineMemmapCache] = {}

        # 1. t_2015_2021: scaler fitted strictly on 2015-2019; 2020 selection + 2021 calm holdout
        d21 = c_root / reg / "t_2015_2021"
        if (d21 / "meta.json").is_file():
            reg_caches["t_2015_2021"] = TimelineMemmapCache.load(d21)
        else:
            cfg21 = load_forecast_config(config_path)
            cfg21["data"]["split_boundaries"] = {
                "train": {"start": "2015-01-01", "end_exclusive": "2020-01-01"},
                "selection": {"start": "2020-01-01", "end_exclusive": "2021-01-01"},
                "calibration": {"start": "2021-01-01", "end_exclusive": "2022-01-01"},
                "test": {"start": "2023-01-01", "end_exclusive": "2025-01-01"},
            }
            cfg21["data"]["load_end_exclusive"] = "2022-01-01"
            sp21 = build_aligned_splits(cfg21, reg, split_names=("train", "selection", "calibration"))
            s20, c21 = sp21["selection"], sp21["calibration"]
            fold_b = {
                "2020": (int(s20.origin_unix[0]), int(s20.origin_unix[-1]) + 1),
                "2021": (int(c21.origin_unix[0]), int(c21.origin_unix[-1]) + 1),
            }
            warm_b = {
                "2020": (int(s20.origin_unix[0]), int(s20.origin_unix[-1]) + 1),
                "2021": (int(c21.origin_unix[0]) - 56 * DAY_SECONDS, int(c21.origin_unix[-1]) + 1),
            }
            reg_caches["t_2015_2021"] = TimelineMemmapCache.from_splits(
                [sp21["train"], s20, c21],
                d21,
                region=reg,
                timeline_id="t_2015_2021",
                fold_bounds=fold_b,
                warmup_bounds=warm_b,
            )

        # 2. t_2015_2022: standard fair_baseline_v1 scaler (2015-2021); 2022H1 selection + 2022H2 crisis holdout
        d22 = c_root / reg / "t_2015_2022"
        if (d22 / "meta.json").is_file():
            reg_caches["t_2015_2022"] = TimelineMemmapCache.load(d22)
        else:
            cfg22 = load_forecast_config(config_path)
            if str(cfg22["data"].get("load_end_exclusive", "")) > "2023-01-01":
                raise RuntimeError("Config load_end_exclusive must not exceed 2023-01-01")
            sp22 = build_aligned_splits(cfg22, reg, split_names=("train", "selection", "calibration"))
            s22h1, c22h2 = sp22["selection"], sp22["calibration"]
            fb_path = f_root / reg / "lightgbm" / "frozen_best.json"
            assert_no_test_split_path(fb_path)
            fb = json.loads(fb_path.read_text())
            t_idx = int(fb["selected_trial"])
            warm_path = f_root / reg / "lightgbm" / "trials" / f"trial_{t_idx:02d}.npz"
            assert_no_test_split_path(warm_path)
            with np.load(warm_path) as zw:
                warm_start_unix = int(zw["origin_unix"][0])
            fold_b = {
                "2022H1": (int(s22h1.origin_unix[0]), int(s22h1.origin_unix[-1]) + 1),
                "2022H2": (int(c22h2.origin_unix[0]), int(c22h2.origin_unix[-1]) + 1),
            }
            warm_b = {
                "2022H1": (int(s22h1.origin_unix[0]), int(s22h1.origin_unix[-1]) + 1),
                "2022H2": (warm_start_unix, int(c22h2.origin_unix[-1]) + 1),
            }
            reg_caches["t_2015_2022"] = TimelineMemmapCache.from_splits(
                [sp22["train"], s22h1, c22h2],
                d22,
                region=reg,
                timeline_id="t_2015_2022",
                fold_bounds=fold_b,
                warmup_bounds=warm_b,
            )

        out[reg] = reg_caches
    return out


def create_spawn_pool(n_workers: int, threads_per_worker: int) -> Any:
    """Create a multiprocessing spawn pool cleanly configured for LightGBM OpenMP workers."""
    os.environ["OMP_NUM_THREADS"] = str(int(threads_per_worker))
    os.environ["MKL_NUM_THREADS"] = str(int(threads_per_worker))
    ctx = mp.get_context("spawn")
    return ctx.Pool(processes=int(n_workers))


def _prepare_block0_fit_val(
    origin_unix: np.ndarray,
    target_time_unix: np.ndarray,
    t0: int,
    *,
    mode: str,
    window_long_days: int | None,
    tau_slow_days: float,
    tau_fast_days: float,
    alpha_fast: float,
    min_weight: float,
    val_days: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute strictly causal Block-0 fit indices, purged validation indices, and sample weights."""
    causal0 = np.flatnonzero(target_time_unix[:, -1] <= t0 - MATURITY_LAG_SECONDS)
    if window_long_days is not None:
        causal0 = causal0[origin_unix[causal0] >= t0 - int(window_long_days) * DAY_SECONDS]
    if len(causal0) < 48:
        raise ValueError(f"Insufficient Block-0 causal history ({len(causal0)}) before {t0}")

    val_start = int(origin_unix[causal0[-1]]) - int(val_days) * DAY_SECONDS + 3600
    val_sub = causal0[origin_unix[causal0] >= val_start]
    if len(val_sub) < 16 or len(val_sub) >= len(causal0) - 24:
        val_sub = causal0[int(len(causal0) * 0.8) :]
    val_origin0 = int(origin_unix[val_sub[0]])
    fit_sub = causal0[target_time_unix[causal0, -1] <= val_origin0 - MATURITY_LAG_SECONDS]
    if len(fit_sub) < 24:
        raise ValueError(f"Insufficient Block-0 purged fit rows ({len(fit_sub)})")
    if int(np.max(target_time_unix[fit_sub, -1])) > val_origin0 - MATURITY_LAG_SECONDS:
        raise AssertionError("Block-0 fit/val causality violation")

    if mode == "static_uniform":
        w_fit = np.ones(len(fit_sub), dtype=np.float32)
    else:
        w_fit = compute_dual_window_weights(
            origin_unix[fit_sub],
            val_origin0,
            tau_slow_days=tau_slow_days,
            tau_fast_days=tau_fast_days,
            alpha_fast=alpha_fast,
            min_weight=min_weight,
        )
    return fit_sub, val_sub, w_fit


def run_causal_gbdt_trajectory(
    timeline: TimelineMemmapCache,
    sim_start_unix: int,
    eval_end_unix: int,
    *,
    lgb_params: Mapping[str, Any],
    seed: int = 2026,
    mode: str = "rolling_weighted",
    window_long_days: int | None = 1095,
    refit_days: int | None = 28,
    tau_slow_days: float = 730.0,
    tau_fast_days: float = 56.0,
    alpha_fast: float = 0.35,
    min_weight: float = 0.05,
    val_days: int = 42,
    max_rounds: int = 400,
    min_rounds: int = 40,
    interval: int = 10,
    patience: int = 50,
    min_train_rows: int = 200,
    n_workers: int = 24,
    threads_per_worker: int = 4,
    pool: Any | None = None,
    rounds_cache: dict[tuple[Any, ...], list[int]] | None = None,
) -> dict[str, Any]:
    """Fit & predict a strictly causal static/rolling weighted LightGBM trajectory."""
    if mode not in {"static_uniform", "static_weighted", "rolling_weighted"}:
        raise ValueError(f"Unsupported mode: {mode}")
    if refit_days is not None and int(refit_days) < 1:
        raise ValueError("refit_days must be positive when provided")

    origin_unix = timeline.load_origin_unix()
    target_time_unix = timeline.load_target_time_unix()
    actual = timeline.load_actual()

    sim_indices = np.flatnonzero((origin_unix >= int(sim_start_unix)) & (origin_unix < int(eval_end_unix)))
    if len(sim_indices) == 0:
        raise ValueError(f"No origins in [{sim_start_unix}, {eval_end_unix}) for {timeline.region}/{timeline.timeline_id}")

    t0 = int(origin_unix[sim_indices[0]])
    rkey = (
        timeline.timeline_id,
        timeline.region,
        t0,
        mode,
        window_long_days,
        float(tau_slow_days),
        float(tau_fast_days),
        float(alpha_fast),
        float(min_weight),
        int(val_days),
        int(max_rounds),
        int(min_rounds),
        int(interval),
        int(patience),
        int(seed),
    )

    own_pool = pool is None
    active_pool = create_spawn_pool(n_workers=n_workers, threads_per_worker=threads_per_worker) if own_pool else pool
    try:
        # ---- Step A: Causal Block-0 per-horizon round selection ----
        if rounds_cache is not None and rkey in rounds_cache:
            selected_rounds = list(rounds_cache[rkey])
        else:
            fit_sub, val_sub, w_fit = _prepare_block0_fit_val(
                origin_unix,
                target_time_unix,
                t0,
                mode=mode,
                window_long_days=window_long_days,
                tau_slow_days=tau_slow_days,
                tau_fast_days=tau_fast_days,
                alpha_fast=alpha_fast,
                min_weight=min_weight,
                val_days=val_days,
            )

            round_tasks = [
                {
                    "h": h,
                    "fit_idx": fit_sub.astype(np.int32),
                    "val_idx": val_sub.astype(np.int32),
                    "w_fit": w_fit,
                    "x_path": str(timeline.x_path),
                    "y_path": str(timeline.y_path),
                    "lgb_params": dict(lgb_params),
                    "seed": int(seed),
                    "num_threads": int(threads_per_worker),
                    "max_rounds": int(max_rounds),
                    "min_rounds": int(min_rounds),
                    "interval": int(interval),
                    "patience": int(patience),
                }
                for h in range(timeline.horizon)
            ]
            round_results = active_pool.map(select_horizon_rounds_task, round_tasks)
            selected_rounds = [r for _, r in sorted(round_results, key=lambda x: x[0])]
            if rounds_cache is not None:
                rounds_cache[rkey] = list(selected_rounds)

        # ---- Step B: Causal Block Partition & Parallel Fit/Predict ----
        if mode in {"static_uniform", "static_weighted"} or refit_days is None:
            blocks = [sim_indices]
        else:
            step = int(refit_days) * DAY_SECONDS
            blocks = []
            cursor = t0
            end_u = int(eval_end_unix)
            while cursor < end_u:
                block_end = min(cursor + step, end_u)
                b_idx = sim_indices[(origin_unix[sim_indices] >= cursor) & (origin_unix[sim_indices] < block_end)]
                if len(b_idx) > 0:
                    blocks.append(b_idx)
                cursor = block_end
            if sum(len(b) for b in blocks) != len(sim_indices):
                raise RuntimeError("Block partition does not match sim_indices count")

        fit_tasks: list[dict[str, Any]] = []
        for block_id, b_idx in enumerate(blocks):
            b_origin = int(origin_unix[b_idx[0]])
            tr_idx = np.flatnonzero(target_time_unix[:, -1] <= b_origin - MATURITY_LAG_SECONDS)
            if window_long_days is not None:
                tr_idx = tr_idx[origin_unix[tr_idx] >= b_origin - int(window_long_days) * DAY_SECONDS]
            if len(tr_idx) < int(min_train_rows):
                raise ValueError(f"Insufficient causal training rows ({len(tr_idx)}) at block {block_id}")
            if int(np.max(target_time_unix[tr_idx, -1])) > b_origin - MATURITY_LAG_SECONDS:
                raise AssertionError(f"Causality violation at block {block_id}: future target leaked into train")

            if mode == "static_uniform":
                w_tr = np.ones(len(tr_idx), dtype=np.float32)
            else:
                w_tr = compute_dual_window_weights(
                    origin_unix[tr_idx],
                    b_origin,
                    tau_slow_days=tau_slow_days,
                    tau_fast_days=tau_fast_days,
                    alpha_fast=alpha_fast,
                    min_weight=min_weight,
                )

            tr_i32 = tr_idx.astype(np.int32)
            ev_i32 = b_idx.astype(np.int32)
            for h in range(timeline.horizon):
                fit_tasks.append(
                    {
                        "block_id": int(block_id),
                        "h": int(h),
                        "n_rounds": int(selected_rounds[h]),
                        "tr_idx": tr_i32,
                        "ev_idx": ev_i32,
                        "w_tr": w_tr,
                        "x_path": str(timeline.x_path),
                        "y_path": str(timeline.y_path),
                        "target_mean": float(timeline.target_mean),
                        "target_std": float(timeline.target_std),
                        "lgb_params": dict(lgb_params),
                        "seed": int(seed),
                        "num_threads": int(threads_per_worker),
                    }
                )

        fit_results = active_pool.map(fit_predict_block_horizon_task, fit_tasks)
    finally:
        if own_pool:
            active_pool.close()
            active_pool.join()

    # Reassemble block predictions cleanly into [len(sim_indices), horizon, 5]
    block_preds = {b_id: np.empty((len(b_idx), timeline.horizon, 5), dtype=np.float64) for b_id, b_idx in enumerate(blocks)}
    for block_id, h, pred_h in fit_results:
        block_preds[block_id][:, h, :] = pred_h

    quantiles = np.concatenate([block_preds[b_id] for b_id in range(len(blocks))], axis=0)
    if quantiles.shape != (len(sim_indices), timeline.horizon, 5):
        raise RuntimeError(f"Unexpected assembled prediction shape: {quantiles.shape}")
    if not np.isfinite(quantiles).all():
        raise FloatingPointError("Non-finite prediction in assembled Route 1 trajectory")
    quantiles = np.sort(quantiles, axis=-1)

    sim_origins = origin_unix[sim_indices]
    if not np.all(np.diff(sim_origins) > 0):
        raise ValueError("Assembled trajectory origins are not strictly increasing")

    return {
        "quantiles": quantiles,
        "actual": actual[sim_indices].copy(),
        "origin_unix": sim_origins.copy(),
        "target_time_unix": target_time_unix[sim_indices].copy(),
        "selected_rounds": selected_rounds,
        "n_blocks": len(blocks),
        "sim_indices": sim_indices,
    }


@dataclass(frozen=True)
class KernelRunSpec:
    """One shared-kernel batch specification emitting one or more refit cadences."""

    spec_id: str
    timeline: TimelineMemmapCache
    sim_start_unix: int
    eval_end_unix: int
    lgb_params: Mapping[str, Any]
    seed: int
    mode: str  # "static_uniform" or "weighted"
    cadence_to_name: Mapping[int | None, str]
    window_long_days: int | None
    tau_slow_days: float = 540.0
    tau_fast_days: float = 56.0
    alpha_fast: float = 0.35
    min_weight: float = 0.05


def _load_cached_trajectory(path: Path) -> dict[str, Any]:
    assert_no_test_split_path(path)
    with np.load(path) as z:
        sr = z["selected_rounds"].tolist() if "selected_rounds" in z else []
        return {
            "quantiles": np.asarray(z["quantiles"], dtype=np.float64),
            "actual": np.asarray(z["actual"], dtype=np.float64),
            "origin_unix": np.asarray(z["origin_unix"], dtype=np.int64),
            "target_time_unix": np.asarray(z["target_time_unix"], dtype=np.int64),
            "selected_rounds": [int(x) for x in sr],
        }


def run_batched_kernel_specs(
    specs: Sequence[KernelRunSpec],
    *,
    preds_dir: Path | None = None,
    val_days: int = 42,
    max_rounds: int = 550,
    min_rounds: int = 60,
    interval: int = 20,
    patience: int = 60,
    min_train_rows: int = 200,
    n_workers: int = 16,
    threads_per_worker: int = 4,
    pool: Any | None = None,
    rounds_cache: dict[tuple[Any, ...], list[int]] | None = None,
    log_prefix: str = "[Route1]",
) -> dict[str, dict[str, Any]]:
    """Run all KernelRunSpecs via 16-worker block-level histogram reuse + multi-cadence sharing."""
    if preds_dir is not None:
        assert_no_test_split_path(preds_dir)
        Path(preds_dir).mkdir(parents=True, exist_ok=True)
        ckpt_rounds_dir: Path | None = Path(preds_dir) / "_ckpt_rounds"
        ckpt_blocks_dir: Path | None = Path(preds_dir) / "_ckpt_blocks"
        ckpt_rounds_dir.mkdir(parents=True, exist_ok=True)
        ckpt_blocks_dir.mkdir(parents=True, exist_ok=True)
    else:
        ckpt_rounds_dir = None
        ckpt_blocks_dir = None

    outputs: dict[str, dict[str, Any]] = {}
    local_rcache: dict[tuple[Any, ...], list[int]] = {} if rounds_cache is None else rounds_cache
    rkey_hashes: dict[tuple[Any, ...], str] = {}
    timeline_arrays: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def _get_tl_arrays(tl: TimelineMemmapCache) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        k = (tl.timeline_id, tl.region)
        if k not in timeline_arrays:
            timeline_arrays[k] = (tl.load_origin_unix(), tl.load_target_time_unix(), tl.load_actual())
        return timeline_arrays[k]

    # 1. Determine uncached cadences per spec and prepare Block-0 round selection tasks
    active_specs: list[dict[str, Any]] = []
    round_tasks: list[dict[str, Any]] = []
    queued_rkeys: set[tuple[Any, ...]] = set()

    for spec in specs:
        if spec.mode not in {"static_uniform", "weighted"}:
            raise ValueError(f"Unsupported KernelRunSpec mode: {spec.mode}")
        origin_unix, target_time_unix, actual = _get_tl_arrays(spec.timeline)
        sim_indices = np.flatnonzero(
            (origin_unix >= int(spec.sim_start_unix)) & (origin_unix < int(spec.eval_end_unix))
        )
        if len(sim_indices) == 0:
            raise ValueError(f"Empty sim_indices for spec={spec.spec_id}")
        sim_origins = origin_unix[sim_indices]
        if not np.all(np.diff(sim_origins) > 0):
            raise ValueError(f"Non-monotonic origins for spec={spec.spec_id}")

        pending_cadences: dict[int | None, str] = {}
        for cadence, cname in spec.cadence_to_name.items():
            if preds_dir is not None:
                cpath = Path(preds_dir) / f"{cname}.npz"
                if cpath.is_file():
                    loaded = _load_cached_trajectory(cpath)
                    if np.array_equal(loaded["origin_unix"], sim_origins):
                        outputs[cname] = loaded
                        continue
            pending_cadences[cadence] = cname

        if not pending_cadences:
            continue

        t0 = int(sim_origins[0])
        worker_mode = "static_uniform" if spec.mode == "static_uniform" else "rolling_weighted"
        lgb_sig = json.dumps(dict(spec.lgb_params), sort_keys=True, separators=(",", ":"))
        rkey = (
            spec.timeline.timeline_id,
            spec.timeline.region,
            t0,
            worker_mode,
            spec.window_long_days,
            float(spec.tau_slow_days),
            float(spec.tau_fast_days),
            float(spec.alpha_fast),
            float(spec.min_weight),
            int(val_days),
            int(max_rounds),
            int(min_rounds),
            int(interval),
            int(patience),
            lgb_sig,
            int(spec.seed),
        )
        rkey_hash = hashlib.sha256(json.dumps(list(rkey), separators=(",", ":")).encode("utf-8")).hexdigest()[:24]
        rkey_hashes[rkey] = rkey_hash

        if rkey not in local_rcache and ckpt_rounds_dir is not None:
            r_ckpt = ckpt_rounds_dir / f"{rkey_hash}.json"
            if r_ckpt.is_file():
                loaded_rounds = [int(x) for x in json.loads(r_ckpt.read_text())["selected_rounds"]]
                if len(loaded_rounds) == int(spec.timeline.horizon):
                    local_rcache[rkey] = loaded_rounds
                    print(
                        f"{log_prefix} [RoundSelect cached] region={rkey[1]} tl={rkey[0]} "
                        f"seed={rkey[-1]} mean_rounds={np.mean(loaded_rounds):.1f}",
                        flush=True,
                    )

        if rkey not in local_rcache and rkey not in queued_rkeys:
            fit_sub, val_sub, w_fit = _prepare_block0_fit_val(
                origin_unix,
                target_time_unix,
                t0,
                mode=worker_mode,
                window_long_days=spec.window_long_days,
                tau_slow_days=spec.tau_slow_days,
                tau_fast_days=spec.tau_fast_days,
                alpha_fast=spec.alpha_fast,
                min_weight=spec.min_weight,
                val_days=val_days,
            )
            queued_rkeys.add(rkey)
            round_tasks.append(
                {
                    "job_key": rkey,
                    "horizon": int(spec.timeline.horizon),
                    "fit_idx": fit_sub.astype(np.int32),
                    "val_idx": val_sub.astype(np.int32),
                    "w_fit": w_fit,
                    "x_path": str(spec.timeline.x_path),
                    "y_path": str(spec.timeline.y_path),
                    "lgb_params": dict(spec.lgb_params),
                    "seed": int(spec.seed),
                    "num_threads": int(threads_per_worker),
                    "max_rounds": int(max_rounds),
                    "min_rounds": int(min_rounds),
                    "interval": int(interval),
                    "patience": int(patience),
                }
            )

        active_specs.append(
            {
                "spec": spec,
                "rkey": rkey,
                "sim_indices": sim_indices,
                "sim_origins": sim_origins,
                "actual": actual,
                "origin_unix": origin_unix,
                "target_time_unix": target_time_unix,
                "pending": pending_cadences,
            }
        )

    if not active_specs:
        return outputs

    own_pool = pool is None
    active_pool = create_spawn_pool(n_workers=n_workers, threads_per_worker=threads_per_worker) if own_pool else pool
    try:
        # 2. Execute all Block-0 round selections in parallel
        if round_tasks:
            t_rs = time.monotonic()
            for idx, (rkey, sel_rounds) in enumerate(
                active_pool.imap_unordered(select_all_horizons_rounds_task, round_tasks), start=1
            ):
                local_rcache[rkey] = sel_rounds
                if ckpt_rounds_dir is not None and rkey in rkey_hashes:
                    _atomic_write_json(
                        ckpt_rounds_dir / f"{rkey_hashes[rkey]}.json",
                        {"selected_rounds": [int(x) for x in sel_rounds]},
                    )
                print(
                    f"{log_prefix} [RoundSelect {idx}/{len(round_tasks)}] "
                    f"region={rkey[1]} tl={rkey[0]} seed={rkey[-1]} "
                    f"mean_rounds={np.mean(sel_rounds):.1f} elapsed={time.monotonic() - t_rs:.1f}s",
                    flush=True,
                )

        # 3. Build unified multi-cadence block fit tasks across all active specs
        block_tasks: list[dict[str, Any]] = []
        block_outputs: dict[str, np.ndarray] = {}
        block_ckpt_paths: dict[str, Path] = {}
        spec_plans: list[dict[str, Any]] = []
        cached_blk_count = 0

        for item in active_specs:
            spec = item["spec"]
            sim_indices = item["sim_indices"]
            origin_unix = item["origin_unix"]
            target_time_unix = item["target_time_unix"]
            pending = item["pending"]
            sel_rounds = list(local_rcache[item["rkey"]])
            t0 = int(item["sim_origins"][0])
            end_u = int(spec.eval_end_unix)

            roll_cadences = sorted(c for c in pending if c is not None)
            if roll_cadences:
                base_days = int(roll_cadences[0])
                for c in roll_cadences:
                    if int(c) % base_days != 0:
                        raise ValueError(f"Cadence {c} must be an integer multiple of base_days={base_days}")
                fine_blocks: list[np.ndarray] = []
                cursor = t0
                step = base_days * DAY_SECONDS
                while cursor < end_u:
                    b_end = min(cursor + step, end_u)
                    b_idx = sim_indices[(origin_unix[sim_indices] >= cursor) & (origin_unix[sim_indices] < b_end)]
                    if len(b_idx) == 0:
                        raise RuntimeError(f"Empty fine block encountered in {spec.spec_id} at [{cursor}, {b_end})")
                    fine_blocks.append(b_idx)
                    cursor = b_end
                if sum(len(b) for b in fine_blocks) != len(sim_indices):
                    raise RuntimeError("Fine blocks partition mismatch")
            else:
                base_days = 0
                fine_blocks = [sim_indices]

            # Track which blocks are needed and slice mapping per cadence
            cadence_slices: dict[int | None, list[tuple[str, int]]] = {c: [] for c in pending}
            for b_i, b_idx in enumerate(fine_blocks):
                max_len = 0
                if b_i == 0 and (None in pending):
                    max_len = len(sim_indices)
                    cadence_slices[None].append((f"{spec.spec_id}::b{b_i}", len(sim_indices)))

                for c in roll_cadences:
                    mult = int(c) // base_days
                    if (b_i % mult) == 0:
                        span_len = sum(len(fb) for fb in fine_blocks[b_i : b_i + mult])
                        max_len = max(max_len, span_len)
                        cadence_slices[c].append((f"{spec.spec_id}::b{b_i}", span_len))

                if max_len == 0:
                    continue

                b_origin = int(origin_unix[b_idx[0]])
                tr_idx = np.flatnonzero(target_time_unix[:, -1] <= b_origin - MATURITY_LAG_SECONDS)
                if spec.window_long_days is not None:
                    tr_idx = tr_idx[origin_unix[tr_idx] >= b_origin - int(spec.window_long_days) * DAY_SECONDS]
                if len(tr_idx) < int(min_train_rows):
                    raise ValueError(f"Insufficient causal training rows ({len(tr_idx)}) for {spec.spec_id} b={b_i}")
                if int(np.max(target_time_unix[tr_idx, -1])) > b_origin - MATURITY_LAG_SECONDS:
                    raise AssertionError(f"Causality violation for {spec.spec_id} block {b_i}")

                if spec.mode == "static_uniform":
                    w_tr = np.ones(len(tr_idx), dtype=np.float32)
                else:
                    w_tr = compute_dual_window_weights(
                        origin_unix[tr_idx],
                        b_origin,
                        tau_slow_days=spec.tau_slow_days,
                        tau_fast_days=spec.tau_fast_days,
                        alpha_fast=spec.alpha_fast,
                        min_weight=spec.min_weight,
                    )

                start_pos = int(np.searchsorted(sim_indices, b_idx[0]))
                ev_slice = sim_indices[start_pos : start_pos + max_len]
                if len(ev_slice) != max_len or int(ev_slice[0]) != int(b_idx[0]):
                    raise RuntimeError(f"Misaligned ev_slice in {spec.spec_id} block {b_i}")

                job_id = f"{spec.spec_id}::b{b_i}"
                if ckpt_blocks_dir is not None:
                    safe_jid = (
                        hashlib.sha256(job_id.encode("utf-8")).hexdigest()[:16]
                        + "_"
                        + job_id.replace("::", "__").replace("/", "_")
                    )
                    b_ckpt = ckpt_blocks_dir / f"{safe_jid}.npy"
                    block_ckpt_paths[job_id] = b_ckpt
                    if b_ckpt.is_file():
                        arr_c = np.asarray(np.load(b_ckpt), dtype=np.float64)
                        if arr_c.shape == (len(ev_slice), int(spec.timeline.horizon), 5) and np.isfinite(arr_c).all():
                            block_outputs[job_id] = arr_c
                            cached_blk_count += 1
                            continue

                block_tasks.append(
                    {
                        "job_id": job_id,
                        "selected_rounds": sel_rounds,
                        "tr_idx": tr_idx.astype(np.int32),
                        "ev_idx": ev_slice.astype(np.int32),
                        "w_tr": w_tr,
                        "x_path": str(spec.timeline.x_path),
                        "y_path": str(spec.timeline.y_path),
                        "target_mean": float(spec.timeline.target_mean),
                        "target_std": float(spec.timeline.target_std),
                        "lgb_params": dict(spec.lgb_params),
                        "seed": int(spec.seed),
                        "num_threads": int(threads_per_worker),
                    }
                )

            spec_plans.append(
                {
                    "spec": spec,
                    "sim_indices": sim_indices,
                    "sim_origins": item["sim_origins"],
                    "actual": item["actual"],
                    "target_time_unix": target_time_unix,
                    "selected_rounds": sel_rounds,
                    "pending": pending,
                    "cadence_slices": cadence_slices,
                }
            )

        if cached_blk_count > 0:
            print(f"{log_prefix} [BlockFit cached] reused {cached_blk_count} block checkpoints", flush=True)

        # 4. Run all remaining block fits in one balanced pool pass
        if block_tasks:
            t_blk = time.monotonic()
            total_blks = len(block_tasks)
            for done_idx, res in enumerate(
                active_pool.imap_unordered(fit_predict_full_block_multi_slice_task, block_tasks), start=1
            ):
                jid = res["job_id"]
                q_blk = res["quantiles"]
                block_outputs[jid] = q_blk
                if jid in block_ckpt_paths:
                    _atomic_save_npy(block_ckpt_paths[jid], q_blk)
                elapsed = time.monotonic() - t_blk
                rate = elapsed / done_idx
                eta = rate * (total_blks - done_idx)
                print(
                    f"{log_prefix} [BlockFit {done_idx}/{total_blks}] {jid} "
                    f"elapsed={elapsed:.1f}s ({rate:.1f}s/blk, eta={eta/60.0:.1f}m)",
                    flush=True,
                )
    finally:
        if own_pool:
            active_pool.close()
            active_pool.join()

    # 5. Reassemble and atomically save requested cadences
    for plan in spec_plans:
        spec = plan["spec"]
        sim_indices = plan["sim_indices"]
        actual_sim = plan["actual"][sim_indices].copy()
        orig_sim = plan["sim_origins"].copy()
        tt_sim = plan["target_time_unix"][sim_indices].copy()
        sel_rounds = plan["selected_rounds"]

        for cadence, cname in plan["pending"].items():
            chunks = [block_outputs[jid][:slen] for jid, slen in plan["cadence_slices"][cadence]]
            q_arr = np.concatenate(chunks, axis=0)
            if q_arr.shape != (len(sim_indices), spec.timeline.horizon, 5):
                raise RuntimeError(f"Unexpected assembled shape {q_arr.shape} for {cname}")
            if not np.isfinite(q_arr).all():
                raise FloatingPointError(f"Non-finite quantiles assembled for {cname}")
            q_arr = np.sort(q_arr, axis=-1)

            if preds_dir is not None:
                _atomic_save_npz(
                    Path(preds_dir) / f"{cname}.npz",
                    quantiles=q_arr,
                    actual=actual_sim,
                    origin_unix=orig_sim,
                    target_time_unix=tt_sim,
                    selected_rounds=np.asarray(sel_rounds, dtype=np.int32),
                )
            outputs[cname] = {
                "quantiles": q_arr,
                "actual": actual_sim,
                "origin_unix": orig_sim,
                "target_time_unix": tt_sim,
                "selected_rounds": sel_rounds,
            }

    return outputs
