"""Run Route 3 pre-registered pre-2023 dual-regime validation + Route 1 & 2 stacking.

Strictly pre-2023: never reads/writes outputs/fair_hpo_v3_test or any 2023-2024 split.
Supports --stage dry-run | stage1 | stage2 | all | render-only.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import copy
import hashlib
import json
import multiprocessing as mp
import os
import queue
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from forecasting.aligned_inputs import AlignedSplit, INPUT_KEYS, _array_hash
from forecasting.aligned_scoring import QUANTILE_LEVELS, make_prediction_artifact, score_predictions
from forecasting.datasets import load_forecast_config
from forecasting.drift_adaptation import (
    assert_no_test_split_path,
    calibrate_trajectory_identity,
    calibrate_trajectory_ls_aci,
    calibrate_trajectory_ls_cqr,
    calibrate_trajectory_r28,
    fit_neural_route3,
    paired_block_bootstrap_ci,
)
from forecasting.fair_hpo import DEFAULT_ANCHORS, purge_split_for_hpo

REGIONS = ("NSW1", "QLD1", "TAS1")
SEEDS = (2026, 2027, 2028)
SUPPORTED_BACKBONES = ("dlinear", "patchtst", "full", "timexer", "mlp", "linear", "gatets_adapter")
CONFIG_PATH = Path("configs/fair_sota/fair_baseline_v1.yaml")
FAIR_DEV_ROOT = Path("outputs/fair_hpo_v3")
ROUTE1_PREDS_DIR = Path("outputs/drift_adaptation/route1_dev_20261204/preds")
ROUTE2_FROZEN_PATH = Path("docs/research/route2_selection_frozen_20261204.json")
DEFAULT_OUT_DIR = Path("outputs/drift_adaptation/route3_dev_20261205")
DOCS_FROZEN_PATH = Path("docs/research/route3_selection_frozen_20261205.json")
RESULT_MD_PATH = Path("docs/research/route3_robust_anchor_result_20261205.md")
DAY_SECONDS = 86400

STAGE1_CANDIDATES: dict[str, dict[str, Any]] = {
    "med_iqr_t6": {
        "gamma_pd": 0.0,
        "tau_price": 6.0,
        "tau_exog": 4.5,
        "c_pd": 8.0,
        "sigma_floor": 10.0,
        "beta_sigma": 0.0,
    },
    "med_iqr_t6_bs05": {
        "gamma_pd": 0.0,
        "tau_price": 6.0,
        "tau_exog": 4.5,
        "c_pd": 8.0,
        "sigma_floor": 10.0,
        "beta_sigma": 0.5,
    },
    "anchor35_t6": {
        "gamma_pd": 0.35,
        "tau_price": 6.0,
        "tau_exog": 4.5,
        "c_pd": 8.0,
        "sigma_floor": 10.0,
        "beta_sigma": 0.0,
    },
    "anchor35_t6_bs05": {
        "gamma_pd": 0.35,
        "tau_price": 6.0,
        "tau_exog": 4.5,
        "c_pd": 8.0,
        "sigma_floor": 10.0,
        "beta_sigma": 0.5,
    },
    "anchor70_t6": {
        "gamma_pd": 0.70,
        "tau_price": 6.0,
        "tau_exog": 4.5,
        "c_pd": 8.0,
        "sigma_floor": 10.0,
        "beta_sigma": 0.0,
    },
    "anchor35_t4": {
        "gamma_pd": 0.35,
        "tau_price": 4.0,
        "tau_exog": 3.5,
        "c_pd": 8.0,
        "sigma_floor": 10.0,
        "beta_sigma": 0.0,
    },
}

BLEND_GRID = (1.0, 0.85, 0.75, 0.65, 0.50)

_WORKER_SPLIT_MEM: dict[str, AlignedSplit] = {}


def _atomic_write_json(path: Path, payload: Any) -> None:
    assert_no_test_split_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def _atomic_save_npz(path: Path, **arrays: np.ndarray) -> None:
    assert_no_test_split_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".npz.tmp")
    with open(tmp, "wb") as handle:
        np.savez(handle, **arrays)
    tmp.replace(path)


def _attach_predispatch_meta(split: AlignedSplit) -> AlignedSplit:
    meta = dict(split.metadata)
    ds = getattr(split, "dataset", None)
    if ds is not None and "predispatch_rrp" in getattr(ds, "future_exogenous_feature_names", ()):
        pd_idx = list(ds.future_exogenous_feature_names).index("predispatch_rrp")
        stdzr = getattr(ds, "future_exogenous_full_standardizer", None) or getattr(
            ds, "future_exogenous_standardizer", None
        )
        if stdzr is not None:
            meta["predispatch_rrp_index"] = int(pd_idx)
            meta["predispatch_rrp_mean"] = float(stdzr.mean[pd_idx])
            meta["predispatch_rrp_std"] = float(stdzr.std[pd_idx])
    return AlignedSplit(
        split.inputs,
        split.actual,
        split.origin_unix,
        split.target_time_unix,
        meta,
        split.target,
        ds,
    )


def _slice_split(split: AlignedSplit, start: int, stop: int, *, label: str) -> AlignedSplit:
    sl = slice(start, stop)
    inputs = {key: np.asarray(val[sl]).copy() for key, val in split.inputs.items()}
    actual = np.asarray(split.actual[sl]).copy()
    origins = np.asarray(split.origin_unix[sl]).copy()
    target_times = np.asarray(split.target_time_unix[sl]).copy()
    target = np.asarray(split.target[sl]).copy()
    meta = dict(split.metadata)
    meta["split"] = label
    meta["input_hash"] = _array_hash(inputs)
    meta["sample_hash"] = _array_hash({"origin": origins, "target_time": target_times, "actual": actual})
    out = AlignedSplit(inputs, actual, origins, target_times, meta, target, getattr(split, "dataset", None))
    return _attach_predispatch_meta(out)


def _concat_splits(splits: Sequence[AlignedSplit], *, label: str) -> AlignedSplit:
    inputs = {k: np.concatenate([s.inputs[k] for s in splits], axis=0) for k in INPUT_KEYS}
    actual = np.concatenate([s.actual for s in splits], axis=0)
    origins = np.concatenate([s.origin_unix for s in splits], axis=0)
    target_times = np.concatenate([s.target_time_unix for s in splits], axis=0)
    target = np.concatenate([s.target for s in splits], axis=0)
    if not np.all(np.diff(origins) > 0):
        raise ValueError(f"Non-monotonic concatenated origins in {label}")
    meta = dict(splits[0].metadata)
    meta["split"] = label
    meta["input_hash"] = _array_hash(inputs)
    meta["sample_hash"] = _array_hash({"origin": origins, "target_time": target_times, "actual": actual})
    out = AlignedSplit(inputs, actual, origins, target_times, meta, target, getattr(splits[0], "dataset", None))
    return _attach_predispatch_meta(out)


def _save_split_cache(split: AlignedSplit, path: Path) -> None:
    assert_no_test_split_path(path)
    if path.is_file():
        return
    sp = _attach_predispatch_meta(split)
    payload: dict[str, Any] = {
        "actual": np.asarray(sp.actual, dtype=np.float64),
        "origin_unix": np.asarray(sp.origin_unix, dtype=np.int64),
        "target_time_unix": np.asarray(sp.target_time_unix, dtype=np.int64),
        "target": np.asarray(sp.target, dtype=np.float32),
        "metadata_json": np.array(json.dumps(sp.metadata), dtype=object),
    }
    for k in INPUT_KEYS:
        payload[f"in_{k}"] = np.asarray(sp.inputs[k], dtype=np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".npz.tmp")
    with open(tmp, "wb") as handle:
        np.savez(handle, **payload)
    tmp.replace(path)


def _load_split_cache(path: Path) -> AlignedSplit:
    key = str(path)
    if key in _WORKER_SPLIT_MEM:
        return _WORKER_SPLIT_MEM[key]
    assert_no_test_split_path(path)
    with np.load(path, allow_pickle=True) as z:
        inputs = {k: np.asarray(z[f"in_{k}"], dtype=np.float32) for k in INPUT_KEYS}
        meta = json.loads(str(z["metadata_json"].item()))
        sp = AlignedSplit(
            inputs=inputs,
            actual=np.asarray(z["actual"], dtype=np.float64),
            origin_unix=np.asarray(z["origin_unix"], dtype=np.int64),
            target_time_unix=np.asarray(z["target_time_unix"], dtype=np.int64),
            metadata=meta,
            target=np.asarray(z["target"], dtype=np.float32),
            dataset=None,
        )
    _WORKER_SPLIT_MEM[key] = sp
    return sp


def _prepare_all_split_caches(split_cache_dir: Path) -> dict[tuple[str, str], dict[str, Path]]:
    """Build or verify leak-free split caches across 2020, 2021, 2022H1, 2022H2 for 3 regions."""
    from forecasting.aligned_inputs import build_aligned_splits

    assert_no_test_split_path(split_cache_dir)
    manifest: dict[tuple[str, str], dict[str, Path]] = {}
    roles_by_fold = {
        "2020": ("train", "early_stop", "eval"),
        "2021": ("train", "early_stop", "warmup", "eval"),
        "2022H1": ("train", "early_stop", "eval"),
        "2022H2": ("train", "early_stop", "warmup", "eval"),
    }

    for reg in REGIONS:
        need_21 = not all(
            (split_cache_dir / f"{reg}_{fold}_{role}.npz").is_file()
            for fold in ("2020", "2021")
            for role in roles_by_fold[fold]
        )
        if need_21:
            cfg21 = load_forecast_config(CONFIG_PATH)
            cfg21["data"]["split_boundaries"] = {
                "train": {"start": "2015-01-01", "end_exclusive": "2020-01-01"},
                "selection": {"start": "2020-01-01", "end_exclusive": "2021-01-01"},
                "calibration": {"start": "2021-01-01", "end_exclusive": "2022-01-01"},
                "test": {"start": "2023-01-01", "end_exclusive": "2025-01-01"},
            }
            cfg21["data"]["load_end_exclusive"] = "2022-01-01"
            sp21 = build_aligned_splits(cfg21, reg, split_names=("train", "selection", "calibration"))
            tr19, sel20, cal21 = sp21["train"], sp21["selection"], sp21["calibration"]

            # Stage 1 2020: fit 2015..2019 (minus 42d early_stop), eval=2020
            es_start_20 = max(1, len(tr19) - 42 * 24)
            es20 = _slice_split(tr19, es_start_20, len(tr19), label="early_stop_2020")
            fit_end20 = max(1, int(np.max(np.flatnonzero(tr19.target_time_unix[:, -1] <= int(es20.origin_unix[0]) - 3600))) + 1)
            fit20 = _slice_split(tr19, 0, fit_end20, label="train_2020")
            ev20 = _attach_predispatch_meta(sel20)
            _save_split_cache(fit20, split_cache_dir / f"{reg}_2020_train.npz")
            _save_split_cache(es20, split_cache_dir / f"{reg}_2020_early_stop.npz")
            _save_split_cache(ev20, split_cache_dir / f"{reg}_2020_eval.npz")

            # Stage 2 2021: concatenated 2015..2020 -> train | early_stop (42d) | warmup (56d OOS) | eval (2021)
            hist20 = _concat_splits([tr19, sel20], label="hist_2015_2020")
            warm_start_u = int(cal21.origin_unix[0]) - 56 * DAY_SECONDS
            warm_pos = int(np.searchsorted(hist20.origin_unix, warm_start_u))
            warm21 = _slice_split(hist20, warm_pos, len(hist20), label="warmup_2021")
            es_eligible = np.flatnonzero(hist20.target_time_unix[:, -1] <= int(warm21.origin_unix[0]) - 3600)
            es_end_21 = int(es_eligible[-1]) + 1
            es_start_u21 = int(hist20.origin_unix[es_end_21 - 1]) - 42 * DAY_SECONDS
            es_start_21 = int(np.searchsorted(hist20.origin_unix, es_start_u21))
            es21 = _slice_split(hist20, es_start_21, es_end_21, label="early_stop_2021")
            fit_eligible21 = np.flatnonzero(hist20.target_time_unix[:, -1] <= int(es21.origin_unix[0]) - 3600)
            fit21 = _slice_split(hist20, 0, int(fit_eligible21[-1]) + 1, label="train_2021")
            ev21 = _attach_predispatch_meta(cal21)
            _save_split_cache(fit21, split_cache_dir / f"{reg}_2021_train.npz")
            _save_split_cache(es21, split_cache_dir / f"{reg}_2021_early_stop.npz")
            _save_split_cache(warm21, split_cache_dir / f"{reg}_2021_warmup.npz")
            _save_split_cache(ev21, split_cache_dir / f"{reg}_2021_eval.npz")

        need_22 = not all(
            (split_cache_dir / f"{reg}_{fold}_{role}.npz").is_file()
            for fold in ("2022H1", "2022H2")
            for role in roles_by_fold[fold]
        )
        if need_22:
            cfg22 = load_forecast_config(CONFIG_PATH)
            if str(cfg22["data"].get("load_end_exclusive", "")) > "2023-01-01":
                raise RuntimeError("Config load_end_exclusive must not exceed 2023-01-01")
            sp22 = build_aligned_splits(cfg22, reg, split_names=("train", "selection", "calibration"))
            tr21, sel22h1, cal22h2 = sp22["train"], sp22["selection"], sp22["calibration"]

            # Stage 1 2022H1: fit 2015..2021 (minus 42d early_stop), eval=2022H1
            es_start_22 = max(1, len(tr21) - 42 * 24)
            es22h1 = _slice_split(tr21, es_start_22, len(tr21), label="early_stop_2022H1")
            fit_end22 = max(1, int(np.max(np.flatnonzero(tr21.target_time_unix[:, -1] <= int(es22h1.origin_unix[0]) - 3600))) + 1)
            fit22h1 = _slice_split(tr21, 0, fit_end22, label="train_2022H1")
            ev22h1 = _attach_predispatch_meta(sel22h1)
            _save_split_cache(fit22h1, split_cache_dir / f"{reg}_2022H1_train.npz")
            _save_split_cache(es22h1, split_cache_dir / f"{reg}_2022H1_early_stop.npz")
            _save_split_cache(ev22h1, split_cache_dir / f"{reg}_2022H1_eval.npz")

            # Stage 2 2022H2: exact fair_hpo protocol -> train (2015..2021) | early_stop | warmup (1706h) | eval (2022H2)
            es22h2, warm22h2 = purge_split_for_hpo(sel22h1)
            es22h2 = AlignedSplit(
                es22h2.inputs, es22h2.actual, es22h2.origin_unix, es22h2.target_time_unix,
                es22h2.metadata, es22h2.target, sel22h1.dataset
            )
            warm22h2 = AlignedSplit(
                warm22h2.inputs, warm22h2.actual, warm22h2.origin_unix, warm22h2.target_time_unix,
                warm22h2.metadata, warm22h2.target, sel22h1.dataset
            )
            _save_split_cache(_attach_predispatch_meta(tr21), split_cache_dir / f"{reg}_2022H2_train.npz")
            _save_split_cache(_attach_predispatch_meta(es22h2), split_cache_dir / f"{reg}_2022H2_early_stop.npz")
            _save_split_cache(_attach_predispatch_meta(warm22h2), split_cache_dir / f"{reg}_2022H2_warmup.npz")
            _save_split_cache(_attach_predispatch_meta(cal22h2), split_cache_dir / f"{reg}_2022H2_eval.npz")

        for fold, roles in roles_by_fold.items():
            manifest[(reg, fold)] = {r: split_cache_dir / f"{reg}_{fold}_{r}.npz" for r in roles}
    return manifest


def _load_backbone_params(backbones: Sequence[str]) -> tuple[dict[tuple[str, str], dict[str, Any]], dict[str, Any]]:
    params_map: dict[tuple[str, str], dict[str, Any]] = {}
    provenance: dict[str, Any] = {}
    for bb in backbones:
        for reg in REGIONS:
            fb_path = FAIR_DEV_ROOT / reg / bb / "frozen_best.json"
            assert_no_test_split_path(fb_path)
            if fb_path.is_file():
                fb = json.loads(fb_path.read_text())
                params_map[(reg, bb)] = dict(fb["params"])
                provenance[f"{reg}_{bb}"] = {"source": "frozen_best", "path": str(fb_path), "params": dict(fb["params"])}
            else:
                params_map[(reg, bb)] = copy.deepcopy(DEFAULT_ANCHORS[bb])
                provenance[f"{reg}_{bb}"] = {"source": "DEFAULT_ANCHORS", "params": copy.deepcopy(DEFAULT_ANCHORS[bb])}
    return params_map, provenance


def _build_model_config(base_config: Mapping[str, Any], backbone: str, arch_params: Mapping[str, Any]) -> tuple[dict[str, Any], float, float, str | None]:
    cfg = copy.deepcopy(dict(base_config))
    p = copy.deepcopy(dict(arch_params))
    lr = float(p.pop("learning_rate", cfg.get("training", {}).get("learning_rate", 3e-4)))
    wd = float(p.pop("weight_decay", cfg.get("training", {}).get("weight_decay", 1e-4)))
    sched = p.pop("lr_scheduler", "cosine")
    if backbone in ("full", "no_fields"):
        cfg.setdefault("model", {}).update(p)
    else:
        cfg.setdefault("model_baselines", {})[backbone] = p
    return cfg, lr, wd, sched


def _gpu_job_worker(job: dict[str, Any]) -> str:
    """Execute one independent training job on assigned GPU/CPU device and save atomic .npz."""
    import torch

    torch.set_num_threads(4)
    out_path = Path(job["out_path"])
    assert_no_test_split_path(out_path)
    if out_path.is_file():
        return f"CACHED {job['job_id']}"

    t0 = time.monotonic()
    tr = _load_split_cache(Path(job["split_paths"]["train"]))
    es = _load_split_cache(Path(job["split_paths"]["early_stop"]))
    ev = _load_split_cache(Path(job["split_paths"]["eval"]))
    warm = _load_split_cache(Path(job["split_paths"]["warmup"])) if "warmup" in job["split_paths"] else None

    base_cfg = load_forecast_config(CONFIG_PATH)
    cfg, lr, wd, sched = _build_model_config(base_cfg, job["backbone"], job["arch_params"])

    res = fit_neural_route3(
        job["backbone"],
        tr,
        es,
        ev,
        cfg,
        warmup_eval=warm,
        route3_params=job["route3_params"],
        seed=int(job["seed"]),
        epochs=int(job["epochs"]),
        batch_size=int(job["batch_size"]),
        learning_rate=lr,
        patience=int(job["patience"]),
        weight_decay=wd,
        lr_scheduler=sched,
        device=str(job["device"]),
        allow_test=False,
    )

    payload: dict[str, np.ndarray] = {
        "eval_quantiles": np.asarray(res["eval_quantiles"], dtype=np.float64),
        "eval_actual": np.asarray(ev.actual, dtype=np.float64),
        "eval_origin_unix": np.asarray(ev.origin_unix, dtype=np.int64),
        "best_epoch": np.array(int(res["metadata"]["best_epoch"]), dtype=np.int32),
        "meta_json": np.array(json.dumps(res["metadata"]), dtype=object),
    }
    if warm is not None and res["warmup_quantiles"] is not None:
        payload["warmup_quantiles"] = np.asarray(res["warmup_quantiles"], dtype=np.float64)
        payload["warmup_actual"] = np.asarray(warm.actual, dtype=np.float64)
        payload["warmup_origin_unix"] = np.asarray(warm.origin_unix, dtype=np.int64)

    _atomic_save_npz(out_path, **payload)
    dt = time.monotonic() - t0
    return f"DONE {job['job_id']} dev={job['device']} ep={res['metadata']['best_epoch']}/{res['metadata']['epochs_executed']} ({dt:.1f}s)"


def _run_jobs_multi_gpu(jobs: list[dict[str, Any]], devices: list[str]) -> None:
    pending = [j for j in jobs if not Path(j["out_path"]).is_file()]
    print(f"[Runner] total_jobs={len(jobs)}, already_cached={len(jobs) - len(pending)}, to_run={len(pending)} across devices={devices}", flush=True)
    if not pending:
        return
    # Schedule heavier backbones first (LPT) so lightweight jobs fill the tail without straggler idle GPUs
    bb_Cost = {"full": 0, "timexer": 1, "patchtst": 2, "gatets_adapter": 3, "mlp": 4, "dlinear": 5, "linear": 6}
    pending_sorted = sorted(pending, key=lambda j: (bb_Cost.get(str(j.get("backbone", "")), 3), str(j.get("job_id", ""))))

    if devices == ["cpu"] or len(devices) <= 1:
        dev = devices[0]
        t_run = time.monotonic()
        for idx, job in enumerate(pending_sorted, start=1):
            job_d = dict(job, device=dev)
            msg = _gpu_job_worker(job_d)
            elapsed = time.monotonic() - t_run
            print(f"[Job {idx}/{len(pending_sorted)}] {msg} | elapsed={elapsed:.1f}s", flush=True)
        return

    ctx = mp.get_context("spawn")
    pools = [(dev, ctx.Pool(processes=1)) for dev in devices]
    slot_q: queue.Queue[tuple[str, Any]] = queue.Queue()
    for slot in pools:
        slot_q.put(slot)

    def _dispatch_one(job: dict[str, Any]) -> str:
        dev, pool = slot_q.get()
        try:
            job_d = dict(job, device=dev)
            return pool.apply(_gpu_job_worker, (job_d,))
        finally:
            slot_q.put((dev, pool))

    t_run = time.monotonic()
    total = len(pending_sorted)
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(pools)) as ex:
            futs = [ex.submit(_dispatch_one, job) for job in pending_sorted]
            for done_idx, fut in enumerate(concurrent.futures.as_completed(futs), start=1):
                msg = fut.result()
                elapsed = time.monotonic() - t_run
                rate = elapsed / done_idx
                eta_m = (rate * (total - done_idx)) / 60.0
                print(f"[Job {done_idx}/{total}] {msg} | wall={elapsed:.1f}s eta={eta_m:.1f}m", flush=True)
    finally:
        for _, pool in pools:
            pool.close()
            pool.join()


def _score_slice(q: np.ndarray, actual: np.ndarray, origin_unix: np.ndarray, *, region: str, tag: str) -> dict[str, float]:
    q_s = np.sort(np.asarray(q, dtype=np.float64), axis=-1)
    art = make_prediction_artifact(
        actual=np.asarray(actual, dtype=np.float64),
        origin_unix=np.asarray(origin_unix, dtype=np.int64),
        target_time_unix=np.asarray(origin_unix, dtype=np.int64)[:, None] + np.arange(1, 25, dtype=np.int64)[None, :] * 3600,
        quantiles=q_s,
        point=q_s[..., 2],
        quantile_levels=QUANTILE_LEVELS,
        metadata={
            "protocol_id": "route3-dev-v1",
            "split": "dev",
            "region": region,
            "seed": 2026,
            "source": tag,
            "input_hash": tag,
            "sample_hash": tag,
            "preprocessing_hash": "route3",
            "prediction_space": "raw_rrp",
            "output_type": "quantile",
        },
    )
    sc = score_predictions(art)
    return {
        "qs": float(sc["quantile_score_proxy"]),
        "mae": float(sc["mae"]),
        "rmse": float(sc["rmse_pooled"]),
        "cov80": float(sc["coverage_80"]),
        "cov90": float(sc["coverage_90"]),
        "w80": float(sc["interval_width_80"]),
        "w90": float(sc["interval_width_90"]),
    }


def _per_origin_losses(q: np.ndarray, actual: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    qs = np.sort(np.asarray(q, dtype=np.float64), axis=-1)
    act = np.asarray(actual, dtype=np.float64)
    levels = np.asarray(QUANTILE_LEVELS, dtype=np.float64)
    err = act[..., None] - qs
    pb = 2.0 * np.maximum(levels * err, (levels - 1.0) * err)
    return np.mean(pb, axis=(1, 2)), np.mean(np.abs(qs[..., 2] - act), axis=1)


def _max_cov_worsen(cand_by_reg: dict[str, dict[str, float]], base_by_reg: dict[str, dict[str, float]]) -> float:
    worst = -1e9
    for reg in REGIONS:
        for key, nom in (("cov80", 0.80), ("cov90", 0.90)):
            worst = max(worst, abs(cand_by_reg[reg][key] - nom) - abs(base_by_reg[reg][key] - nom))
    return float(worst)


def _load_job_npz(path: Path) -> dict[str, Any]:
    assert_no_test_split_path(path)
    with np.load(path, allow_pickle=True) as z:
        out = {
            "eval_q": np.asarray(z["eval_q" if "eval_q" in z else "eval_quantiles"], dtype=np.float64),
            "eval_a": np.asarray(z["eval_actual"], dtype=np.float64),
            "eval_o": np.asarray(z["eval_origin_unix"], dtype=np.int64),
        }
        if "warmup_quantiles" in z:
            out["warm_q"] = np.asarray(z["warmup_quantiles"], dtype=np.float64)
            out["warm_a"] = np.asarray(z["warmup_actual"], dtype=np.float64)
            out["warm_o"] = np.asarray(z["warmup_origin_unix"], dtype=np.int64)
        return out


def _align_route1_trajectory(
    r1_npz: Path,
    warm_o: np.ndarray,
    eval_o: np.ndarray,
    r3_full_q: np.ndarray,
    r3_full_a: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Intersect [warmup + eval] origins between Route 1 trajectory and Route 3 trajectory."""
    assert_no_test_split_path(r1_npz)
    with np.load(r1_npz) as z:
        r1_q = np.asarray(z["quantiles"], dtype=np.float64)
        r1_a = np.asarray(z["actual"], dtype=np.float64)
        r1_o = np.asarray(z["origin_unix"], dtype=np.int64)
    r3_o = np.concatenate([warm_o, eval_o], axis=0)
    common, i1, i3 = np.intersect1d(r1_o, r3_o, assume_unique=True, return_indices=True)
    if not np.all(np.isin(eval_o, common)):
        raise RuntimeError(f"Route 1 trajectory {r1_npz} does not cover all Route 3 eval origins")
    if not np.allclose(r1_a[i1], r3_full_a[i3], atol=1e-6):
        raise AssertionError(f"Actual price mismatch between Route 1 {r1_npz} and Route 3")
    eval_mask = common >= int(eval_o[0])
    return r1_q[i1], r3_full_q[i3], r3_full_a[i3], common, eval_mask


def _render_markdown(results: dict[str, Any]) -> str:
    lines = [
        "# 路线 3 双制度开发验证与三路线集成结果：鲁棒局部归一化 + Predispatch 锚定（仅限 2023 年前）",
        "",
        f"**选型冻结 SHA256：** `{results['selection_frozen_sha256']}`  ",
        "**测试集接触：** 零（全流程通过 `assert_no_test_split_path` 强制拦截 `2023–2024` 测试路径）。",
        "",
    ]
    for bb in results["backbones"]:
        sel = results["stage1_selection"][bb]
        win = sel["R3_Winner"]
        lines += [
            f"## 底座 `{bb}`",
            f"### Stage 1 选型（`2020` + `2022H1`）：胜出 **`{win['name']}`**（strict={win['strict_feasible']}），`best_w_r1={sel.get('best_w_r1')}`",
            "| 候选配置 | `2020` QS | `2022H1` QS | 目标 `J` | 最大覆盖恶化 | 可行 |",
            "|---|---:|---:|---:|---:|---|",
            f"| `GlobalZ` | {sel['baseline']['2020']['qs']:.4f} | {sel['baseline']['2022H1']['qs']:.4f} | 1.0000 | +0.00% | 基线 |",
        ]
        for rec in sel["all_candidates"]:
            lines.append(
                f"| `{rec['name']}` | {rec['macro_qs_2020']:.4f} | {rec['macro_qs_2022H1']:.4f} | "
                f"{rec['objective']:.4f} | {rec['max_cov_worsen']*100:+.2f}% | {'YES' if rec['feasible'] else 'NO'} |"
            )

        s21 = results["stage2_2021"][bb]
        s22 = results["stage2_2022H2"][bb]
        lines += [
            "",
            f"### Stage 2 `2021` 常态折（`{bb}`）",
            "| 方法 | 校准器 | 宏 QS | 宏 MAE | 80% / 90% 覆盖率 |",
            "|---|---|---:|---:|---:|",
        ]
        for arm in s21:
            for cal in ("Identity", "R28", "LS-CQR", "LS-ACI"):
                if cal in s21[arm]:
                    m = s21[arm][cal]["macro"]
                    lines.append(
                        f"| `{arm}` | `{cal}` | {m['qs']:.4f} | {m['mae']:.2f} | "
                        f"{m['cov80']*100:.2f}% / {m['cov90']*100:.2f}% |"
                    )

        lines += [
            "",
            f"### Stage 2 `2022H2` 危机折（`{bb}`，3 种子 `[2026, 2027, 2028]`）",
            "| 方法 | 校准器 | 宏 QS ± SD | 宏 MAE ± SD | 80% / 90% 覆盖率 | NSW1 / QLD1 / TAS1 QS |",
            "|---|---|---:|---:|---:|---|",
        ]
        for arm in s22:
            for cal in ("Identity", "R28", "LS-CQR", "LS-ACI"):
                if cal in s22[arm]:
                    m, sd, byr = s22[arm][cal]["macro"], s22[arm][cal]["macro_sd"], s22[arm][cal]["by_region_qs"]
                    lines.append(
                        f"| `{arm}` | `{cal}` | {m['qs_mean']:.4f} ± {sd['qs_std']:.2f} | "
                        f"{m['mae_mean']:.2f} ± {sd['mae_std']:.2f} | {m['cov80_mean']*100:.2f}% / {m['cov90_mean']*100:.2f}% | "
                        f"{byr['NSW1']:.2f} / {byr['QLD1']:.2f} / {byr['TAS1']:.2f} |"
                    )
        lines.append("")

    if results.get("bootstrap_comparisons"):
        lines += [
            "## Bootstrap 成对对比（7 天块自助法 `B=2000, seed=2026`）",
            "| 折 | 对比项 | ΔQS [95% CI] | ΔMAE [95% CI] |",
            "|---|---|---|---|",
        ]
        for cid, boot in results["bootstrap_comparisons"].items():
            q, ma = boot["qs_diff"], boot["mae_diff"]
            lines.append(
                f"| `{boot['fold']}` | `{cid}` | {q['mean_diff']:+.4f} [{q['ci_low']:+.4f}, {q['ci_high']:+.4f}] | "
                f"{ma['mean_diff']:+.4f} [{ma['ci_low']:+.4f}, {ma['ci_high']:+.4f}] |"
            )

    lines += ["", "## 门槛汇总"]
    for gk, gv in results.get("gates", {}).items():
        lines.append(f"- **`{gk}`**: `{json.dumps(gv, ensure_ascii=False)}`")
    return "\n".join(lines) + "\n"


def _write_markdown_report(results: dict[str, Any]) -> None:
    assert_no_test_split_path(RESULT_MD_PATH)
    RESULT_MD_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = RESULT_MD_PATH.with_suffix(".md.tmp")
    tmp.write_text(_render_markdown(results))
    tmp.replace(RESULT_MD_PATH)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbones", nargs="+", default=["dlinear", "patchtst"], choices=SUPPORTED_BACKBONES)
    parser.add_argument("--gpus", nargs="*", type=int, default=[0, 1, 2, 7])
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--stage", default="all", choices=("all", "dry-run", "stage1", "stage2", "render-only"))
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    assert_no_test_split_path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.stage == "render-only":
        res = json.loads((out_dir / "results.json").read_text())
        _write_markdown_report(res)
        print(f"Re-rendered {RESULT_MD_PATH}", flush=True)
        return

    assert_no_test_split_path(CONFIG_PATH)
    assert_no_test_split_path(ROUTE2_FROZEN_PATH)
    route2_frozen = json.loads(ROUTE2_FROZEN_PATH.read_text())
    cqr_params = dict(route2_frozen["ls_cqr"]["winner_params"])
    aci_params = dict(route2_frozen["ls_aci"]["winner_params"])
    arch_params, arch_prov = _load_backbone_params(args.backbones)

    import torch

    if args.cpu or not torch.cuda.is_available() or not args.gpus:
        devices = ["cpu"]
    else:
        devices = [f"cuda:{gid}" for gid in args.gpus if gid < torch.cuda.device_count()]
        if not devices:
            devices = ["cuda:0"]

    r1_s1_avail = all(
        (ROUTE1_PREDS_DIR / "stage1" / f"{r}_{f}_roll42_balanced.npz").is_file()
        for r in REGIONS
        for f in ("2020", "2022H1")
    )
    r1_s2_avail = all(
        (ROUTE1_PREDS_DIR / "stage2" / f"{r}_2021_s2026_roll42_balanced.npz").is_file()
        and (ROUTE1_PREDS_DIR / "stage2" / f"{r}_2022H2_s{2026 if r == 'NSW1' else s}_roll42_balanced.npz").is_file()
        for r in REGIONS
        for s in SEEDS
    )

    n_s1 = len(args.backbones) * len(REGIONS) * 2 * (1 + len(STAGE1_CANDIDATES))
    n_s2 = len(args.backbones) * len(REGIONS) * 2 * (1 + len(SEEDS))

    if args.stage == "dry-run":
        print(
            json.dumps(
                {
                    "status": "DRY_RUN_OK",
                    "backbones": list(args.backbones),
                    "devices": devices,
                    "cuda_device_count": int(torch.cuda.device_count()),
                    "stage1_jobs": n_s1,
                    "stage2_jobs": n_s2,
                    "route1_stage1_preds_available": r1_s1_avail,
                    "route1_stage2_preds_available": r1_s2_avail,
                    "route2_frozen_loaded": True,
                    "out_dir": str(out_dir),
                },
                indent=2,
            ),
            flush=True,
        )
        return

    t_start = time.monotonic()
    split_manifest = _prepare_all_split_caches(out_dir / "split_cache")

    # ---- Stage 1 ----
    s1_jobs: list[dict[str, Any]] = []
    s1_arms: list[tuple[str, dict[str, Any] | None]] = [("GlobalZ", None)] + list(STAGE1_CANDIDATES.items())
    for bb in args.backbones:
        for reg in REGIONS:
            for fold in ("2020", "2022H1"):
                spaths = {k: str(v) for k, v in split_manifest[(reg, fold)].items()}
                for arm_name, r3p in s1_arms:
                    out_npz = out_dir / "preds" / "stage1" / bb / f"{reg}_{fold}_{arm_name}.npz"
                    s1_jobs.append(
                        {
                            "job_id": f"s1/{bb}/{reg}/{fold}/{arm_name}",
                            "backbone": bb,
                            "region": reg,
                            "fold": fold,
                            "arm": arm_name,
                            "seed": 2026,
                            "epochs": args.epochs,
                            "patience": args.patience,
                            "batch_size": args.batch_size,
                            "arch_params": arch_params[(reg, bb)],
                            "route3_params": r3p,
                            "split_paths": spaths,
                            "out_path": str(out_npz),
                        }
                    )

    if args.stage in ("all", "stage1"):
        _run_jobs_multi_gpu(s1_jobs, devices)

    stage1_selection: dict[str, Any] = {}
    for bb in args.backbones:
        arm_metrics: dict[str, dict[str, Any]] = {name: {} for name, _ in s1_arms}
        for arm_name, _ in s1_arms:
            for fold in ("2020", "2022H1"):
                by_reg = {}
                for reg in REGIONS:
                    d = _load_job_npz(out_dir / "preds" / "stage1" / bb / f"{reg}_{fold}_{arm_name}.npz")
                    by_reg[reg] = _score_slice(d["eval_q"], d["eval_a"], d["eval_o"], region=reg, tag=f"{bb}_{arm_name}_{fold}")
                arm_metrics[arm_name][fold] = {
                    "macro": {k: float(np.mean([by_reg[r][k] for r in REGIONS])) for k in by_reg["NSW1"]},
                    "by_region": by_reg,
                }

        b20, b22 = arm_metrics["GlobalZ"]["2020"], arm_metrics["GlobalZ"]["2022H1"]
        records = []
        for cand_name in STAGE1_CANDIDATES:
            m20, m22 = arm_metrics[cand_name]["2020"], arm_metrics[cand_name]["2022H1"]
            r20 = m20["macro"]["qs"] / b20["macro"]["qs"]
            r22 = m22["macro"]["qs"] / b22["macro"]["qs"]
            obj = 0.5 * r20 + 0.5 * r22
            max_w = max(_max_cov_worsen(m20["by_region"], b20["by_region"]), _max_cov_worsen(m22["by_region"], b22["by_region"]))
            feas = (r20 <= 1.005) and (max_w <= 0.015)
            viol = max(0.0, r20 - 1.005, max_w - 0.015)
            records.append(
                {
                    "name": cand_name,
                    "params": STAGE1_CANDIDATES[cand_name],
                    "macro_qs_2020": m20["macro"]["qs"],
                    "macro_qs_2022H1": m22["macro"]["qs"],
                    "ratio_2020": float(r20),
                    "ratio_2022H1": float(r22),
                    "objective": float(obj),
                    "max_cov_worsen": float(max_w),
                    "feasible": bool(feas),
                    "violation": float(viol),
                }
            )
        feas_list = [r for r in records if r["feasible"]]
        if feas_list:
            winner = min(feas_list, key=lambda r: (r["objective"], r["name"]))
            strict_feas = True
        else:
            winner = min(records, key=lambda r: (r["violation"], r["objective"], r["name"]))
            strict_feas = False

        # Stage-1 frozen Route 1 + Route 3 convex blend weight
        best_w_r1 = 1.0
        blend_table: list[dict[str, Any]] = []
        if r1_s1_avail:
            wname = winner["name"]
            for w_r1 in BLEND_GRID:
                fold_qs = {}
                for fold in ("2020", "2022H1"):
                    reg_qs = []
                    for reg in REGIONS:
                        r3d = _load_job_npz(out_dir / "preds" / "stage1" / bb / f"{reg}_{fold}_{wname}.npz")
                        with np.load(ROUTE1_PREDS_DIR / "stage1" / f"{reg}_{fold}_roll42_balanced.npz") as z1:
                            r1_q = np.asarray(z1["quantiles"], dtype=np.float64)
                            r1_o = np.asarray(z1["origin_unix"], dtype=np.int64)
                        assert np.array_equal(r1_o, r3d["eval_o"]), f"Stage1 origin mismatch for {reg}/{fold}"
                        q_blend = w_r1 * r1_q + (1.0 - w_r1) * r3d["eval_q"]
                        reg_qs.append(_score_slice(q_blend, r3d["eval_a"], r3d["eval_o"], region=reg, tag=f"blend_{w_r1}")["qs"])
                    fold_qs[fold] = float(np.mean(reg_qs))
                blend_table.append({"w_r1": w_r1, "qs_2020": fold_qs["2020"], "qs_2022H1": fold_qs["2022H1"], "sum_qs": fold_qs["2020"] + fold_qs["2022H1"]})
            best_b = min(blend_table, key=lambda row: 0.5 * (row["qs_2020"] / b20["macro"]["qs"]) + 0.5 * (row["qs_2022H1"] / b22["macro"]["qs"]))
            best_w_r1 = float(best_b["w_r1"])

        stage1_selection[bb] = {
            "baseline": {"2020": b20["macro"], "2022H1": b22["macro"]},
            "R3_Winner": {
                "name": winner["name"],
                "params": winner["params"],
                "strict_feasible": strict_feas,
                "feasible_count": len(feas_list),
                "metrics": winner,
            },
            "best_w_r1": best_w_r1,
            "blend_stage1": blend_table,
            "all_candidates": records,
        }

    sel_text = json.dumps(stage1_selection, indent=2, allow_nan=False) + "\n"
    sel_sha = hashlib.sha256(sel_text.encode("utf-8")).hexdigest()
    _atomic_write_json(out_dir / "selection_frozen.json", stage1_selection)
    _atomic_write_json(DOCS_FROZEN_PATH, stage1_selection)
    print(f"[Stage 1 Frozen sha={sel_sha[:12]}] winners={{bb: stage1_selection[bb]['R3_Winner']['name'] for bb in args.backbones}}", flush=True)

    if args.stage == "stage1":
        return

    # ---- Stage 2 ----
    s2_jobs: list[dict[str, Any]] = []
    for bb in args.backbones:
        win = stage1_selection[bb]["R3_Winner"]
        s2_arms = [("GlobalZ", None), (win["name"], win["params"])]
        for reg in REGIONS:
            for fold, f_seeds in (("2021", (2026,)), ("2022H2", SEEDS)):
                spaths = {k: str(v) for k, v in split_manifest[(reg, fold)].items()}
                for seed in f_seeds:
                    for arm_name, r3p in s2_arms:
                        out_npz = out_dir / "preds" / "stage2" / bb / f"{reg}_{fold}_s{seed}_{arm_name}.npz"
                        s2_jobs.append(
                            {
                                "job_id": f"s2/{bb}/{reg}/{fold}/s{seed}/{arm_name}",
                                "backbone": bb,
                                "region": reg,
                                "fold": fold,
                                "arm": arm_name,
                                "seed": seed,
                                "epochs": args.epochs,
                                "patience": args.patience,
                                "batch_size": args.batch_size,
                                "arch_params": arch_params[(reg, bb)],
                                "route3_params": r3p,
                                "split_paths": spaths,
                                "out_path": str(out_npz),
                            }
                        )

    _run_jobs_multi_gpu(s2_jobs, devices)

    cal_names = ("Identity", "R28", "LS-CQR", "LS-ACI")
    stage2_2021: dict[str, Any] = {}
    stage2_2022h2: dict[str, Any] = {}
    boot_comps: dict[str, Any] = {}
    gates: dict[str, Any] = {}

    for bb in args.backbones:
        wname = stage1_selection[bb]["R3_Winner"]["name"]
        w_r1 = float(stage1_selection[bb]["best_w_r1"])
        arms_eval = ["GlobalZ", wname]
        if r1_s2_avail:
            arms_eval.append(f"Unified(w={w_r1:.2f})")

        # Score 2021
        s21_bb: dict[str, Any] = {a: {c: {"by_region": {}} for c in cal_names} for a in arms_eval}
        loss21: dict[str, dict[str, dict[str, tuple[np.ndarray, np.ndarray]]]] = {a: {c: {} for c in cal_names} for a in arms_eval}
        orig21: dict[str, np.ndarray] = {}
        for reg in REGIONS:
            d_base = _load_job_npz(out_dir / "preds" / "stage2" / bb / f"{reg}_2021_s2026_GlobalZ.npz")
            d_r3 = _load_job_npz(out_dir / "preds" / "stage2" / bb / f"{reg}_2021_s2026_{wname}.npz")
            orig21[reg] = d_r3["eval_o"]
            for arm_key, raw in (("GlobalZ", d_base), (wname, d_r3)):
                full_q = np.concatenate([raw["warm_q"], raw["eval_q"]], axis=0)
                full_a = np.concatenate([raw["warm_a"], raw["eval_a"]], axis=0)
                full_o = np.concatenate([raw["warm_o"], raw["eval_o"]], axis=0)
                n_w = len(raw["warm_o"])
                for cname, q_cal in (
                    ("Identity", calibrate_trajectory_identity(full_q, full_a, full_o)[n_w:]),
                    ("R28", calibrate_trajectory_r28(full_q, full_a, full_o)[n_w:]),
                    ("LS-CQR", calibrate_trajectory_ls_cqr(full_q, full_a, full_o, **cqr_params)[0][n_w:]),
                    ("LS-ACI", calibrate_trajectory_ls_aci(full_q, full_a, full_o, **aci_params)[0][n_w:]),
                ):
                    s21_bb[arm_key][cname]["by_region"][reg] = _score_slice(q_cal, raw["eval_a"], raw["eval_o"], region=reg, tag=f"{bb}_{arm_key}_{cname}_21")
                    loss21[arm_key][cname][reg] = _per_origin_losses(q_cal, raw["eval_a"])

            if r1_s2_avail:
                r3_fq = np.concatenate([d_r3["warm_q"], d_r3["eval_q"]], axis=0)
                r3_fa = np.concatenate([d_r3["warm_a"], d_r3["eval_a"]], axis=0)
                r1_q, r3_q, com_a, com_o, ev_mask = _align_route1_trajectory(
                    ROUTE1_PREDS_DIR / "stage2" / f"{reg}_2021_s2026_roll42_balanced.npz",
                    d_r3["warm_o"], d_r3["eval_o"], r3_fq, r3_fa,
                )
                u_q = np.sort(w_r1 * r1_q + (1.0 - w_r1) * r3_q, axis=-1)
                for cname, q_cal in (
                    ("Identity", calibrate_trajectory_identity(u_q, com_a, com_o)[ev_mask]),
                    ("R28", calibrate_trajectory_r28(u_q, com_a, com_o)[ev_mask]),
                    ("LS-CQR", calibrate_trajectory_ls_cqr(u_q, com_a, com_o, **cqr_params)[0][ev_mask]),
                    ("LS-ACI", calibrate_trajectory_ls_aci(u_q, com_a, com_o, **aci_params)[0][ev_mask]),
                ):
                    s21_bb[arms_eval[-1]][cname]["by_region"][reg] = _score_slice(q_cal, com_a[ev_mask], com_o[ev_mask], region=reg, tag=f"{bb}_uni_{cname}_21")
                    loss21[arms_eval[-1]][cname][reg] = _per_origin_losses(q_cal, com_a[ev_mask])

        for a in arms_eval:
            for c in cal_names:
                br = s21_bb[a][c]["by_region"]
                s21_bb[a][c]["macro"] = {k: float(np.mean([br[r][k] for r in REGIONS])) for k in br["NSW1"]}
        stage2_2021[bb] = s21_bb

        # Score 2022H2 (3 seeds)
        s22_bb: dict[str, Any] = {}
        loss22: dict[str, dict[str, dict[str, dict[int, tuple[np.ndarray, np.ndarray]]]]] = {
            a: {c: {r: {} for r in REGIONS} for c in cal_names} for a in arms_eval
        }
        orig22: dict[str, np.ndarray] = {}
        by_reg_seed_all: dict[str, dict[str, dict[str, list[dict[str, float]]]]] = {
            a: {c: {r: [] for r in REGIONS} for c in cal_names} for a in arms_eval
        }
        for reg in REGIONS:
            for seed in SEEDS:
                d_base = _load_job_npz(out_dir / "preds" / "stage2" / bb / f"{reg}_2022H2_s{seed}_GlobalZ.npz")
                d_r3 = _load_job_npz(out_dir / "preds" / "stage2" / bb / f"{reg}_2022H2_s{seed}_{wname}.npz")
                orig22[reg] = d_r3["eval_o"]
                for arm_key, raw in (("GlobalZ", d_base), (wname, d_r3)):
                    full_q = np.concatenate([raw["warm_q"], raw["eval_q"]], axis=0)
                    full_a = np.concatenate([raw["warm_a"], raw["eval_a"]], axis=0)
                    full_o = np.concatenate([raw["warm_o"], raw["eval_o"]], axis=0)
                    n_w = len(raw["warm_o"])
                    for cname, q_cal in (
                        ("Identity", calibrate_trajectory_identity(full_q, full_a, full_o)[n_w:]),
                        ("R28", calibrate_trajectory_r28(full_q, full_a, full_o)[n_w:]),
                        ("LS-CQR", calibrate_trajectory_ls_cqr(full_q, full_a, full_o, **cqr_params)[0][n_w:]),
                        ("LS-ACI", calibrate_trajectory_ls_aci(full_q, full_a, full_o, **aci_params)[0][n_w:]),
                    ):
                        by_reg_seed_all[arm_key][cname][reg].append(_score_slice(q_cal, raw["eval_a"], raw["eval_o"], region=reg, tag=f"{bb}_{arm_key}_{cname}_s{seed}"))
                        loss22[arm_key][cname][reg][seed] = _per_origin_losses(q_cal, raw["eval_a"])

                if r1_s2_avail:
                    r1_seed = 2026 if reg == "NSW1" else seed
                    r3_fq = np.concatenate([d_r3["warm_q"], d_r3["eval_q"]], axis=0)
                    r3_fa = np.concatenate([d_r3["warm_a"], d_r3["eval_a"]], axis=0)
                    r1_q, r3_q, com_a, com_o, ev_mask = _align_route1_trajectory(
                        ROUTE1_PREDS_DIR / "stage2" / f"{reg}_2022H2_s{r1_seed}_roll42_balanced.npz",
                        d_r3["warm_o"], d_r3["eval_o"], r3_fq, r3_fa,
                    )
                    u_q = np.sort(w_r1 * r1_q + (1.0 - w_r1) * r3_q, axis=-1)
                    for cname, q_cal in (
                        ("Identity", calibrate_trajectory_identity(u_q, com_a, com_o)[ev_mask]),
                        ("R28", calibrate_trajectory_r28(u_q, com_a, com_o)[ev_mask]),
                        ("LS-CQR", calibrate_trajectory_ls_cqr(u_q, com_a, com_o, **cqr_params)[0][ev_mask]),
                        ("LS-ACI", calibrate_trajectory_ls_aci(u_q, com_a, com_o, **aci_params)[0][ev_mask]),
                    ):
                        by_reg_seed_all[arms_eval[-1]][cname][reg].append(_score_slice(q_cal, com_a[ev_mask], com_o[ev_mask], region=reg, tag=f"{bb}_uni_{cname}_s{seed}"))
                        loss22[arms_eval[-1]][cname][reg][seed] = _per_origin_losses(q_cal, com_a[ev_mask])
                    r1_aci = calibrate_trajectory_ls_aci(r1_q, com_a, com_o, **aci_params)[0][ev_mask]
                    loss22.setdefault("Route1_roll42_balanced", {"LS-ACI": {r: {} for r in REGIONS}})["LS-ACI"][reg][seed] = _per_origin_losses(r1_aci, com_a[ev_mask])

        for arm_key in arms_eval:
            s22_bb[arm_key] = {}
            for cname in cal_names:
                per_seed_macro = [
                    {k: float(np.mean([by_reg_seed_all[arm_key][cname][r][s_idx][k] for r in REGIONS])) for k in ("qs", "mae", "rmse", "cov80", "cov90", "w80", "w90")}
                    for s_idx in range(len(SEEDS))
                ]
                s22_bb[arm_key][cname] = {
                    "macro": {f"{k}_mean": float(np.mean([pm[k] for pm in per_seed_macro])) for k in per_seed_macro[0]},
                    "macro_sd": {f"{k}_std": float(np.std([pm[k] for pm in per_seed_macro], ddof=1)) for k in ("qs", "mae")},
                    "by_region_qs": {r: float(np.mean([by_reg_seed_all[arm_key][cname][r][s_idx]["qs"] for s_idx in range(len(SEEDS))])) for r in REGIONS},
                    "by_region_cov": {
                        r: {
                            "cov80": float(np.mean([by_reg_seed_all[arm_key][cname][r][s_idx]["cov80"] for s_idx in range(len(SEEDS))])),
                            "cov90": float(np.mean([by_reg_seed_all[arm_key][cname][r][s_idx]["cov90"] for s_idx in range(len(SEEDS))])),
                        }
                        for r in REGIONS
                    },
                }
        stage2_2022h2[bb] = s22_bb

        # Paired block bootstrap comparisons & Gates
        def _mean3(arm_k: str, cal_k: str) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
            return (
                {r: np.mean([loss22[arm_k][cal_k][r][s][0] for s in SEEDS], axis=0) for r in REGIONS},
                {r: np.mean([loss22[arm_k][cal_k][r][s][1] for s in SEEDS], axis=0) for r in REGIONS},
            )

        for cid, (ca, cc), (ra, rc) in (
            (f"{bb}:{wname}+Identity_vs_GlobalZ+Identity", (wname, "Identity"), ("GlobalZ", "Identity")),
            (f"{bb}:{wname}+LS-ACI_vs_GlobalZ+LS-ACI", (wname, "LS-ACI"), ("GlobalZ", "LS-ACI")),
            (f"{bb}:{wname}+LS-ACI_vs_{wname}+Identity", (wname, "LS-ACI"), (wname, "Identity")),
        ):
            c_q, c_m = _mean3(ca, cc)
            r_q, r_m = _mean3(ra, rc)
            boot_comps[cid] = {
                "fold": "2022H2",
                "qs_diff": paired_block_bootstrap_ci(c_q, r_q, orig22, block_days=7, n_boot=2000, seed=2026),
                "mae_diff": paired_block_bootstrap_ci(c_m, r_m, orig22, block_days=7, n_boot=2000, seed=2026),
            }

        b_q22, b_m22 = _mean3(wname, "Identity")
        g_q22, g_m22 = _mean3("GlobalZ", "Identity")
        ci_q_standalone = paired_block_bootstrap_ci(b_q22, g_q22, orig22, block_days=7, n_boot=2000, seed=2026)
        ci_m_standalone = paired_block_bootstrap_ci(b_m22, g_m22, orig22, block_days=7, n_boot=2000, seed=2026)
        s_q22, s_m22 = _mean3(wname, "LS-ACI")
        gs_q22, gs_m22 = _mean3("GlobalZ", "LS-ACI")
        ci_q_stack = paired_block_bootstrap_ci(s_q22, gs_q22, orig22, block_days=7, n_boot=2000, seed=2026)

        gates[f"{bb}:R3_Standalone"] = {
            "R3-G1_2022H2_gain": bool(ci_q_standalone["ci_high"] < 0.0 and ci_m_standalone["ci_high"] < 0.0),
            "R3-G2_2021_safety": bool(
                s21_bb[wname]["Identity"]["macro"]["qs"] <= 1.005 * s21_bb["GlobalZ"]["Identity"]["macro"]["qs"]
                and max(s21_bb[wname]["Identity"]["by_region"][r]["qs"] / s21_bb["GlobalZ"]["Identity"]["by_region"][r]["qs"] for r in REGIONS) <= 1.010
            ),
            "R3-G3_cov": bool(
                _max_cov_worsen(s21_bb[wname]["Identity"]["by_region"], s21_bb["GlobalZ"]["Identity"]["by_region"]) <= 0.010
                and _max_cov_worsen(s22_bb[wname]["Identity"]["by_region_cov"], s22_bb["GlobalZ"]["Identity"]["by_region_cov"]) <= 0.010
            ),
        }
        gates[f"{bb}:R3+LS-ACI"] = {
            "S3-G1_net_gain_vs_GlobalZ+ACI": bool(s22_bb[wname]["LS-ACI"]["macro"]["qs_mean"] < s22_bb["GlobalZ"]["LS-ACI"]["macro"]["qs_mean"] and ci_q_stack["ci_high"] < 0.0),
            "S3-G2_2021_safety": bool(s21_bb[wname]["LS-ACI"]["macro"]["qs"] <= 1.005 * s21_bb["GlobalZ"]["LS-ACI"]["macro"]["qs"]),
            "S3-G3_cov_vs_GlobalZ": bool(
                _max_cov_worsen(s21_bb[wname]["LS-ACI"]["by_region"], s21_bb["GlobalZ"]["Identity"]["by_region"]) <= 0.010
                and _max_cov_worsen(s22_bb[wname]["LS-ACI"]["by_region_cov"], s22_bb["GlobalZ"]["Identity"]["by_region_cov"]) <= 0.010
            ),
        }
        if r1_s2_avail:
            u_arm = arms_eval[-1]
            u_q22, u_m22 = _mean3(u_arm, "LS-ACI")
            r1_q22, r1_m22 = _mean3("Route1_roll42_balanced", "LS-ACI")
            ci_uni = paired_block_bootstrap_ci(u_q22, r1_q22, orig22, block_days=7, n_boot=2000, seed=2026)
            ci_uni_m = paired_block_bootstrap_ci(u_m22, r1_m22, orig22, block_days=7, n_boot=2000, seed=2026)
            boot_comps[f"{bb}:{u_arm}+LS-ACI_vs_Route1+LS-ACI"] = {
                "fold": "2022H2",
                "qs_diff": ci_uni,
                "mae_diff": ci_uni_m,
            }
            gates[f"{bb}:Unified_R1+R3+R2"] = {
                "U-G1_2022H2_vs_Route1+ACI": bool(ci_uni["ci_high"] < 0.0),
                "U-G2_2021_safety": bool(s21_bb[u_arm]["LS-ACI"]["macro"]["qs"] <= 1.005 * s21_bb["GlobalZ"]["Identity"]["macro"]["qs"]),
                "U-G3_cov_preservation": bool(
                    _max_cov_worsen(s21_bb[u_arm]["LS-ACI"]["by_region"], s21_bb["GlobalZ"]["Identity"]["by_region"]) <= 0.010
                    and _max_cov_worsen(s22_bb[u_arm]["LS-ACI"]["by_region_cov"], s22_bb["GlobalZ"]["Identity"]["by_region_cov"]) <= 0.010
                ),
            }

    results = {
        "protocol": "route3-dev-v1",
        "selection_frozen_sha256": sel_sha,
        "backbones": list(args.backbones),
        "arch_provenance": arch_prov,
        "route2_frozen_params": {"ls_cqr": cqr_params, "ls_aci": aci_params},
        "stage1_selection": stage1_selection,
        "stage2_2021": stage2_2021,
        "stage2_2022H2": stage2_2022h2,
        "bootstrap_comparisons": boot_comps,
        "gates": gates,
        "elapsed_seconds": time.monotonic() - t_start,
    }
    _atomic_write_json(out_dir / "results.json", results)
    _write_markdown_report(results)
    print(f"[DONE] Route 3 validation finished in {(time.monotonic() - t_start)/60.0:.1f} min -> {RESULT_MD_PATH}", flush=True)


if __name__ == "__main__":
    main()
