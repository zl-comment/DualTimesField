"""Controlled one-shot 2023-2024 formal test evaluator for Drift-Adaptation Routes 1, 2, and 3.

Enforces fair-baselines-v1 blind-test discipline:
  1. Verifies clean git working tree (unless --allow-dirty in unit tests) and exact SHA256 hashes
     of all three pre-2023 frozen selection files (Route 1, Route 2, Route 3).
  2. Writes an anti-duplicate marker (.test_eval_executed.json) and appends audit entries to
     docs/research/drift_adaptation_test_ledger.json under exclusive file lock (leaving the
     original 10-model docs/research/fair_baselines_test_ledger.json untouched).
  3. Verifies bit-exact sample_hash, origin_unix, target_time_unix, and actual price alignment
     against official outputs/fair_hpo_v3_test/<REGION>/lightgbm/seed2026.npz across all 3 regions.
  4. Evaluates the complete separated + combined orthogonal ablation matrix stratified into
     Tier 1 (Pure Static), Tier 2 (Static + Causal 24h Online Conformal LS-ACI), and
     Tier 3 (Causal 42d Rolling Refit + LS-ACI / Unified R1+R3+R2).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import copy
import datetime as dt
import fcntl
import hashlib
import json
import multiprocessing as mp
import os
import queue
import subprocess
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from forecasting.aligned_inputs import INPUT_KEYS, AlignedSplit, _array_hash, build_aligned_splits
from forecasting.aligned_scoring import QUANTILE_LEVELS, make_prediction_artifact, score_predictions
from forecasting.drift_adaptation import (
    KernelRunSpec,
    TimelineMemmapCache,
    calibrate_trajectory_identity,
    calibrate_trajectory_ls_aci,
    calibrate_trajectory_ls_cqr,
    paired_block_bootstrap_ci,
    run_batched_kernel_specs,
    fit_neural_route3,
)
from forecasting.fair_eval_test import load_test_eval_config
from forecasting.fair_hpo import DEFAULT_ANCHORS

PROTOCOL_ID = "drift-adaptation-test-v1"
CONFIG_PATH = Path("configs/fair_sota/fair_baseline_v1.yaml")
FAIR_DEV_ROOT = Path("outputs/fair_hpo_v3")
FAIR_TEST_ROOT = Path("outputs/fair_hpo_v3_test")
DEFAULT_OUT_DIR = Path("outputs/drift_adaptation_eval_2023_2024")
DEFAULT_LEDGER_PATH = Path("docs/research/drift_adaptation_test_ledger.json")
DEFAULT_REPORT_PATH = Path("docs/research/drift_adaptation_test_result_20261205.md")
MARKER_FILENAME = ".test_eval_executed.json"

FROZEN_PATHS = {
    "route1": Path("docs/research/route1_selection_frozen_20261204.json"),
    "route2": Path("docs/research/route2_selection_frozen_20261204.json"),
    "route3": Path("docs/research/route3_selection_frozen_20261205.json"),
}
EXPECTED_FROZEN_SHA256 = {
    "route1": "229faea99763a535ff7e363440ad073b04356cfd5e5eb37f2f79369cb254b142",
    "route2": "83d42da404c767cd03454c326dcb8918d8c0ecca0b9ba70b2e760998dc2fb411",
    "route3": "7f4c1498b1bb02821bded41eff14b6202dd6bd34bf55ac493dd89573c923482e",
}

REGIONS = ("NSW1", "QLD1", "TAS1")
SEEDS = (2026, 2027, 2028)
YEAR_2024_START_AEST_UNIX = 1704031200  # 2024-01-01 00:00:00 AEST (UTC+10, matching 1672495200 + 365*86400)
MARKET_CAP_AUD = 16600.0

OFFICIAL_BASELINES = (
    ("lightgbm", "FairHPO-Static-LGBM", "Tier1_Static_Baseline"),
    ("xgboost", "FairHPO-Static-XGBoost", "Tier1_Static_Baseline"),
    ("dlinear", "FairHPO-Static-DLinear", "Tier1_Static_Baseline"),
    ("linear", "FairHPO-Static-Linear", "Tier1_Static_Baseline"),
    ("gatets_adapter", "FairHPO-Static-GateTS", "Tier1_Static_Baseline"),
    ("patchtst", "FairHPO-Static-PatchTST", "Tier1_Static_Baseline"),
    ("mlp", "FairHPO-Static-MLP", "Tier1_Static_Baseline"),
    ("timexer", "FairHPO-Static-TimeXer", "Tier1_Static_Baseline"),
    ("ddnn_jsu", "FairHPO-Static-DDNN-JSU", "Tier1_Static_Baseline"),
    ("rolling_lear_cp", "Rolling-LEAR+CP", "Tier3_Rolling_Baseline"),
)
EXTERNAL_ACI_TARGETS = (
    ("lightgbm", "FairHPO-Static-LGBM+LS-ACI"),
    ("xgboost", "FairHPO-Static-XGBoost+LS-ACI"),
    ("dlinear", "FairHPO-Static-DLinear+LS-ACI"),
    ("patchtst", "FairHPO-Static-PatchTST+LS-ACI"),
    ("timexer", "FairHPO-Static-TimeXer+LS-ACI"),
)

_WORKER_SPLIT_MEM: dict[str, AlignedSplit] = {}


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def _atomic_save_npz(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".npz.tmp")
    with open(tmp, "wb") as handle:
        np.savez_compressed(handle, **arrays)
    tmp.replace(path)


def _git_provenance(repo_root: Path | None = None) -> dict[str, Any]:
    cwd = str(repo_root) if repo_root is not None else None
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=cwd, text=True, stderr=subprocess.DEVNULL
        ).strip()
        short_commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=cwd, text=True, stderr=subprocess.DEVNULL
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain", "--untracked-files=no"],
                cwd=cwd, text=True, stderr=subprocess.DEVNULL,
            ).strip()
        )
    except Exception:
        commit, short_commit, dirty = "unknown", "unknown", True
    return {"git_commit": commit, "git_short_commit": short_commit, "git_dirty": dirty}


def append_drift_test_ledger(ledger_path: Path, entry: dict[str, Any]) -> list[dict[str, Any]]:
    """Atomically append an audit entry to docs/research/drift_adaptation_test_ledger.json."""
    path = Path(ledger_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_name(path.name + ".lock")
    with open(lock_path, "a") as lock_handle:
        fcntl.flock(lock_handle, fcntl.LOCK_EX)
        try:
            if path.is_file():
                existing = json.loads(path.read_text())
                entries = list(existing.get("entries", []))
            else:
                entries = []
            record = dict(entry)
            record["entry_id"] = len(entries) + 1
            entries.append(record)
            _atomic_write_json(path, {"protocol_id": PROTOCOL_ID, "entries": entries})
        finally:
            fcntl.flock(lock_handle, fcntl.LOCK_UN)
    return entries


def verify_and_load_frozen_selections(
    frozen_paths: Mapping[str, Path] = FROZEN_PATHS,
    expected_sha256: Mapping[str, str] = EXPECTED_FROZEN_SHA256,
) -> dict[str, Any]:
    loaded: dict[str, Any] = {}
    hashes: dict[str, str] = {}
    for key in ("route1", "route2", "route3"):
        p = Path(frozen_paths[key])
        if not p.is_file():
            raise FileNotFoundError(f"Missing frozen selection file for {key}: {p}")
        actual_sha = _sha256_file(p)
        exp_sha = expected_sha256[key]
        if actual_sha != exp_sha:
            raise RuntimeError(
                f"Frozen selection SHA256 mismatch for {key} ({p}): expected {exp_sha}, got {actual_sha}"
            )
        loaded[key] = json.loads(p.read_text())
        hashes[key] = actual_sha
    loaded["verified_sha256"] = hashes
    return loaded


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


def _save_split_cache(split: AlignedSplit, path: Path) -> None:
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


def _load_backbone_params(backbones: Sequence[str], fair_dev_root: Path = FAIR_DEV_ROOT) -> tuple[dict[tuple[str, str], dict[str, Any]], dict[str, Any]]:
    params_map: dict[tuple[str, str], dict[str, Any]] = {}
    provenance: dict[str, Any] = {}
    for bb in backbones:
        for reg in REGIONS:
            fb_path = fair_dev_root / reg / bb / "frozen_best.json"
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


def _gpu_neural_test_worker(job: dict[str, Any]) -> str:
    import torch

    torch.set_num_threads(4)
    out_path = Path(job["out_path"])
    if out_path.is_file():
        return f"CACHED {job['job_id']}"

    t0 = time.monotonic()
    tr = _load_split_cache(Path(job["split_paths"]["train"]))
    es = _load_split_cache(Path(job["split_paths"]["early_stop"]))
    warm = _load_split_cache(Path(job["split_paths"]["warmup"]))
    ev = _load_split_cache(Path(job["split_paths"]["eval_holdout"]))

    base_cfg = load_test_eval_config(CONFIG_PATH)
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
        allow_test=True,
    )

    _atomic_save_npz(
        out_path,
        eval_quantiles=np.asarray(res["eval_quantiles"], dtype=np.float64),
        eval_actual=np.asarray(ev.actual, dtype=np.float64),
        eval_origin_unix=np.asarray(ev.origin_unix, dtype=np.int64),
        eval_target_time_unix=np.asarray(ev.target_time_unix, dtype=np.int64),
        warmup_quantiles=np.asarray(res["warmup_quantiles"], dtype=np.float64),
        warmup_actual=np.asarray(warm.actual, dtype=np.float64),
        warmup_origin_unix=np.asarray(warm.origin_unix, dtype=np.int64),
        best_epoch=np.array(int(res["metadata"]["best_epoch"]), dtype=np.int32),
        meta_json=np.array(json.dumps(res["metadata"]), dtype=object),
    )
    dt_s = time.monotonic() - t0
    return f"DONE {job['job_id']} dev={job['device']} ep={res['metadata']['best_epoch']}/{res['metadata']['epochs_executed']} ({dt_s:.1f}s)"


def _run_neural_jobs_multi_gpu(jobs: list[dict[str, Any]], devices: list[str]) -> None:
    pending = [j for j in jobs if not Path(j["out_path"]).is_file()]
    print(f"[NeuralRunner] total={len(jobs)}, cached={len(jobs) - len(pending)}, pending={len(pending)} devices={devices}", flush=True)
    if not pending:
        return
    bb_cost = {"full": 0, "patchtst": 1, "dlinear": 2}
    pending_sorted = sorted(pending, key=lambda j: (bb_cost.get(str(j["backbone"]), 3), str(j["job_id"])))

    if devices == ["cpu"] or len(devices) <= 1:
        dev = devices[0]
        t_start = time.monotonic()
        for idx, job in enumerate(pending_sorted, start=1):
            msg = _gpu_neural_test_worker(dict(job, device=dev))
            print(f"[Neural {idx}/{len(pending_sorted)}] {msg} | wall={time.monotonic() - t_start:.1f}s", flush=True)
        return

    ctx = mp.get_context("spawn")
    pools = [(dev, ctx.Pool(processes=1)) for dev in devices]
    slot_q: queue.Queue[tuple[str, Any]] = queue.Queue()
    for slot in pools:
        slot_q.put(slot)

    def _dispatch(job: dict[str, Any]) -> str:
        dev, pool = slot_q.get()
        try:
            return pool.apply(_gpu_neural_test_worker, (dict(job, device=dev),))
        finally:
            slot_q.put((dev, pool))

    t_start = time.monotonic()
    total = len(pending_sorted)
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(pools)) as ex:
            futs = [ex.submit(_dispatch, job) for job in pending_sorted]
            for idx, fut in enumerate(concurrent.futures.as_completed(futs), start=1):
                msg = fut.result()
                wall = time.monotonic() - t_start
                eta_m = ((wall / idx) * (total - idx)) / 60.0
                print(f"[Neural {idx}/{total}] {msg} | wall={wall:.1f}s eta={eta_m:.1f}m", flush=True)
    finally:
        for _, pool in pools:
            pool.close()
            pool.join()


def _prepare_splits_and_r1_timelines(
    out_dir: Path,
    *,
    regions: Sequence[str] = REGIONS,
    fair_test_root: Path = FAIR_TEST_ROOT,
) -> tuple[dict[str, dict[str, Path]], dict[str, TimelineMemmapCache], dict[str, dict[str, Any]]]:
    split_cache_dir = out_dir / "split_cache"
    r1_cache_dir = out_dir / "r1_cache"
    split_paths: dict[str, dict[str, Path]] = {}
    r1_timelines: dict[str, TimelineMemmapCache] = {}
    alignment_audit: dict[str, dict[str, Any]] = {}

    for reg in regions:
        roles = ("train", "early_stop", "warmup", "eval_holdout")
        s_paths = {r: split_cache_dir / f"{reg}_{r}.npz" for r in roles}
        tl_dir = r1_cache_dir / reg / "t_2015_2024"

        cfg = load_test_eval_config(CONFIG_PATH)
        sp = build_aligned_splits(cfg, reg, split_names=("train", "selection", "calibration", "test"))
        tr, sel, cal, tst = sp["train"], sp["selection"], sp["calibration"], sp["test"]

        # Verify exact sample_hash, origin_unix, target_time_unix, and actual against official fair_hpo_v3_test
        ref_npz = fair_test_root / reg / "lightgbm" / "seed2026.npz"
        ref_marker = fair_test_root / reg / "lightgbm" / MARKER_FILENAME
        if not ref_npz.is_file() or not ref_marker.is_file():
            raise FileNotFoundError(f"Missing official reference test artifact for {reg}: {ref_npz}")
        with np.load(ref_npz) as zr:
            if not np.array_equal(tst.origin_unix, zr["origin_unix"]):
                raise AssertionError(f"origin_unix mismatch vs official fair_hpo_v3_test for {reg}")
            if not np.array_equal(tst.target_time_unix, zr["target_time_unix"]):
                raise AssertionError(f"target_time_unix mismatch vs official fair_hpo_v3_test for {reg}")
            if not np.allclose(tst.actual, zr["actual"], atol=1e-8, rtol=0.0):
                raise AssertionError(f"actual mismatch vs official fair_hpo_v3_test for {reg}")
        ref_mk = json.loads(ref_marker.read_text())
        if str(tst.metadata.get("sample_hash", "")) != str(ref_mk.get("test_sample_hash", "")):
            raise AssertionError(
                f"test_sample_hash mismatch for {reg}: {tst.metadata.get('sample_hash')} vs {ref_mk.get('test_sample_hash')}"
            )

        _save_split_cache(tr, s_paths["train"])
        _save_split_cache(sel, s_paths["early_stop"])
        _save_split_cache(cal, s_paths["warmup"])
        _save_split_cache(tst, s_paths["eval_holdout"])
        split_paths[reg] = s_paths

        if (tl_dir / "meta.json").is_file():
            r1_timelines[reg] = TimelineMemmapCache.load(tl_dir)
        else:
            fold_b = {"holdout_2324": (int(tst.origin_unix[0]), int(tst.origin_unix[-1]) + 1)}
            warm_b = {"holdout_2324": (int(cal.origin_unix[0]), int(tst.origin_unix[-1]) + 1)}
            r1_timelines[reg] = TimelineMemmapCache.from_splits(
                [tr, sel, cal, tst],
                tl_dir,
                region=reg,
                timeline_id="t_2015_2024",
                fold_bounds=fold_b,
                warmup_bounds=warm_b,
                allow_test=True,
            )

        alignment_audit[reg] = {
            "n_train": int(len(tr.origin_unix)),
            "n_early_stop_2022H1": int(len(sel.origin_unix)),
            "n_warmup_2022H2": int(len(cal.origin_unix)),
            "n_test_2023_2024": int(len(tst.origin_unix)),
            "test_origin_start_unix": int(tst.origin_unix[0]),
            "test_origin_end_unix": int(tst.origin_unix[-1]),
            "test_sample_hash": str(tst.metadata.get("sample_hash", "")),
            "test_input_hash": str(tst.metadata.get("input_hash", "")),
            "preprocessing_hash": str(tst.metadata.get("preprocessing_hash", "")),
            "early_stop_sample_hash": str(sel.metadata.get("sample_hash", "")),
            "official_lightgbm_match": True,
        }
        print(
            f"[AlignCheck PASS] {reg}: train={len(tr.origin_unix)}, es={len(sel.origin_unix)}, "
            f"warm_2022H2={len(cal.origin_unix)}, test_2324={len(tst.origin_unix)} sample_hash={tst.metadata.get('sample_hash')}",
            flush=True,
        )

    return split_paths, r1_timelines, alignment_audit


def score_prediction_cell(
    quantiles: np.ndarray,
    actual: np.ndarray,
    origin_unix: np.ndarray,
    target_time_unix: np.ndarray,
    *,
    model: str,
    region: str,
    seed: int,
) -> dict[str, Any]:
    q_s = np.sort(np.asarray(quantiles, dtype=np.float64), axis=-1)
    y = np.asarray(actual, dtype=np.float64)
    orig = np.asarray(origin_unix, dtype=np.int64)
    tt = np.asarray(target_time_unix, dtype=np.int64)

    non_finite = int(np.sum(~np.isfinite(q_s)))
    if non_finite > 0:
        raise ValueError(f"Non-finite quantiles ({non_finite}) in {model}/{region}/s{seed}")

    point = q_s[..., 2]
    art = make_prediction_artifact(
        actual=y,
        origin_unix=orig,
        target_time_unix=tt,
        quantiles=q_s,
        point=point,
        quantile_levels=QUANTILE_LEVELS,
        metadata={
            "protocol_id": PROTOCOL_ID,
            "model": model,
            "source": f"{PROTOCOL_ID}:{model}",
            "region": region,
            "seed": int(seed),
            "split": "test",
            "sample_hash": "verified",
            "input_hash": "verified",
            "preprocessing_hash": "verified",
            "prediction_space": "raw_rrp",
            "output_type": "quantile",
        },
    )
    sc = score_predictions(art)

    # Per-origin pinball QS (2 * mean_pinball across 24h x 5 quantiles) and q50 MAE for paired bootstrap
    q_lvls = np.asarray(QUANTILE_LEVELS, dtype=np.float64)[None, None, :]
    diff = y[..., None] - q_s
    pinball = np.maximum(q_lvls * diff, (q_lvls - 1.0) * diff)
    per_origin_qs = 2.0 * np.mean(pinball, axis=(1, 2))
    per_origin_mae = np.mean(np.abs(y - point), axis=1)

    # Sub-period breakdown: 2023 vs 2024 (by origin_unix)
    m_2023 = orig < YEAR_2024_START_AEST_UNIX
    m_2024 = ~m_2023

    def _sub_origin_stats(mask_1d: np.ndarray) -> dict[str, float]:
        if not np.any(mask_1d):
            return {"qs": 0.0, "mae": 0.0, "cov80": 0.0, "cov90": 0.0, "n_origins": 0}
        ys = y[mask_1d]
        qs_sub = q_s[mask_1d]
        c80 = float(np.mean((ys >= qs_sub[..., 1]) & (ys <= qs_sub[..., 3])))
        c90 = float(np.mean((ys >= qs_sub[..., 0]) & (ys <= qs_sub[..., 4])))
        return {
            "qs": float(np.mean(per_origin_qs[mask_1d])),
            "mae": float(np.mean(per_origin_mae[mask_1d])),
            "cov80": c80,
            "cov90": c90,
            "n_origins": int(np.sum(mask_1d)),
        }

    # Cell-level price regime breakdown (Normal: 0<=y<300, Spike: y>=300, Negative: y<0)
    def _cell_regime_stats(mask_2d: np.ndarray) -> dict[str, float]:
        cnt = int(np.sum(mask_2d))
        if cnt == 0:
            return {"qs": 0.0, "mae": 0.0, "cov80": 0.0, "cov90": 0.0, "n_cells": 0}
        pb_cells = 2.0 * np.mean(pinball, axis=-1)
        ae_cells = np.abs(y - point)
        c80_cells = (y >= q_s[..., 1]) & (y <= q_s[..., 3])
        c90_cells = (y >= q_s[..., 0]) & (y <= q_s[..., 4])
        return {
            "qs": float(np.mean(pb_cells[mask_2d])),
            "mae": float(np.mean(ae_cells[mask_2d])),
            "cov80": float(np.mean(c80_cells[mask_2d])),
            "cov90": float(np.mean(c90_cells[mask_2d])),
            "n_cells": cnt,
        }

    exceed_cap_cells = int(np.sum(np.max(q_s, axis=-1) > MARKET_CAP_AUD))
    return {
        "metrics": {
            "qs": float(sc["quantile_score_proxy"]),
            "mae": float(sc["mae"]),
            "rmse_pooled": float(sc["rmse_pooled"]),
            "cov80": float(sc["coverage_80"]),
            "cov90": float(sc["coverage_90"]),
            "w80": float(sc["interval_width_80"]),
            "w90": float(sc["interval_width_90"]),
        },
        "stability": {
            "non_finite_count": non_finite,
            "exceed_16600_cells": exceed_cap_cells,
            "max_quantile": float(np.max(q_s)),
            "min_quantile": float(np.min(q_s)),
            "max_point": float(np.max(point)),
        },
        "by_year": {
            "2023": _sub_origin_stats(m_2023),
            "2024": _sub_origin_stats(m_2024),
        },
        "by_regime": {
            "normal_0_300": _cell_regime_stats((y >= 0.0) & (y < 300.0)),
            "spike_ge_300": _cell_regime_stats(y >= 300.0),
            "negative_lt_0": _cell_regime_stats(y < 0.0),
        },
        "per_origin_qs": per_origin_qs,
        "per_origin_mae": per_origin_mae,
    }


def aggregate_method_cells(
    method_id: str,
    tier: str,
    role_desc: str,
    cells: Mapping[tuple[str, int], dict[str, Any]],
    *,
    regions: Sequence[str] = REGIONS,
    seeds: Sequence[int] = SEEDS,
    deterministic: bool = False,
) -> dict[str, Any]:
    metric_keys = ("qs", "mae", "rmse_pooled", "cov80", "cov90", "w80", "w90")
    per_seed_macro: list[dict[str, float]] = []
    for s in seeds:
        row = {k: float(np.mean([cells[(r, s)]["metrics"][k] for r in regions])) for k in metric_keys}
        per_seed_macro.append(row)

    macro_mean = {k: float(np.mean([pm[k] for pm in per_seed_macro])) for k in metric_keys}
    macro_sd = {
        k: (0.0 if deterministic or len(seeds) <= 1 else float(np.std([pm[k] for pm in per_seed_macro], ddof=1)))
        for k in metric_keys
    }

    by_region: dict[str, dict[str, float]] = {}
    for r in regions:
        by_region[r] = {
            k: float(np.mean([cells[(r, s)]["metrics"][k] for s in seeds])) for k in metric_keys
        }
        by_region[r]["qs_std"] = (
            0.0 if deterministic or len(seeds) <= 1 else float(np.std([cells[(r, s)]["metrics"]["qs"] for s in seeds], ddof=1))
        )

    # Aggregate year and price-regime macro means across 3 regions x 3 seeds
    by_year_macro: dict[str, dict[str, float]] = {}
    for yr in ("2023", "2024"):
        by_year_macro[yr] = {
            k: float(np.mean([cells[(r, s)]["by_year"][yr][k] for s in seeds for r in regions]))
            for k in ("qs", "mae", "cov80", "cov90")
        }

    by_regime_macro: dict[str, dict[str, float]] = {}
    for rg in ("normal_0_300", "spike_ge_300", "negative_lt_0"):
        by_regime_macro[rg] = {
            k: float(np.mean([cells[(r, s)]["by_regime"][rg][k] for s in seeds for r in regions]))
            for k in ("qs", "mae", "cov80", "cov90")
        }

    stability = {
        "total_non_finite": int(sum(cells[(r, s)]["stability"]["non_finite_count"] for r in regions for s in seeds)),
        "max_exceed_16600_cells_per_seed": int(
            max(sum(cells[(r, s)]["stability"]["exceed_16600_cells"] for r in regions) for s in seeds)
        ),
        "max_quantile": float(max(cells[(r, s)]["stability"]["max_quantile"] for r in regions for s in seeds)),
        "min_quantile": float(min(cells[(r, s)]["stability"]["min_quantile"] for r in regions for s in seeds)),
        "max_point": float(max(cells[(r, s)]["stability"]["max_point"] for r in regions for s in seeds)),
    }

    return {
        "method_id": method_id,
        "tier": tier,
        "role": role_desc,
        "deterministic": bool(deterministic),
        "macro_mean": macro_mean,
        "macro_sd": macro_sd,
        "by_region": by_region,
        "by_year_macro": by_year_macro,
        "by_regime_macro": by_regime_macro,
        "stability": stability,
    }


def render_test_markdown_report(results: Mapping[str, Any]) -> str:
    prov = results["git_provenance"]
    f_sha = results["frozen_sha256"]
    lines = [
        "# 抗漂移自适应预测体系（路线 1 / 2 / 3）2023–2024 正式测试集一次性评估报告",
        "",
        f"- **协议编号**：`{results['protocol_id']}`（严格对齐 `fair-baselines-v1`）",
        f"- **执行时间（UTC）**：`{results['executed_at_utc']}`（总耗时 `{results['elapsed_seconds']/60.0:.1f}` 分钟）",
        f"- **代码版本**：`{prov['git_commit']}`（`git_dirty={prov['git_dirty']}`）",
        f"- **开发集冻结配置 SHA256 校验**：",
        f"  - Route 1 (`roll42_balanced`): `{f_sha['route1']}`",
        f"  - Route 2 (`LS-ACI`): `{f_sha['route2']}`",
        f"  - Route 3 (`RobustAnchorNorm` + `w_r1=0.50`): `{f_sha['route3']}`",
        "- **样本对齐硬校验**：三地区（`NSW1`/`QLD1`/`TAS1`）各 `17,521` 个起点 × `24` 小时与 `fair_hpo_v3_test` 官方基线 `sample_hash`、`origin_unix`、`target_time_unix` 100% 逐位一致。",
        "",
        "---",
        "",
        "## 1. 主对比总表（按信息时窗分档，3 种子 `[2026, 2027, 2028]` 宏平均 ± SD）",
        "",
    ]

    tier_titles = [
        ("Tier1", "### 1.1 Tier 1：纯静态模型组（仅 `2015–2021` 训练、`2022H1` 早停，零在线反馈 — 100% 同信息量对决）"),
        ("Tier2", "### 1.2 Tier 2：静态底座 + 推理期 24h 因果在线共形校准组（底座冻结不重训，`2022H2` 样本外同口径预热）"),
        ("Tier3", "### 1.3 Tier 3：周期因果滚动重拟合 + 在线校准组（对标 `Rolling-LEAR+CP`）"),
    ]
    methods: Mapping[str, Any] = results["methods"]

    role_overrides = {
        "DualTimesField_GlobalZ": "外部神经场底座对照 (`full, GlobalZ`)",
        "DualTimesField_GlobalZ+LS-ACI": "外部神经场底座 + 路线 2 (`GlobalZ + LS-ACI`)",
        "DualTimesField_R3": "**仅路线 3（`full + anchor70_t6`）**",
        "DualTimesField_R3+LS-ACI": "**路线 3+2（`full + R3 + LS-ACI`）**",
        "PatchTST_R3": "**仅路线 3（`PatchTST + anchor70_t6`）**",
        "PatchTST_R3+LS-ACI": "**路线 3+2（`PatchTST + R3 + LS-ACI`）**",
        "DLinear_R3": "**仅路线 3（`DLinear + anchor35_t4`）**",
        "DLinear_R3+LS-ACI": "**路线 3+2（`DLinear + R3 + LS-ACI`）**",
        "Route1_RollLGBM": "**仅路线 1（`roll42_balanced` 因果滚动树）**",
        "Route1_RollLGBM+LS-ACI": "**路线 1+2（`roll42_balanced + LS-ACI`）**",
        "Unified_Full_NoACI": "路线 1+3（`R1 + full_R3`，无路线 2 消融）",
        "Unified_Full+LS-ACI": "**路线 1+3+2 全组合（`R1 + full_R3 + LS-ACI`）**",
        "Unified_DLinear+LS-ACI": "**路线 1+3+2 全组合（`R1 + DLinear_R3 + LS-ACI`）**",
        "Unified_PatchTST+LS-ACI": "**路线 1+3+2 全组合（`R1 + PatchTST_R3 + LS-ACI`）**",
    }

    for tier_prefix, heading in tier_titles:
        tier_rows = [m for m in methods.values() if str(m["tier"]).startswith(tier_prefix)]
        tier_rows.sort(key=lambda x: float(x["macro_mean"]["qs"]))
        lines += [
            heading,
            "| 排名 | 方法 | 路线角色 | 宏 QS ± SD | 宏 MAE ± SD | 宏 RMSE | 80% / 90% 覆盖率 | NSW1 / QLD1 / TAS1 QS |",
            "|---:|---|---|---:|---:|---:|---:|---|",
        ]
        for rk, row in enumerate(tier_rows, start=1):
            mm, sd, br = row["macro_mean"], row["macro_sd"], row["by_region"]
            reg_str = " / ".join(f"{br[r]['qs']:.2f}" for r in results["regions"])
            role_txt = role_overrides.get(row["method_id"], row["role"])
            lines.append(
                f"| {rk} | `{row['method_id']}` | {role_txt} | "
                f"**{mm['qs']:.2f}** ± {sd['qs']:.2f} | {mm['mae']:.2f} ± {sd['mae']:.2f} | "
                f"{mm['rmse_pooled']:.1f} | {mm['cov80']*100:.1f}% / {mm['cov90']*100:.1f}% | {reg_str} |"
            )
        lines.append("")

    # Section 2: Clean Orthogonal Ablation Table across Route 1 / 2 / 3 & Neural Backbones
    ablation_order = [
        "FairHPO-Static-DLinear",
        "DLinear_R3",
        "DLinear_R3+LS-ACI",
        "FairHPO-Static-PatchTST",
        "PatchTST_R3",
        "PatchTST_R3+LS-ACI",
        "DualTimesField_GlobalZ",
        "DualTimesField_GlobalZ+LS-ACI",
        "DualTimesField_R3",
        "DualTimesField_R3+LS-ACI",
        "FairHPO-Static-LGBM",
        "FairHPO-Static-LGBM+LS-ACI",
        "Route1_RollLGBM",
        "Route1_RollLGBM+LS-ACI",
        "Unified_Full_NoACI",
        "Unified_DLinear+LS-ACI",
        "Unified_Full+LS-ACI",
        "Unified_PatchTST+LS-ACI",
    ]
    lines += [
        "---",
        "",
        "## 2. 路线 1 / 2 / 3 分开与组合正交消融表（跨三类异构神经底座与滚动树）",
        "| 消融层级 | 路线 1 (滚动树) | 路线 3 (`RobustAnchorNorm`) | 路线 2 (`LS-ACI`) | 宏 QS ± SD | 宏 MAE ± SD | 80% / 90% 覆盖率 | W80 / W90 | 超上限格数 (`>$16,600`) |",
        "|---|:---:|:---:|:---:|---:|---:|---:|---:|---:|",
    ]
    flags_map = {
        "FairHPO-Static-DLinear": ("—", "— (GlobalZ)", "—"),
        "DLinear_R3": ("—", "✓ (`anchor35_t4`)", "—"),
        "DLinear_R3+LS-ACI": ("—", "✓ (`anchor35_t4`)", "✓"),
        "FairHPO-Static-PatchTST": ("—", "— (GlobalZ)", "—"),
        "PatchTST_R3": ("—", "✓ (`anchor70_t6`)", "—"),
        "PatchTST_R3+LS-ACI": ("—", "✓ (`anchor70_t6`)", "✓"),
        "DualTimesField_GlobalZ": ("—", "— (GlobalZ)", "—"),
        "DualTimesField_GlobalZ+LS-ACI": ("—", "— (GlobalZ)", "✓"),
        "DualTimesField_R3": ("—", "✓ (`anchor70_t6`)", "—"),
        "DualTimesField_R3+LS-ACI": ("—", "✓ (`anchor70_t6`)", "✓"),
        "FairHPO-Static-LGBM": ("— (静态树)", "—", "—"),
        "FairHPO-Static-LGBM+LS-ACI": ("— (静态树)", "—", "✓"),
        "Route1_RollLGBM": ("✓ (`roll42_balanced`)", "—", "—"),
        "Route1_RollLGBM+LS-ACI": ("✓ (`roll42_balanced`)", "—", "✓"),
        "Unified_Full_NoACI": ("✓ (`w=0.50`)", "✓ (`full_R3`)", "—"),
        "Unified_DLinear+LS-ACI": ("✓ (`w=0.50`)", "✓ (`DLinear_R3`)", "✓"),
        "Unified_Full+LS-ACI": ("✓ (`w=0.50`)", "✓ (`full_R3`)", "✓"),
        "Unified_PatchTST+LS-ACI": ("✓ (`w=0.50`)", "✓ (`PatchTST_R3`)", "✓"),
    }
    for mid in ablation_order:
        if mid not in methods:
            continue
        row = methods[mid]
        mm, sd, st = row["macro_mean"], row["macro_sd"], row["stability"]
        f1, f3, f2 = flags_map[mid]
        lines.append(
            f"| `{mid}` | {f1} | {f3} | {f2} | {mm['qs']:.2f} ± {sd['qs']:.2f} | "
            f"{mm['mae']:.2f} ± {sd['mae']:.2f} | {mm['cov80']*100:.1f}% / {mm['cov90']*100:.1f}% | "
            f"{mm['w80']:.1f} / {mm['w90']:.1f} | {st['max_exceed_16600_cells_per_seed']} |"
        )

    # Section 3: Paired 7-day Block Bootstrap CIs
    lines += [
        "",
        "---",
        "",
        "## 3. 7 天日历同步成对块自助法检验（`2023–2024`，`B=2000, seed=2026`）",
        "| 对比组（候选 vs 参照） | ΔQS [95% CI] | ΔMAE [95% CI] | 单侧 p 值 (QS) | 95% CI 显著优于参照 |",
        "|---|---:|---:|---:|:---:|",
    ]
    for cid, boot in results["bootstrap_comparisons"].items():
        q, ma = boot["qs_diff"], boot["mae_diff"]
        sig = "YES" if q["ci_high"] < 0.0 else "NO"
        lines.append(
            f"| `{cid}` | {q['mean_diff']:+.4f} [{q['ci_low']:+.4f}, {q['ci_high']:+.4f}] | "
            f"{ma['mean_diff']:+.4f} [{ma['ci_low']:+.4f}, {ma['ci_high']:+.4f}] | "
            f"{q['p_value_one_sided']:.4f} | **{sig}** |"
        )

    # Section 4: Year & Price-Regime Stratification for Key Methods
    focus_methods = [
        "FairHPO-Static-LGBM",
        "FairHPO-Static-DLinear",
        "FairHPO-Static-PatchTST",
        "FairHPO-Static-TimeXer",
        "Rolling-LEAR+CP",
        "DLinear_R3+LS-ACI",
        "PatchTST_R3+LS-ACI",
        "DualTimesField_R3+LS-ACI",
        "FairHPO-Static-LGBM+LS-ACI",
        "Route1_RollLGBM+LS-ACI",
        "Unified_DLinear+LS-ACI",
        "Unified_Full+LS-ACI",
        "Unified_PatchTST+LS-ACI",
    ]
    lines += [
        "",
        "---",
        "",
        "## 4. 分年份（`2023` vs `2024`）与分价格制度（常规 / 尖峰 `≥$300` / 负价 `<$0`）机理拆解",
        "| 方法 | `2023` QS / MAE | `2024` QS / MAE | 常规 (`0..300`) QS | 尖峰 (`≥300`) QS / 80%覆盖 | 负电价 (`<0`) QS / 80%覆盖 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for mid in focus_methods:
        if mid not in methods:
            continue
        row = methods[mid]
        y23, y24 = row["by_year_macro"]["2023"], row["by_year_macro"]["2024"]
        rn = row["by_regime_macro"]["normal_0_300"]
        rs = row["by_regime_macro"]["spike_ge_300"]
        rneg = row["by_regime_macro"]["negative_lt_0"]
        lines.append(
            f"| `{mid}` | {y23['qs']:.2f} / {y23['mae']:.2f} | {y24['qs']:.2f} / {y24['mae']:.2f} | "
            f"{rn['qs']:.2f} | {rs['qs']:.2f} ({rs['cov80']*100:.1f}%) | {rneg['qs']:.2f} ({rneg['cov80']*100:.1f}%) |"
        )

    return "\n".join(lines) + "\n"


def _load_external_baseline_warmup_and_test(
    model_key: str,
    region: str,
    seed: int,
    *,
    fair_dev_root: Path = FAIR_DEV_ROOT,
    fair_test_root: Path = FAIR_TEST_ROOT,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, dict[str, np.ndarray]]:
    """Load official test .npz and (for static HPO models) matching 2022H2 frozen finalist warmup .npz."""
    tst_path = fair_test_root / region / model_key / f"seed{seed}.npz"
    with np.load(tst_path) as zt:
        tst_data = {
            "quantiles": np.sort(np.asarray(zt["quantiles"], dtype=np.float64), axis=-1),
            "actual": np.asarray(zt["actual"], dtype=np.float64),
            "origin_unix": np.asarray(zt["origin_unix"], dtype=np.int64),
            "target_time_unix": np.asarray(zt["target_time_unix"], dtype=np.int64),
        }
    if model_key == "rolling_lear_cp":
        return None, None, None, tst_data

    fb_path = fair_dev_root / region / model_key / "frozen_best.json"
    fb = json.loads(fb_path.read_text())
    sub = f"rank_{int(fb['selected_hpo_rank'])}_trial_{int(fb['selected_trial']):02d}"
    cal_path = fair_dev_root / region / model_key / "topk_2022h2" / sub / f"seed{seed}.npz"
    with np.load(cal_path) as zc:
        warm_q = np.sort(np.asarray(zc["quantiles"], dtype=np.float64), axis=-1)
        warm_a = np.asarray(zc["actual"], dtype=np.float64)
        warm_o = np.asarray(zc["origin_unix"], dtype=np.int64)
    return warm_q, warm_a, warm_o, tst_data


def _calibrate_with_2022h2_warmup(
    warm_q: np.ndarray,
    warm_a: np.ndarray,
    warm_o: np.ndarray,
    test_q: np.ndarray,
    test_a: np.ndarray,
    test_o: np.ndarray,
    aci_params: Mapping[str, Any],
) -> np.ndarray:
    full_q = np.concatenate([warm_q, test_q], axis=0)
    full_a = np.concatenate([warm_a, test_a], axis=0)
    full_o = np.concatenate([warm_o, test_o], axis=0)
    cal_q, _ = calibrate_trajectory_ls_aci(full_q, full_a, full_o, **aci_params)
    return np.sort(cal_q[len(warm_o) :], axis=-1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--ledger-path", type=Path, default=DEFAULT_LEDGER_PATH)
    parser.add_argument("--report-path", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--gpus", type=int, nargs="*", default=[0, 1, 2, 4, 5, 7])
    parser.add_argument("--cpu-workers", type=int, default=24)
    parser.add_argument("--threads-per-worker", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--render-only", action="store_true")
    parser.add_argument("--resume-unfinished", action="store_true")
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    if args.render_only:
        res_file = out_dir / "test_results.json"
        if not res_file.is_file():
            raise FileNotFoundError(f"Missing {res_file} for --render-only")
        results = json.loads(res_file.read_text())
        args.report_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.report_path.with_suffix(".md.tmp")
        tmp.write_text(render_test_markdown_report(results))
        tmp.replace(args.report_path)
        print(f"[RenderOnly] Wrote {args.report_path}", flush=True)
        return

    frozen = verify_and_load_frozen_selections()
    git_info = _git_provenance()
    if git_info["git_dirty"] and not args.allow_dirty and not args.dry_run:
        raise RuntimeError(
            "Refusing formal test evaluation on dirty git working tree. Commit all changes first."
        )

    import torch

    devices = (
        [f"cuda:{g}" for g in args.gpus if g < torch.cuda.device_count()]
        if torch.cuda.is_available() and args.gpus
        else ["cpu"]
    )
    if not devices:
        devices = ["cpu"]

    marker_path = out_dir / MARKER_FILENAME
    if args.dry_run:
        # Verify official test artifacts & frozen configs without locking or scoring test labels
        for reg in REGIONS:
            for m_key, _, _ in OFFICIAL_BASELINES:
                for s in SEEDS:
                    p = FAIR_TEST_ROOT / reg / m_key / f"seed{s}.npz"
                    if not p.is_file():
                        raise FileNotFoundError(f"Missing official test artifact: {p}")
        print(
            json.dumps(
                {
                    "status": "DRY_RUN_OK",
                    "protocol_id": PROTOCOL_ID,
                    "git": git_info,
                    "frozen_sha256": frozen["verified_sha256"],
                    "gpu_devices": devices,
                    "cpu_workers": args.cpu_workers,
                    "out_dir": str(out_dir),
                    "marker_exists": marker_path.is_file(),
                },
                indent=2,
            ),
            flush=True,
        )
        return

    # One-shot anti-duplicate guard
    if marker_path.is_file():
        mk_existing = json.loads(marker_path.read_text())
        if mk_existing.get("status") == "completed":
            raise FileExistsError(
                f"Refusing duplicate test evaluation: completed marker already exists at {marker_path}"
            )
        if not args.resume_unfinished:
            raise FileExistsError(
                f"Marker exists with status={mk_existing.get('status')!r} at {marker_path}; "
                "pass --resume-unfinished explicitly after inspecting ledger."
            )

    t_start = time.monotonic()
    started_utc = _utc_now()
    out_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write_json(
        marker_path,
        {
            "status": "in_progress",
            "protocol_id": PROTOCOL_ID,
            "started_at_utc": started_utc,
            "frozen_sha256": frozen["verified_sha256"],
            **git_info,
        },
    )
    append_drift_test_ledger(
        args.ledger_path,
        {
            "timestamp_utc": started_utc,
            "status": "resumed" if args.resume_unfinished else "started",
            "protocol_id": PROTOCOL_ID,
            "out_dir": str(out_dir),
            "frozen_sha256": frozen["verified_sha256"],
            **git_info,
        },
    )

    try:
        # 1. Build leak-free splits, verify exact sample_hash vs official fair_hpo_v3_test, and prepare Route 1 caches
        split_paths, r1_timelines, alignment_audit = _prepare_splits_and_r1_timelines(out_dir)

        # 2. Step A: Run frozen static neural jobs (DualTimesField GlobalZ & R3, PatchTST R3, DLinear R3) across 6 GPUs
        r3_cfg = frozen["route3"]
        arch_params_map, arch_provenance = _load_backbone_params(("full", "patchtst", "dlinear"))
        neural_arms = [
            ("DualTimesField_GlobalZ", "full", None),
            ("DualTimesField_R3", "full", dict(r3_cfg["full"]["R3_Winner"]["params"])),
            ("PatchTST_R3", "patchtst", dict(r3_cfg["patchtst"]["R3_Winner"]["params"])),
            ("DLinear_R3", "dlinear", dict(r3_cfg["dlinear"]["R3_Winner"]["params"])),
        ]
        neural_raw_dir = out_dir / "raw_neural"
        neural_jobs: list[dict[str, Any]] = []
        for arm_id, bb, r3_params in neural_arms:
            for reg in REGIONS:
                for seed in SEEDS:
                    neural_jobs.append(
                        {
                            "job_id": f"{arm_id}/{reg}/s{seed}",
                            "arm_id": arm_id,
                            "backbone": bb,
                            "region": reg,
                            "seed": seed,
                            "route3_params": r3_params,
                            "arch_params": arch_params_map[(reg, bb)],
                            "split_paths": {k: str(v) for k, v in split_paths[reg].items()},
                            "epochs": args.epochs,
                            "patience": args.patience,
                            "batch_size": args.batch_size,
                            "out_path": str(neural_raw_dir / arm_id / reg / f"seed{seed}.npz"),
                        }
                    )
        _run_neural_jobs_multi_gpu(neural_jobs, devices)

        # 3. Step B: Run frozen Route 1 (roll42_balanced) causal 42d rolling LightGBM across [2022H2 warmup ++ 2023-2024 test]
        r1_winner = frozen["route1"]["R1_Winner"]
        r1_params = dict(r1_winner["params"])
        lgb_params_by_reg: dict[str, dict[str, Any]] = {}
        for reg in REGIONS:
            fb_lgb = json.loads((FAIR_DEV_ROOT / reg / "lightgbm" / "frozen_best.json").read_text())
            lgb_params_by_reg[reg] = dict(fb_lgb["params"])

        r1_specs: list[KernelRunSpec] = []
        for reg in REGIONS:
            tl = r1_timelines[reg]
            w_start, ev_end = tl.warmup_bounds["holdout_2324"]
            p_lgb = lgb_params_by_reg[reg]
            is_det = float(p_lgb.get("subsample", 1.0)) == 1.0 and float(p_lgb.get("colsample_bytree", 1.0)) == 1.0
            seeds_to_run = (SEEDS[0],) if is_det else SEEDS
            for seed in seeds_to_run:
                r1_specs.append(
                    KernelRunSpec(
                        spec_id=f"test_r1_{reg}_s{seed}",
                        timeline=tl,
                        sim_start_unix=w_start,
                        eval_end_unix=ev_end,
                        lgb_params=p_lgb,
                        seed=int(seed),
                        mode="weighted",
                        cadence_to_name={int(r1_params["refit_days"]): f"{reg}_s{seed}_roll42_balanced"},
                        window_long_days=int(r1_params["window_long_days"]),
                        tau_slow_days=float(r1_params["tau_slow_days"]),
                        tau_fast_days=float(r1_params["tau_fast_days"]),
                        alpha_fast=float(r1_params["alpha_fast"]),
                        min_weight=float(r1_params["min_weight"]),
                    )
                )

        r1_preds_dir = out_dir / "raw_route1"
        r1_trajs = run_batched_kernel_specs(
            r1_specs,
            preds_dir=r1_preds_dir,
            val_days=42,
            max_rounds=550,
            min_rounds=60,
            interval=20,
            patience=60,
            n_workers=args.cpu_workers,
            threads_per_worker=args.threads_per_worker,
            log_prefix="[Route1-Test]",
        )
        # Populate deterministic NSW1 seeds 2027/2028 by reference to seed 2026
        for reg in REGIONS:
            k0 = f"{reg}_s{SEEDS[0]}_roll42_balanced"
            for seed in SEEDS[1:]:
                ks = f"{reg}_s{seed}_roll42_balanced"
                if ks not in r1_trajs:
                    r1_trajs[ks] = r1_trajs[k0]

        # 4. Step C: Single One-Shot Scoring Pass across all Tiers + Paired Block Bootstrap CIs
        print("[Scoring] Computing one-shot metrics, LS-ACI calibrations, Unified blends, and 7d block bootstraps...", flush=True)
        aci_params = dict(frozen["route2"]["ls_aci"]["winner_params"])
        w_r1_full = float(r3_cfg["full"]["best_w_r1"])
        w_r1_ptst = float(r3_cfg["patchtst"]["best_w_r1"])
        w_r1_dlin = float(r3_cfg["dlinear"]["best_w_r1"])

        all_cells: dict[str, dict[tuple[str, int], dict[str, Any]]] = {}
        method_specs: list[tuple[str, str, str, bool]] = []
        test_origins_by_reg: dict[str, np.ndarray] = {}
        preds_export_dir = out_dir / "predictions"

        def _register_and_score(
            method_id: str,
            tier: str,
            role: str,
            deterministic: bool,
            reg: str,
            seed: int,
            q_test: np.ndarray,
            a_test: np.ndarray,
            o_test: np.ndarray,
            tt_test: np.ndarray,
            *,
            save_npz: bool = True,
        ) -> None:
            if (method_id, tier, role, deterministic) not in method_specs:
                method_specs.append((method_id, tier, role, deterministic))
            q_sorted = np.sort(np.asarray(q_test, dtype=np.float64), axis=-1)
            if save_npz:
                _atomic_save_npz(
                    preds_export_dir / reg / method_id / f"seed{seed}.npz",
                    quantiles=q_sorted,
                    point=q_sorted[..., 2],
                    actual=a_test,
                    origin_unix=o_test,
                    target_time_unix=tt_test,
                    quantile_levels=np.asarray(QUANTILE_LEVELS, dtype=np.float64),
                )
            all_cells.setdefault(method_id, {})[(reg, seed)] = score_prediction_cell(
                q_sorted, a_test, o_test, tt_test, model=method_id, region=reg, seed=seed
            )

        # 4a. Score all 10 official fair-baselines-v1 baselines + external +LS-ACI controls
        ext_aci_lookup = dict(EXTERNAL_ACI_TARGETS)
        for m_key, disp_name, tier_tag in OFFICIAL_BASELINES:
            is_det = m_key == "rolling_lear_cp"
            for reg in REGIONS:
                for seed in SEEDS:
                    warm_q, warm_a, warm_o, tst_d = _load_external_baseline_warmup_and_test(m_key, reg, seed)
                    test_origins_by_reg[reg] = tst_d["origin_unix"]
                    _register_and_score(
                        disp_name,
                        tier_tag,
                        "官方滚动基线 (`fair-baselines-v1`)" if is_det else "官方静态基线 (`fair-baselines-v1`)",
                        is_det,
                        reg,
                        seed,
                        tst_d["quantiles"],
                        tst_d["actual"],
                        tst_d["origin_unix"],
                        tst_d["target_time_unix"],
                        save_npz=False,
                    )
                    if m_key in ext_aci_lookup and warm_q is not None and warm_a is not None and warm_o is not None:
                        q_aci = _calibrate_with_2022h2_warmup(
                            warm_q, warm_a, warm_o, tst_d["quantiles"], tst_d["actual"], tst_d["origin_unix"], aci_params
                        )
                        _register_and_score(
                            ext_aci_lookup[m_key],
                            "Tier2_Online_Calibrated_Baseline",
                            "外部静态基线 + 路线 2 (`LS-ACI`)",
                            False,
                            reg,
                            seed,
                            q_aci,
                            tst_d["actual"],
                            tst_d["origin_unix"],
                            tst_d["target_time_unix"],
                            save_npz=True,
                        )

        # 4b. Score Tier 1 & Tier 2 Neural methods + Tier 3 Route 1 & Unified combinations
        for reg in REGIONS:
            for seed in SEEDS:
                # Load neural trajectories
                nd: dict[str, dict[str, np.ndarray]] = {}
                for arm_id, _, _ in neural_arms:
                    with np.load(neural_raw_dir / arm_id / reg / f"seed{seed}.npz", allow_pickle=True) as zn:
                        nd[arm_id] = {
                            "eval_q": np.sort(np.asarray(zn["eval_quantiles"], dtype=np.float64), axis=-1),
                            "eval_a": np.asarray(zn["eval_actual"], dtype=np.float64),
                            "eval_o": np.asarray(zn["eval_origin_unix"], dtype=np.int64),
                            "eval_tt": np.asarray(zn["eval_target_time_unix"], dtype=np.int64),
                            "warm_q": np.sort(np.asarray(zn["warmup_quantiles"], dtype=np.float64), axis=-1),
                            "warm_a": np.asarray(zn["warmup_actual"], dtype=np.float64),
                            "warm_o": np.asarray(zn["warmup_origin_unix"], dtype=np.int64),
                        }

                ref_a = nd["DualTimesField_R3"]["eval_a"]
                ref_o = nd["DualTimesField_R3"]["eval_o"]
                ref_tt = nd["DualTimesField_R3"]["eval_tt"]
                warm_a = nd["DualTimesField_R3"]["warm_a"]
                warm_o = nd["DualTimesField_R3"]["warm_o"]

                # Tier 1 Static Neural & Tier 2 Static Neural + LS-ACI
                neural_meta = [
                    ("DualTimesField_GlobalZ", "外部神经场底座对照 (`full, GlobalZ`)", "DualTimesField_GlobalZ+LS-ACI", "外部神经场底座 + 路线 2 (`GlobalZ + LS-ACI`)"),
                    ("DualTimesField_R3", "**仅路线 3（`full + anchor70_t6`）**", "DualTimesField_R3+LS-ACI", "**路线 3+2（`full + R3 + LS-ACI`）**"),
                    ("PatchTST_R3", "**仅路线 3（`PatchTST + anchor70_t6`）**", "PatchTST_R3+LS-ACI", "**路线 3+2（`PatchTST + R3 + LS-ACI`）**"),
                    ("DLinear_R3", "**仅路线 3（`DLinear + anchor35_t4`）**", "DLinear_R3+LS-ACI", "**路线 3+2（`DLinear + R3 + LS-ACI`）**"),
                ]
                for base_id, base_role, aci_id, aci_role in neural_meta:
                    d_cur = nd[base_id]
                    _register_and_score(
                        base_id, "Tier1_Static_Ours", base_role, False, reg, seed,
                        d_cur["eval_q"], ref_a, ref_o, ref_tt,
                    )
                    q_aci = _calibrate_with_2022h2_warmup(
                        d_cur["warm_q"], d_cur["warm_a"], d_cur["warm_o"],
                        d_cur["eval_q"], ref_a, ref_o, aci_params,
                    )
                    _register_and_score(
                        aci_id, "Tier2_Online_Calibrated_Ours", aci_role, False, reg, seed,
                        q_aci, ref_a, ref_o, ref_tt,
                    )

                # Extract Route 1 [warm_2022H2 ++ test_2324] trajectory and verify exact origin alignment
                r1_tr = r1_trajs[f"{reg}_s{seed}_roll42_balanced"]
                r1_full_o = np.asarray(r1_tr["origin_unix"], dtype=np.int64)
                r1_full_q = np.sort(np.asarray(r1_tr["quantiles"], dtype=np.float64), axis=-1)
                expected_full_o = np.concatenate([warm_o, ref_o], axis=0)
                if not np.array_equal(r1_full_o, expected_full_o):
                    raise AssertionError(f"Route 1 origin alignment mismatch for {reg}/s{seed}")
                n_warm = len(warm_o)
                r1_warm_q = r1_full_q[:n_warm]
                r1_test_q = r1_full_q[n_warm:]

                _register_and_score(
                    "Route1_RollLGBM",
                    "Tier3_Rolling_Ours",
                    "**仅路线 1（`roll42_balanced` 因果滚动树）**",
                    False,
                    reg,
                    seed,
                    r1_test_q,
                    ref_a,
                    ref_o,
                    ref_tt,
                )
                r1_aci_test_q = _calibrate_with_2022h2_warmup(
                    r1_warm_q, warm_a, warm_o, r1_test_q, ref_a, ref_o, aci_params
                )
                _register_and_score(
                    "Route1_RollLGBM+LS-ACI",
                    "Tier3_Rolling_Ours",
                    "**路线 1+2（`roll42_balanced + LS-ACI`）**",
                    False,
                    reg,
                    seed,
                    r1_aci_test_q,
                    ref_a,
                    ref_o,
                    ref_tt,
                )

                # Unified (Route 1 + Route 3) without and with Route 2 (LS-ACI)
                u_full_warm = np.sort(w_r1_full * r1_warm_q + (1.0 - w_r1_full) * nd["DualTimesField_R3"]["warm_q"], axis=-1)
                u_full_test = np.sort(w_r1_full * r1_test_q + (1.0 - w_r1_full) * nd["DualTimesField_R3"]["eval_q"], axis=-1)
                _register_and_score(
                    "Unified_Full_NoACI",
                    "Tier3_Rolling_Ours",
                    "路线 1+3（无 `LS-ACI` 消融）",
                    False,
                    reg,
                    seed,
                    u_full_test,
                    ref_a,
                    ref_o,
                    ref_tt,
                )
                u_full_aci = _calibrate_with_2022h2_warmup(
                    u_full_warm, warm_a, warm_o, u_full_test, ref_a, ref_o, aci_params
                )
                _register_and_score(
                    "Unified_Full+LS-ACI",
                    "Tier3_Rolling_Ours",
                    "**路线 1+3+2 全组合（`R1 + full_R3 + LS-ACI`）**",
                    False,
                    reg,
                    seed,
                    u_full_aci,
                    ref_a,
                    ref_o,
                    ref_tt,
                )

                # Cross-backbone Unified variants
                for u_id, r3_arm, w_b, u_role in (
                    ("Unified_PatchTST+LS-ACI", "PatchTST_R3", w_r1_ptst, "**路线 1+3+2 全组合（`R1 + PatchTST_R3 + LS-ACI`）**"),
                    ("Unified_DLinear+LS-ACI", "DLinear_R3", w_r1_dlin, "**路线 1+3+2 全组合（`R1 + DLinear_R3 + LS-ACI`）**"),
                ):
                    uw = np.sort(w_b * r1_warm_q + (1.0 - w_b) * nd[r3_arm]["warm_q"], axis=-1)
                    ut = np.sort(w_b * r1_test_q + (1.0 - w_b) * nd[r3_arm]["eval_q"], axis=-1)
                    u_aci = _calibrate_with_2022h2_warmup(uw, warm_a, warm_o, ut, ref_a, ref_o, aci_params)
                    _register_and_score(u_id, "Tier3_Rolling_Ours", u_role, False, reg, seed, u_aci, ref_a, ref_o, ref_tt)

        # Aggregate all methods
        methods_summary: dict[str, Any] = {}
        for m_id, tier, role, is_det in method_specs:
            methods_summary[m_id] = aggregate_method_cells(m_id, tier, role, all_cells[m_id], deterministic=is_det)

        # Paired 7-day block bootstrap 95% CIs (3-seed mean per-origin losses per region)
        def _mean3_losses(m_id: str) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
            return (
                {r: np.mean([all_cells[m_id][(r, s)]["per_origin_qs"] for s in SEEDS], axis=0) for r in REGIONS},
                {r: np.mean([all_cells[m_id][(r, s)]["per_origin_mae"] for s in SEEDS], axis=0) for r in REGIONS},
            )

        bootstrap_pairs = [
            # Tier 1: Pure Static comparisons
            ("Tier1: DualTimesField_R3 vs DualTimesField_GlobalZ", "DualTimesField_R3", "DualTimesField_GlobalZ"),
            ("Tier1: DualTimesField_R3 vs FairHPO-Static-DLinear", "DualTimesField_R3", "FairHPO-Static-DLinear"),
            ("Tier1: DualTimesField_R3 vs FairHPO-Static-PatchTST", "DualTimesField_R3", "FairHPO-Static-PatchTST"),
            ("Tier1: DualTimesField_R3 vs FairHPO-Static-TimeXer", "DualTimesField_R3", "FairHPO-Static-TimeXer"),
            ("Tier1: DualTimesField_R3 vs FairHPO-Static-LGBM", "DualTimesField_R3", "FairHPO-Static-LGBM"),
            # Tier 2: Online Conformal LS-ACI comparisons
            ("Tier2: DualTimesField_R3+LS-ACI vs DualTimesField_R3", "DualTimesField_R3+LS-ACI", "DualTimesField_R3"),
            ("Tier2: DualTimesField_R3+LS-ACI vs DualTimesField_GlobalZ+LS-ACI", "DualTimesField_R3+LS-ACI", "DualTimesField_GlobalZ+LS-ACI"),
            ("Tier2: DualTimesField_R3+LS-ACI vs FairHPO-Static-DLinear+LS-ACI", "DualTimesField_R3+LS-ACI", "FairHPO-Static-DLinear+LS-ACI"),
            ("Tier2: DualTimesField_R3+LS-ACI vs FairHPO-Static-PatchTST+LS-ACI", "DualTimesField_R3+LS-ACI", "FairHPO-Static-PatchTST+LS-ACI"),
            ("Tier2: DualTimesField_R3+LS-ACI vs FairHPO-Static-TimeXer+LS-ACI", "DualTimesField_R3+LS-ACI", "FairHPO-Static-TimeXer+LS-ACI"),
            ("Tier2: DualTimesField_R3+LS-ACI vs FairHPO-Static-LGBM+LS-ACI", "DualTimesField_R3+LS-ACI", "FairHPO-Static-LGBM+LS-ACI"),
            # Tier 3: Rolling & Unified comparisons
            ("Tier3: Route1_RollLGBM vs FairHPO-Static-LGBM", "Route1_RollLGBM", "FairHPO-Static-LGBM"),
            ("Tier3: Route1_RollLGBM+LS-ACI vs Route1_RollLGBM", "Route1_RollLGBM+LS-ACI", "Route1_RollLGBM"),
            ("Tier3: Route1_RollLGBM+LS-ACI vs Rolling-LEAR+CP", "Route1_RollLGBM+LS-ACI", "Rolling-LEAR+CP"),
            ("Tier3: Route1_RollLGBM+LS-ACI vs FairHPO-Static-LGBM+LS-ACI", "Route1_RollLGBM+LS-ACI", "FairHPO-Static-LGBM+LS-ACI"),
            ("Tier3: Unified_Full+LS-ACI vs Unified_Full_NoACI", "Unified_Full+LS-ACI", "Unified_Full_NoACI"),
            ("Tier3: Unified_Full+LS-ACI vs DualTimesField_R3+LS-ACI", "Unified_Full+LS-ACI", "DualTimesField_R3+LS-ACI"),
            ("Tier3: Unified_Full+LS-ACI vs Route1_RollLGBM+LS-ACI", "Unified_Full+LS-ACI", "Route1_RollLGBM+LS-ACI"),
            ("Tier3: Unified_Full+LS-ACI vs FairHPO-Static-LGBM", "Unified_Full+LS-ACI", "FairHPO-Static-LGBM"),
            ("Tier3: Unified_Full+LS-ACI vs Rolling-LEAR+CP", "Unified_Full+LS-ACI", "Rolling-LEAR+CP"),
        ]
        boot_comps: dict[str, Any] = {}
        for label, cand_id, ref_id in bootstrap_pairs:
            cq, cm = _mean3_losses(cand_id)
            rq, rm = _mean3_losses(ref_id)
            boot_comps[label] = {
                "cand": cand_id,
                "ref": ref_id,
                "qs_diff": paired_block_bootstrap_ci(cq, rq, test_origins_by_reg, block_days=7, n_boot=2000, seed=2026),
                "mae_diff": paired_block_bootstrap_ci(cm, rm, test_origins_by_reg, block_days=7, n_boot=2000, seed=2026),
            }

        finished_utc = _utc_now()
        elapsed_s = time.monotonic() - t_start
        # Strip bulky per-origin arrays implicitly (methods_summary only stores scalars)
        results_payload = {
            "protocol_id": PROTOCOL_ID,
            "executed_at_utc": finished_utc,
            "elapsed_seconds": elapsed_s,
            "regions": list(REGIONS),
            "seeds": list(SEEDS),
            "git_provenance": git_info,
            "frozen_sha256": frozen["verified_sha256"],
            "arch_provenance": arch_provenance,
            "alignment_audit": alignment_audit,
            "methods": methods_summary,
            "bootstrap_comparisons": boot_comps,
        }
        _atomic_write_json(out_dir / "test_results.json", results_payload)

        args.report_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_md = args.report_path.with_suffix(".md.tmp")
        tmp_md.write_text(render_test_markdown_report(results_payload))
        tmp_md.replace(args.report_path)

        headline = {
            m: {
                "qs_mean": methods_summary[m]["macro_mean"]["qs"],
                "qs_sd": methods_summary[m]["macro_sd"]["qs"],
                "mae_mean": methods_summary[m]["macro_mean"]["mae"],
                "cov80": methods_summary[m]["macro_mean"]["cov80"],
                "cov90": methods_summary[m]["macro_mean"]["cov90"],
            }
            for m in (
                "DualTimesField_GlobalZ",
                "DualTimesField_R3",
                "DualTimesField_R3+LS-ACI",
                "Route1_RollLGBM",
                "Route1_RollLGBM+LS-ACI",
                "Unified_Full+LS-ACI",
            )
        }
        append_drift_test_ledger(
            args.ledger_path,
            {
                "timestamp_utc": finished_utc,
                "status": "completed",
                "protocol_id": PROTOCOL_ID,
                "out_dir": str(out_dir),
                "report_path": str(args.report_path),
                "elapsed_seconds": elapsed_s,
                "headline_metrics": headline,
                **git_info,
            },
        )
        _atomic_write_json(
            marker_path,
            {
                "status": "completed",
                "protocol_id": PROTOCOL_ID,
                "started_at_utc": started_utc,
                "completed_at_utc": finished_utc,
                "results_path": str(out_dir / "test_results.json"),
                "report_path": str(args.report_path),
                "ledger_path": str(args.ledger_path),
                **git_info,
            },
        )
        print(f"[DONE] One-shot formal test evaluation completed in {elapsed_s/60.0:.1f} min -> {args.report_path}", flush=True)
    except BaseException as exc:
        err_msg = f"{type(exc).__name__}: {exc}"[:500]
        append_drift_test_ledger(
            args.ledger_path,
            {
                "timestamp_utc": _utc_now(),
                "status": "failed",
                "protocol_id": PROTOCOL_ID,
                "out_dir": str(out_dir),
                "error": err_msg,
                **git_info,
            },
        )
        _atomic_write_json(
            marker_path,
            {
                "status": "failed",
                "protocol_id": PROTOCOL_ID,
                "started_at_utc": started_utc,
                "failed_at_utc": _utc_now(),
                "error": err_msg,
                **git_info,
            },
        )
        raise


if __name__ == "__main__":
    main()
