"""Equal-budget, development-only HPO runner for fair baseline comparisons.

All trials fit strictly on ``train`` and score strictly on a unified dev
evaluation slice (either explicit ``hpo_eval`` or the purged tail of
``selection``) in raw RRP ($/MWh) using the common five-quantile QS. No test
split is ever loaded, predicted on, or inspected by HPO.

Supports:
- Incremental per-trial JSON persistence and flushed progress logs
- Per-trial raw prediction NPZ saving for post-hoc diagnostics
- Identical ``hpo_eval`` window across all models including ``lear_cp``
- Multi-seed secondary dev evaluation on ``calibration`` (2022H2)
"""
from __future__ import annotations

import argparse
import copy
import itertools
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from .aligned_baselines import fit_predict
from .aligned_inputs import AlignedSplit, _array_hash, build_aligned_splits
from .aligned_runner import fit_neural
from .aligned_scoring import QUANTILE_LEVELS, make_prediction_artifact, score_predictions

DEFAULT_HPO_BUDGET = 12



def _device_metadata(device: str) -> dict[str, Any]:
    import torch
    info: dict[str, Any] = {"device_requested": str(device), "torch_version": torch.__version__}
    if str(device).startswith("cuda") and torch.cuda.is_available():
        dev = torch.device(device)
        idx = dev.index if dev.index is not None else torch.cuda.current_device()
        info["device_resolved"] = f"cuda:{idx}"
        info["cuda_device_name"] = torch.cuda.get_device_name(idx)
    else:
        info["device_resolved"] = str(device)
    return info

def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    tmp.replace(path)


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
    return AlignedSplit(inputs, actual, origins, target_times, meta, target, None)


def purge_split_for_hpo(selection: AlignedSplit, *, early_stop_fraction: float = 0.6) -> tuple[AlignedSplit, AlignedSplit]:
    """Chronologically partition ``selection`` into early-stop and purged HPO-eval slices."""
    n = len(selection)
    if not (0.1 <= early_stop_fraction <= 0.9):
        raise ValueError("early_stop_fraction must be within [0.1, 0.9]")
    cut = max(1, int(n * early_stop_fraction))
    if cut >= n:
        raise ValueError("Selection split too short to partition chronologically; pass hpo_eval explicitly")
    max_target_plus_step = int(np.max(selection.target_time_unix[:cut])) + 3600
    later = np.flatnonzero(selection.origin_unix >= max_target_plus_step)
    later = later[later >= cut]
    if not len(later):
        raise ValueError("Selection split too short after purging overlapping targets; pass hpo_eval explicitly")
    return (
        _slice_split(selection, 0, cut, label="selection_early_stop"),
        _slice_split(selection, int(later[0]), n, label="selection_hpo_eval"),
    )


def purge_three_way_for_hpo(
    selection: AlignedSplit,
    *,
    early_stop_fraction: float = 0.6,
    lear_early_fraction: float = 0.55,
) -> tuple[AlignedSplit, AlignedSplit, AlignedSplit]:
    """Partition ``selection`` so ``hpo_eval`` is identical to ``purge_split_for_hpo``."""
    pre_eval, hpo_eval = purge_split_for_hpo(selection, early_stop_fraction=early_stop_fraction)
    lear_early, lear_cal = purge_split_for_hpo(pre_eval, early_stop_fraction=lear_early_fraction)
    return (
        _slice_split(lear_early, 0, len(lear_early), label="selection_lear_early_stop"),
        _slice_split(lear_cal, 0, len(lear_cal), label="selection_lear_calibration"),
        hpo_eval,
    )


SEARCH_SPACES: dict[str, dict[str, list[Any]]] = {
    "lightgbm": {
        "learning_rate": [0.03, 0.05, 0.08],
        "num_leaves": [15, 31, 63],
        "min_child_samples": [20, 50, 100],
        "subsample": [0.8, 1.0],
        "colsample_bytree": [0.7, 0.8, 1.0],
        "reg_lambda": [0.0, 1.0, 5.0],
    },
    "xgboost": {
        "learning_rate": [0.03, 0.05, 0.08],
        "max_depth": [4, 6, 8],
        "min_child_weight": [1.0, 5.0, 20.0],
        "subsample": [0.8, 1.0],
        "colsample_bytree": [0.7, 0.8, 1.0],
        "reg_lambda": [1.0, 5.0],
    },
    "patchtst": {
        "learning_rate": [1e-4, 3e-4, 1e-3],
        "weight_decay": [1e-5, 1e-4, 1e-3],
        "dropout": [0.1, 0.2],
        "d_model": [64, 128],
        "adapter_hidden": [64, 128],
        "lr_scheduler": ["none", "cosine"],
    },
    "dlinear": {
        "learning_rate": [3e-4, 1e-3, 3e-3],
        "weight_decay": [1e-5, 1e-4, 1e-3],
        "kernel": [13, 25],
        "adapter_hidden": [64, 128],
        "adapter_dropout": [0.05, 0.15],
        "lr_scheduler": ["none", "cosine"],
    },
    "linear": {
        "learning_rate": [3e-4, 1e-3, 3e-3],
        "weight_decay": [1e-5, 1e-4, 1e-3],
        "adapter_hidden": [64, 128, 256],
        "adapter_dropout": [0.0, 0.1, 0.2],
        "lr_scheduler": ["none", "cosine"],
    },
    "gatets_adapter": {
        "learning_rate": [3e-4, 1e-3, 3e-3],
        "weight_decay": [1e-5, 1e-4, 1e-3],
        "dropout": [0.1, 0.2],
        "adapter_hidden": [64, 128],
        "lr_scheduler": ["none", "cosine"],
    },
    "timexer": {
        "learning_rate": [1e-4, 3e-4, 1e-3],
        "weight_decay": [1e-5, 1e-4, 1e-3],
        "d_model": [128, 256],
        "e_layers": [2, 3],
        "dropout": [0.1, 0.2],
        "lr_scheduler": ["none", "cosine"],
    },
    "mlp": {
        "learning_rate": [3e-4, 1e-3, 3e-3],
        "weight_decay": [1e-5, 1e-4, 1e-3],
        "hidden": [64, 128, 256],
        "layers": [1, 2],
        "dropout": [0.0, 0.1, 0.2],
        "lr_scheduler": ["none", "cosine"],
    },
    "ddnn_jsu": {
        "learning_rate": [1e-4, 3e-4, 1e-3],
        "weight_decay": [1e-5, 1e-4, 1e-3],
        "hidden_dims": [[128, 64], [256, 128]],
        "dropout_rate": [0.05, 0.1, 0.2],
        "use_batch_norm": [False, True],
        "max_sigma": [0.6, 1.0, 1.8],
        "max_lam": [1.5, 3.0, 5.0],
        "max_mu": [1.0, 1.5, 2.0],
        "selection_metric": ["qs5", "nll"],
        "lr_scheduler": ["none", "cosine"],
    },
    "lear_cp": {
        "calibration_mode": ["asinh_cp", "asinh_signed_cp"],
        "include_daily_stats": [True, False],
        "tol": [1e-4, 1e-3],
        "max_iter": [5000, 10000],
    },
    "full": {
        "learning_rate": [1e-4, 3e-4, 1e-3],
        "weight_decay": [1e-5, 1e-4, 1e-3],
        "hidden_dim": [64, 96],
        "num_layers": [2, 3],
        "calibrator_hidden": [32, 64],
        "lr_scheduler": ["none", "cosine"],
    },
}

DEFAULT_ANCHORS: dict[str, dict[str, Any]] = {
    "lightgbm": {
        "learning_rate": 0.05, "num_leaves": 31, "min_child_samples": 50,
        "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 0.0,
    },
    "xgboost": {
        "learning_rate": 0.05, "max_depth": 6, "min_child_weight": 1.0,
        "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0,
    },
    "patchtst": {
        "learning_rate": 3e-4, "weight_decay": 1e-4, "dropout": 0.2,
        "d_model": 128, "adapter_hidden": 64, "lr_scheduler": "cosine",
        "adapter_type": "nonlinear",
    },
    "dlinear": {
        "learning_rate": 1e-3, "weight_decay": 1e-4, "kernel": 25,
        "adapter_hidden": 64, "adapter_dropout": 0.1, "lr_scheduler": "cosine",
        "adapter_type": "nonlinear",
    },
    "linear": {
        "learning_rate": 1e-3, "weight_decay": 1e-4,
        "adapter_hidden": 64, "adapter_dropout": 0.1, "lr_scheduler": "cosine",
        "adapter_type": "nonlinear",
    },
    "gatets_adapter": {
        "learning_rate": 1e-3, "weight_decay": 1e-4, "dropout": 0.1,
        "adapter_hidden": 64, "lr_scheduler": "cosine", "adapter_type": "nonlinear",
    },
    "timexer": {
        "learning_rate": 3e-4, "weight_decay": 1e-4, "d_model": 128,
        "e_layers": 2, "dropout": 0.1, "lr_scheduler": "cosine",
    },
    "mlp": {
        "learning_rate": 1e-3, "weight_decay": 1e-4, "hidden": 128,
        "layers": 2, "dropout": 0.1, "use_layer_norm": True, "lr_scheduler": "cosine",
    },
    "ddnn_jsu": {
        "learning_rate": 3e-4, "weight_decay": 1e-4, "hidden_dims": [128, 64],
        "dropout_rate": 0.1, "use_batch_norm": True, "max_sigma": 1.0,
        "max_lam": 3.0, "max_mu": 1.5, "selection_metric": "qs5", "lr_scheduler": "cosine",
    },
    "lear_cp": {
        "calibration_mode": "asinh_cp", "include_daily_stats": True,
        "tol": 1e-4, "max_iter": 5000,
    },
    "full": {
        "learning_rate": 3e-4, "weight_decay": 1e-4, "hidden_dim": 64,
        "num_layers": 3, "calibrator_hidden": 32, "lr_scheduler": "cosine",
    },
}


def sample_trials(model_kind: str, *, budget: int = DEFAULT_HPO_BUDGET, seed: int = 2026) -> list[dict[str, Any]]:
    """Deterministically sample up to ``budget`` unique trial configs (trial 0 = anchor)."""
    if model_kind not in SEARCH_SPACES:
        raise ValueError(f"Unsupported HPO model: {model_kind}")
    if budget < 1:
        raise ValueError("HPO budget must be at least 1")
    space = SEARCH_SPACES[model_kind]
    keys = list(space.keys())
    all_combos = [dict(zip(keys, vals)) for vals in itertools.product(*(space[k] for k in keys))]
    anchor = copy.deepcopy(DEFAULT_ANCHORS[model_kind])
    trials = [anchor]
    if budget == 1:
        return trials
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(all_combos))
    seen = {json.dumps(anchor, sort_keys=True)}
    for idx in order:
        cand = copy.deepcopy(all_combos[int(idx)])
        if model_kind in ("patchtst", "dlinear", "linear", "gatets_adapter"):
            cand["adapter_type"] = "nonlinear"
        if model_kind == "mlp":
            cand["use_layer_norm"] = cand["layers"] > 1
        sig = json.dumps(cand, sort_keys=True)
        if sig in seen:
            continue
        seen.add(sig)
        trials.append(cand)
        if len(trials) >= budget:
            break
    return trials


def _score_selection_raw(selection: AlignedSplit, quantiles: np.ndarray, *, model_kind: str, seed: int) -> dict[str, float]:
    sorted_q = np.sort(np.asarray(quantiles, dtype=np.float64), axis=-1)
    point = sorted_q[..., 2]
    artifact = make_prediction_artifact(
        actual=selection.actual,
        origin_unix=selection.origin_unix,
        target_time_unix=selection.target_time_unix,
        quantiles=sorted_q,
        point=point,
        quantile_levels=QUANTILE_LEVELS,
        metadata={
            "protocol_id": str(selection.metadata.get("protocol_id", "fair-hpo-v1")),
            "split": str(selection.metadata.get("split", "selection")),
            "region": str(selection.metadata.get("region", "unknown")),
            "seed": seed,
            "model": model_kind,
            "source": f"fair_hpo:{model_kind}",
            "input_hash": str(selection.metadata.get("input_hash", "")),
            "sample_hash": str(selection.metadata.get("sample_hash", "")),
            "preprocessing_hash": str(selection.metadata.get("preprocessing_hash", "")),
            "prediction_space": "raw_rrp",
            "output_type": "quantile",
        },
    )
    scores = score_predictions(artifact)
    return {
        "qs": float(scores["quantile_score_proxy"]),
        "mae": float(scores["mae"]),
        "rmse_pooled": float(scores["rmse_pooled"]),
        "coverage_80": float(scores["coverage_80"]),
        "coverage_90": float(scores["coverage_90"]),
    }


def _run_single_trial(
    model_kind: str,
    trial_params: dict[str, Any],
    train: AlignedSplit,
    selection: AlignedSplit,
    hpo_eval: AlignedSplit,
    base_config: dict[str, Any],
    *,
    seed: int,
    device: str,
    calibration: AlignedSplit | None = None,
    tree_overrides: dict[str, Any] | None = None,
    neural_overrides: dict[str, Any] | None = None,
) -> tuple[dict[str, float], np.ndarray, dict[str, Any]]:
    params = copy.deepcopy(trial_params)
    if model_kind in ("lightgbm", "xgboost"):
        tree_params = {
            "n_estimators": 2000, "early_stopping_rounds": 50,
            "selection_interval": 1, "n_jobs": 8, "selection_metric": "pinball",
        }
        if tree_overrides:
            tree_params.update(tree_overrides)
        tree_params.update(params)
        if model_kind == "xgboost":
            tree_params["device"] = device
        pred = fit_predict(model_kind, train, selection, hpo_eval, seed=seed, params=tree_params)
        return (
            _score_selection_raw(hpo_eval, pred.quantiles, model_kind=model_kind, seed=seed),
            np.asarray(pred.quantiles, dtype=np.float64),
            {"selected_rounds": pred.metadata.get("selected_rounds")},
        )

    if model_kind == "lear_cp":
        if calibration is None:
            raise ValueError("lear_cp HPO requires a chronological calibration split (between selection and hpo_eval)")
        lear_params = dict(params)
        if tree_overrides:
            lear_params.update(tree_overrides)
        pred = fit_predict("lear_cp", train, selection, hpo_eval, calibration=calibration, seed=seed, params=lear_params)
        return (
            _score_selection_raw(hpo_eval, pred.quantiles, model_kind=model_kind, seed=seed),
            np.asarray(pred.quantiles, dtype=np.float64),
            {"vst_mode": pred.metadata.get("vst_mode"), "calibration_mode": pred.metadata.get("calibration_mode")},
        )

    cfg = copy.deepcopy(base_config)
    training = cfg.setdefault("training", {})
    epochs = int((neural_overrides or {}).get("epochs", training.get("epochs", 100)))
    patience = int((neural_overrides or {}).get("patience", training.get("patience", 15)))
    batch_size = int(params.pop("batch_size", (neural_overrides or {}).get("batch_size", training.get("batch_size", 256))))
    lr = float(params.pop("learning_rate"))
    wd = float(params.pop("weight_decay", training.get("weight_decay", 1e-4)))
    lr_sched = params.pop("lr_scheduler", None)

    if model_kind == "ddnn_jsu":
        from .ddnn_jsu.model import fit_ddnn_jsu
        pred = fit_ddnn_jsu(
            train, selection, hpo_eval,
            seed=seed, epochs=epochs, batch_size=batch_size,
            learning_rate=lr, weight_decay=wd, patience=patience,
            device=device, params=params, lr_scheduler=lr_sched,
            fit_internal_asinh=bool((neural_overrides or {}).get("fit_internal_asinh", False)),
        )
        hist = pred.metadata.get("training_history", {})
        return (
            _score_selection_raw(hpo_eval, pred.quantiles, model_kind=model_kind, seed=seed),
            np.asarray(pred.quantiles, dtype=np.float64),
            {"best_epoch": hist.get("best_epoch"), "epochs_executed": hist.get("epochs_executed"),
             "vst_mode": pred.metadata.get("vst_mode")},
        )

    if model_kind == "full":
        cfg.setdefault("model", {}).update(params)
    else:
        cfg.setdefault("model_baselines", {})[model_kind] = params
    quantiles, _, meta = fit_neural(
        model_kind, train, selection, hpo_eval, cfg,
        seed=seed, epochs=epochs, batch_size=batch_size, learning_rate=lr,
        patience=patience, selection_metric="pinball", device=device,
        weight_decay=wd, lr_scheduler=lr_sched,
    )
    return (
        _score_selection_raw(hpo_eval, quantiles, model_kind=model_kind, seed=seed),
        np.asarray(quantiles, dtype=np.float64),
        {"best_epoch": meta.get("best_epoch"), "epochs_executed": meta.get("epochs_executed")},
    )


def _save_trial_predictions(path: Path, split: AlignedSplit, quantiles: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        quantiles=np.asarray(quantiles, dtype=np.float64),
        actual=np.asarray(split.actual, dtype=np.float64),
        origin_unix=np.asarray(split.origin_unix, dtype=np.int64),
        target_time_unix=np.asarray(split.target_time_unix, dtype=np.int64),
    )


def run_equal_budget_hpo(
    model_kind: str,
    train: AlignedSplit,
    selection: AlignedSplit,
    base_config: dict[str, Any],
    *,
    hpo_eval: AlignedSplit | None = None,
    calibration: AlignedSplit | None = None,
    budget: int = DEFAULT_HPO_BUDGET,
    seed: int = 2026,
    device: str = "cpu",
    output_dir: Path | None = None,
    tree_overrides: dict[str, Any] | None = None,
    neural_overrides: dict[str, Any] | None = None,
    save_trial_predictions: bool = True,
) -> dict[str, Any]:
    """Run ``budget`` HPO trials on train/selection and incrementally persist results."""
    if model_kind == "lear_cp" and calibration is None:
        if hpo_eval is None:
            early_stop_split, cal_split, hpo_eval_split = purge_three_way_for_hpo(selection)
        else:
            early_stop_split, cal_split = purge_split_for_hpo(selection, early_stop_fraction=0.55)
            hpo_eval_split = hpo_eval
    elif hpo_eval is None:
        early_stop_split, hpo_eval_split = purge_split_for_hpo(selection)
        cal_split = calibration
    else:
        early_stop_split, hpo_eval_split = selection, hpo_eval
        cal_split = calibration

    trials = sample_trials(model_kind, budget=budget, seed=seed)
    records = []
    best_record = None
    out = Path(output_dir) if output_dir is not None else None

    for index, trial_params in enumerate(trials):
        started = time.monotonic()
        metrics, quantiles, diag = _run_single_trial(
            model_kind, trial_params, train, early_stop_split, hpo_eval_split, base_config,
            seed=seed, device=device, calibration=cal_split,
            tree_overrides=tree_overrides, neural_overrides=neural_overrides,
        )
        elapsed = time.monotonic() - started
        record = {
            "trial": index,
            "params": trial_params,
            "selection_metrics": metrics,
            "diagnostics": diag,
            "seconds": elapsed,
        }
        records.append(record)
        if best_record is None or metrics["qs"] < best_record["selection_metrics"]["qs"]:
            best_record = record

        if out is not None:
            if save_trial_predictions:
                _save_trial_predictions(out / "trials" / f"trial_{index:02d}.npz", hpo_eval_split, quantiles)
            snapshot = {
                "model": model_kind,
                "budget": int(budget),
                "trials_executed": len(records),
                "complete": len(records) == len(trials),
                "seed": int(seed),
                "device": _device_metadata(device),
                "selection_metric": "raw_rrp_quantile_score_proxy",
                "price_transform": str(train.metadata.get("price_transform", "identity")),
                "hpo_eval_sample_hash": str(hpo_eval_split.metadata.get("sample_hash", "")),
                "best_trial": best_record["trial"],
                "best_params": best_record["params"],
                "best_selection_metrics": best_record["selection_metrics"],
                "trials": records,
            }
            _atomic_write_json(out / "hpo_trials.json", snapshot)
            _atomic_write_json(out / "best_params.json", best_record)

        print(
            f"[fair_hpo] {model_kind} trial={index + 1}/{len(trials)} "
            f"qs={metrics['qs']:.3f} mae={metrics['mae']:.3f} rmse={metrics['rmse_pooled']:.3f} "
            f"best_qs={best_record['selection_metrics']['qs']:.3f} (t={best_record['trial']}) "
            f"diag={diag} ({elapsed:.1f}s)",
            flush=True,
        )

    return {
        "model": model_kind,
        "budget": int(budget),
        "trials_executed": len(records),
        "complete": True,
        "seed": int(seed),
        "device": _device_metadata(device),
        "selection_metric": "raw_rrp_quantile_score_proxy",
        "price_transform": str(train.metadata.get("price_transform", "identity")),
        "hpo_eval_sample_hash": str(hpo_eval_split.metadata.get("sample_hash", "")),
        "best_trial": best_record["trial"],
        "best_params": best_record["params"],
        "best_selection_metrics": best_record["selection_metrics"],
        "trials": records,
    }


def evaluate_frozen_on_dev(
    model_kind: str,
    best_params: dict[str, Any],
    train: AlignedSplit,
    selection: AlignedSplit,
    dev_eval: AlignedSplit,
    base_config: dict[str, Any],
    *,
    calibration: AlignedSplit | None = None,
    seeds: tuple[int, ...] = (2026, 2027, 2028),
    device: str = "cpu",
    output_dir: Path | None = None,
    tree_overrides: dict[str, Any] | None = None,
    neural_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate one frozen HPO config across multiple seeds on a secondary dev split (e.g. 2022H2)."""
    if dev_eval.metadata.get("split") == "test":
        raise ValueError("evaluate_frozen_on_dev refuses to evaluate on the test split")
    per_seed = []
    for seed in seeds:
        started = time.monotonic()
        metrics, quantiles, diag = _run_single_trial(
            model_kind, best_params, train, selection, dev_eval, base_config,
            seed=int(seed), device=device, calibration=calibration,
            tree_overrides=tree_overrides, neural_overrides=neural_overrides,
        )
        elapsed = time.monotonic() - started
        row = {"seed": int(seed), "metrics": metrics, "diagnostics": diag, "seconds": elapsed}
        per_seed.append(row)
        if output_dir is not None:
            out = Path(output_dir)
            _save_trial_predictions(out / f"seed{seed}.npz", dev_eval, quantiles)
    summary = {
        "model": model_kind,
        "dev_split": str(dev_eval.metadata.get("split", "calibration")),
        "dev_sample_hash": str(dev_eval.metadata.get("sample_hash", "")),
        "price_transform": str(train.metadata.get("price_transform", "identity")),
        "params": best_params,
        "device": _device_metadata(device),
        "seeds": list(seeds),
        "qs_mean": float(np.mean([r["metrics"]["qs"] for r in per_seed])),
        "qs_std": float(np.std([r["metrics"]["qs"] for r in per_seed], ddof=1)) if len(per_seed) > 1 else 0.0,
        "mae_mean": float(np.mean([r["metrics"]["mae"] for r in per_seed])),
        "mae_std": float(np.std([r["metrics"]["mae"] for r in per_seed], ddof=1)) if len(per_seed) > 1 else 0.0,
        "rmse_mean": float(np.mean([r["metrics"]["rmse_pooled"] for r in per_seed])),
        "per_seed": per_seed,
    }
    if output_dir is not None:
        _atomic_write_json(Path(output_dir) / "dev_eval.json", summary)
    return summary




PREDECLARED_TOPK_RULE = (
    "Among the top-K distinct HPO trials ranked by 2022H1 hpo_eval QS (ascending), "
    "evaluate each across --eval-seeds on 2022H2 (calibration split) and select the "
    "finalist with the lowest 3-seed mean 2022H2 QS (tie-breaker: lowest 2022H1 QS, then trial index)."
)


def evaluate_topk_on_dev(
    model_kind: str,
    hpo_result: dict[str, Any],
    train: AlignedSplit,
    selection: AlignedSplit,
    dev_eval: AlignedSplit,
    base_config: dict[str, Any],
    *,
    topk: int = 3,
    calibration: AlignedSplit | None = None,
    seeds: tuple[int, ...] = (2026, 2027, 2028),
    device: str = "cpu",
    output_dir: Path | None = None,
    tree_overrides: dict[str, Any] | None = None,
    neural_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate top-K HPO trials across multiple seeds on 2022H2 using a pre-declared frozen rule."""
    if topk < 1:
        raise ValueError("topk must be >= 1")
    if dev_eval.metadata.get("split") == "test":
        raise ValueError("evaluate_topk_on_dev refuses to evaluate on the test split")
    ranked = sorted(
        hpo_result["trials"],
        key=lambda r: (float(r["selection_metrics"]["qs"]), int(r["trial"])),
    )[:topk]

    candidates = []
    out = Path(output_dir) if output_dir is not None else None
    for rank_idx, record in enumerate(ranked, start=1):
        trial_idx = int(record["trial"])
        cand_dir = (out / f"rank_{rank_idx}_trial_{trial_idx:02d}") if out is not None else None
        dev_summary = evaluate_frozen_on_dev(
            model_kind,
            record["params"],
            train,
            selection,
            dev_eval,
            base_config,
            calibration=calibration,
            seeds=seeds,
            device=device,
            output_dir=cand_dir,
            tree_overrides=tree_overrides,
            neural_overrides=neural_overrides,
        )
        candidates.append({
            "hpo_rank": rank_idx,
            "trial": trial_idx,
            "params": record["params"],
            "hpo_eval_metrics": record["selection_metrics"],
            "dev_2022h2": dev_summary,
        })
        print(
            f"[fair_hpo/2022H2] {model_kind} hpo_rank={rank_idx} trial={trial_idx} "
            f"hpo_qs={record['selection_metrics']['qs']:.3f} -> "
            f"2022h2_qs={dev_summary['qs_mean']:.3f}+/-{dev_summary['qs_std']:.3f} "
            f"2022h2_mae={dev_summary['mae_mean']:.3f}+/-{dev_summary['mae_std']:.3f}",
            flush=True,
        )

    winner = min(
        candidates,
        key=lambda c: (
            float(c["dev_2022h2"]["qs_mean"]),
            float(c["hpo_eval_metrics"]["qs"]),
            int(c["trial"]),
        ),
    )
    summary = {
        "model": model_kind,
        "selection_rule": PREDECLARED_TOPK_RULE,
        "topk": int(topk),
        "seeds": list(seeds),
        "device": _device_metadata(device),
        "price_transform": str(train.metadata.get("price_transform", "identity")),
        "hpo_eval_sample_hash": str(hpo_result.get("hpo_eval_sample_hash", "")),
        "dev_sample_hash": str(dev_eval.metadata.get("sample_hash", "")),
        "selected_trial": winner["trial"],
        "selected_hpo_rank": winner["hpo_rank"],
        "selected_params": winner["params"],
        "selected_hpo_eval_metrics": winner["hpo_eval_metrics"],
        "selected_dev_2022h2": winner["dev_2022h2"],
        "candidates": candidates,
    }
    if out is not None:
        _atomic_write_json(out / "topk_2022h2_summary.json", summary)
        _atomic_write_json(out.parent / "frozen_best.json", {
            "model": model_kind,
            "selection_rule": PREDECLARED_TOPK_RULE,
            "selected_trial": winner["trial"],
            "selected_hpo_rank": winner["hpo_rank"],
            "params": winner["params"],
            "hpo_eval_metrics": winner["hpo_eval_metrics"],
            "dev_2022h2_summary": {
                k: winner["dev_2022h2"][k]
                for k in ("qs_mean", "qs_std", "mae_mean", "mae_std", "rmse_mean", "seeds", "device")
            },
        })
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--region", required=True, choices=("NSW1", "QLD1", "TAS1"))
    parser.add_argument("--model", required=True, choices=tuple(SEARCH_SPACES))
    parser.add_argument("--budget", type=int, default=DEFAULT_HPO_BUDGET)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--n-jobs", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--eval-2022h2", action="store_true",
                        help="Evaluate top-K HPO finalists across seeds on 2022H2 (calibration split).")
    parser.add_argument("--eval-2022h2-topk", type=int, default=0,
                        help="Number of top HPO finalists to evaluate on 2022H2 (implies --eval-2022h2; default 3 if --eval-2022h2).")
    parser.add_argument("--eval-seeds", type=int, nargs="+", default=[2026, 2027, 2028])
    args = parser.parse_args()

    topk = args.eval_2022h2_topk if args.eval_2022h2_topk > 0 else (3 if args.eval_2022h2 else 0)
    run_2022h2 = topk > 0
    from .datasets import load_forecast_config
    cfg = load_forecast_config(args.config)
    split_names = ("train", "selection", "calibration") if run_2022h2 else ("train", "selection")
    end_key = "calibration" if run_2022h2 else "selection"
    splits = build_aligned_splits(
        cfg, args.region, split_names=split_names,
        end_exclusive=cfg["data"]["split_boundaries"][end_key]["end_exclusive"],
    )
    tree_ov = {"n_jobs": int(args.n_jobs)} if args.model in ("lightgbm", "xgboost") else None
    result = run_equal_budget_hpo(
        args.model, splits["train"], splits["selection"], cfg,
        budget=args.budget, seed=args.seed, device=args.device,
        output_dir=args.output, tree_overrides=tree_ov,
    )
    if run_2022h2:
        if args.model == "lear_cp":
            early, cal = purge_split_for_hpo(splits["selection"], early_stop_fraction=0.55)
        else:
            early, cal = splits["selection"], None
        evaluate_topk_on_dev(
            args.model, result, splits["train"], early, splits["calibration"], cfg,
            topk=topk, calibration=cal, seeds=tuple(args.eval_seeds),
            device=args.device, output_dir=args.output / "topk_2022h2",
            tree_overrides=tree_ov,
        )


if __name__ == "__main__":
    main()
