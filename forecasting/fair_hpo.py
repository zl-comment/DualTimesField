"""Equal-budget, development-only HPO runner for fair baseline comparisons.

All trials fit strictly on ``train`` and score strictly on ``selection`` in
raw RRP ($/MWh) using the common five-quantile QS (2 * mean pinball). No test
split is ever loaded, predicted on, or inspected by HPO.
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
        "max_sigma": [0.35, 0.45, 0.6],
        "max_lam": [0.8, 1.0, 1.3],
        "max_mu": [0.6, 0.8, 1.0],
        "selection_metric": ["qs5", "nll"],
        "lr_scheduler": ["none", "cosine"],
    },
    "lear_cp": {
        "calibration_mode": ["asinh_cp", "asinh_signed_cp"],
        "include_daily_stats": [True, False],
        "tol": [1e-4, 1e-3],
        "max_iter": [5000, 10000],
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
        "dropout_rate": 0.1, "use_batch_norm": True, "max_sigma": 0.45, "max_lam": 1.0, "max_mu": 0.8,
        "selection_metric": "qs5", "lr_scheduler": "cosine",
    },
    "lear_cp": {
        "calibration_mode": "asinh_cp", "include_daily_stats": True,
        "tol": 1e-4, "max_iter": 5000,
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
        if model_kind in ("patchtst", "dlinear", "gatets_adapter"):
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
            "split": "selection",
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
) -> dict[str, float]:
    params = copy.deepcopy(trial_params)
    if model_kind in ("lightgbm", "xgboost"):
        tree_params = {
            "n_estimators": 2000, "early_stopping_rounds": 50,
            "selection_interval": 1, "n_jobs": 4, "selection_metric": "pinball",
        }
        if tree_overrides:
            tree_params.update(tree_overrides)
        tree_params.update(params)
        if model_kind == "xgboost":
            tree_params["device"] = device
        pred = fit_predict(model_kind, train, selection, hpo_eval, seed=seed, params=tree_params)
        return _score_selection_raw(hpo_eval, pred.quantiles, model_kind=model_kind, seed=seed)
    if model_kind == "lear_cp":
        if calibration is None:
            raise ValueError("lear_cp HPO requires a chronological calibration split (between selection and hpo_eval)")
        lear_params = dict(params)
        if tree_overrides:
            lear_params.update(tree_overrides)
        pred = fit_predict("lear_cp", train, selection, hpo_eval, calibration=calibration, seed=seed, params=lear_params)
        return _score_selection_raw(hpo_eval, pred.quantiles, model_kind=model_kind, seed=seed)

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
            fit_internal_asinh=bool((neural_overrides or {}).get("fit_internal_asinh", True)),
        )
        return _score_selection_raw(hpo_eval, pred.quantiles, model_kind=model_kind, seed=seed)
    cfg.setdefault("model_baselines", {})[model_kind] = params
    quantiles, _, _ = fit_neural(
        model_kind, train, selection, hpo_eval, cfg,
        seed=seed, epochs=epochs, batch_size=batch_size, learning_rate=lr,
        patience=patience, selection_metric="pinball", device=device,
        weight_decay=wd, lr_scheduler=lr_sched,
    )
    return _score_selection_raw(hpo_eval, quantiles, model_kind=model_kind, seed=seed)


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
) -> dict[str, Any]:
    """Run ``budget`` HPO trials on train/selection (or explicit hpo_eval) and return best config."""
    if model_kind == "lear_cp" and calibration is None:
        early_stop_split, cal_and_eval = purge_split_for_hpo(selection, early_stop_fraction=0.45)
        cal_split, hpo_eval_split = purge_split_for_hpo(cal_and_eval, early_stop_fraction=0.5)
    elif hpo_eval is None:
        early_stop_split, hpo_eval_split = purge_split_for_hpo(selection)
        cal_split = calibration
    else:
        early_stop_split, hpo_eval_split = selection, hpo_eval
        cal_split = calibration
    trials = sample_trials(model_kind, budget=budget, seed=seed)
    records = []
    best_record = None
    for index, trial_params in enumerate(trials):
        started = time.monotonic()
        metrics = _run_single_trial(
            model_kind, trial_params, train, early_stop_split, hpo_eval_split, base_config,
            seed=seed, device=device, calibration=cal_split, tree_overrides=tree_overrides,
            neural_overrides=neural_overrides,
        )
        record = {
            "trial": index,
            "params": trial_params,
            "selection_metrics": metrics,
            "seconds": time.monotonic() - started,
        }
        records.append(record)
        if best_record is None or metrics["qs"] < best_record["selection_metrics"]["qs"]:
            best_record = record

    result = {
        "model": model_kind,
        "budget": int(budget),
        "trials_executed": len(records),
        "seed": int(seed),
        "selection_metric": "raw_rrp_quantile_score_proxy",
        "price_transform": str(train.metadata.get("price_transform", "identity")),
        "best_trial": best_record["trial"],
        "best_params": best_record["params"],
        "best_selection_metrics": best_record["selection_metrics"],
        "trials": records,
    }
    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "hpo_trials.json").write_text(json.dumps(result, indent=2) + "\n")
        (out / "best_params.json").write_text(json.dumps(best_record, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--region", required=True, choices=("NSW1", "QLD1", "TAS1"))
    parser.add_argument("--model", required=True, choices=tuple(SEARCH_SPACES))
    parser.add_argument("--budget", type=int, default=DEFAULT_HPO_BUDGET)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    from .datasets import load_forecast_config
    cfg = load_forecast_config(args.config)
    splits = build_aligned_splits(
        cfg, args.region, split_names=("train", "selection"),
        end_exclusive=cfg["data"]["split_boundaries"]["selection"]["end_exclusive"],
    )
    run_equal_budget_hpo(
        args.model, splits["train"], splits["selection"], cfg,
        budget=args.budget, seed=args.seed, device=args.device, output_dir=args.output,
    )


if __name__ == "__main__":
    main()
