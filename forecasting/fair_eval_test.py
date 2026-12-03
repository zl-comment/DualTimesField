"""Controlled one-shot final test-split evaluator (Step 4).

Strictly requires pre-frozen ``frozen_best.json`` from dev HPO + Top-K 2022H2
selection, prevents duplicate execution via a per-output execution marker file,
matches the development early-stopping split contract, saves full predictions,
records git commit and dataset hashes, and appends to the project test-usage
ledger. Never performs hyperparameter or model selection on the test split.

The ledger is written twice per run: a ``started`` entry before any test label
is scored and a ``completed`` entry afterwards, so an interrupted run leaves an
audit trail. Ledger writes take an exclusive file lock because many evaluations
run in parallel. The command-line entry point records a ``failed`` entry when an
evaluation raises, and the execution marker (which blocks any re-run) is set to
``failed``.

Log output carries timing and training diagnostics only; test scores go to
``test_metrics.json`` and the ledger, so nothing has to be read off a log.
"""
from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import json
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

from .aligned_inputs import AlignedSplit, build_aligned_splits
from .aligned_scoring import QUANTILE_LEVELS, make_prediction_artifact, score_predictions
from .fair_hpo import (
    SEARCH_SPACES,
    _atomic_write_json,
    _device_metadata,
    _run_single_trial,
    purge_split_for_hpo,
)

MARKER_FILENAME = ".test_eval_executed.json"
DEFAULT_LEDGER_PATH = Path("docs/research/fair_baselines_test_ledger.json")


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


def load_frozen_best(frozen_path: Path, *, expected_model: str | None = None) -> dict[str, Any]:
    """Load and validate a frozen configuration; fail loudly if missing or malformed."""
    path = Path(frozen_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Refusing to run test evaluation: missing frozen_best.json at {path}"
        )
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict) or not isinstance(payload.get("params"), dict):
        raise ValueError(f"Invalid frozen_best.json payload at {path}: missing 'params' dict")
    if expected_model is not None and payload.get("model") != expected_model:
        raise ValueError(
            f"Model mismatch in {path}: expected {expected_model!r}, got {payload.get('model')!r}"
        )
    return payload


def _resolve_early_stop_split(selection: AlignedSplit, early_stop_mode: str) -> AlignedSplit:
    if early_stop_mode == "selection_full":
        return selection
    if early_stop_mode == "selection_60pct":
        early, _ = purge_split_for_hpo(selection, early_stop_fraction=0.6)
        return early
    raise ValueError(f"Unsupported early_stop_mode: {early_stop_mode}")


def load_test_eval_config(config_path: str | Path) -> dict[str, Any]:
    """Load the frozen dev config and extend its data cutoff through the test split.

    The dev config deliberately stops loading at ``2023-01-01`` so that no test row is
    ever read during development. ``_prepare_config`` takes the earliest of the requested
    split end and that cutoff, so the one-shot evaluator must lift it to the test boundary.
    """
    from .datasets import load_forecast_config

    config = load_forecast_config(config_path)
    test_end = config["data"]["split_boundaries"]["test"]["end_exclusive"]
    config["data"]["load_end_exclusive"] = str(test_end)
    return config


def append_test_ledger(ledger_path: Path, entry: dict[str, Any]) -> list[dict[str, Any]]:
    """Atomically append one entry to the test-usage ledger under an exclusive file lock."""
    path = Path(ledger_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_name(path.name + ".lock")
    with open(lock_path, "a") as lock_handle:
        fcntl.flock(lock_handle, fcntl.LOCK_EX)
        try:
            if path.is_file():
                existing = json.loads(path.read_text())
                if isinstance(existing, dict) and isinstance(existing.get("entries"), list):
                    entries = list(existing["entries"])
                elif isinstance(existing, list):
                    entries = list(existing)
                else:
                    raise ValueError(f"Unexpected test ledger format at {path}")
            else:
                entries = []
            record = dict(entry)
            record["entry_id"] = len(entries) + 1
            entries.append(record)
            _atomic_write_json(path, {"protocol_id": "fair-baselines-v1", "entries": entries})
        finally:
            fcntl.flock(lock_handle, fcntl.LOCK_UN)
    return entries


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def record_failure(output_dir: Path, ledger_path: Path, error: BaseException) -> bool:
    """Mark an ``in_progress`` evaluation as ``failed`` and log it; completed runs are left alone.

    The marker keeps blocking automatic re-execution: re-running a failed cell is a deliberate
    act that leaves its own ``started`` entry, so every attempt stays in the ledger.
    """
    marker_path = Path(output_dir) / MARKER_FILENAME
    if not marker_path.is_file():
        return False
    marker = json.loads(marker_path.read_text())
    if marker.get("status") != "in_progress":
        return False
    message = f"{type(error).__name__}: {error}"[:500]
    append_test_ledger(
        ledger_path,
        {
            "timestamp_utc": _utc_now(),
            "status": "failed",
            "model": marker.get("model"),
            "region": marker.get("region"),
            "seeds": marker.get("seeds"),
            "output_dir": str(output_dir),
            "error": message,
            **{key: marker[key] for key in ("git_commit", "git_short_commit", "git_dirty") if key in marker},
        },
    )
    _atomic_write_json(
        marker_path, {**marker, "status": "failed", "failed_at_utc": _utc_now(), "error": message}
    )
    print(
        f"[fair_eval_test] {marker.get('model')}/{marker.get('region')} FAILED: {message}",
        flush=True,
    )
    return True


def evaluate_frozen_on_test(
    model_kind: str,
    frozen_best_path: Path,
    train: AlignedSplit,
    selection: AlignedSplit,
    test_split: AlignedSplit,
    base_config: dict[str, Any],
    *,
    output_dir: Path,
    ledger_path: Path = DEFAULT_LEDGER_PATH,
    calibration: AlignedSplit | None = None,
    seeds: tuple[int, ...] = (2026, 2027, 2028),
    device: str = "cpu",
    early_stop_mode: str = "selection_full",
    tree_overrides: dict[str, Any] | None = None,
    neural_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run one-shot test evaluation strictly from a frozen config with anti-duplicate guards."""
    if model_kind not in SEARCH_SPACES and model_kind != "rolling_lear_cp":
        raise ValueError(f"Unsupported model for frozen test evaluation: {model_kind}")
    if test_split.metadata.get("split") != "test":
        raise ValueError(
            f"evaluate_frozen_on_test requires split=='test', got {test_split.metadata.get('split')!r}"
        )

    out = Path(output_dir)
    marker_path = out / MARKER_FILENAME
    if marker_path.exists():
        raise FileExistsError(
            f"Refusing duplicate test evaluation: marker already exists at {marker_path}"
        )

    frozen = load_frozen_best(frozen_best_path, expected_model=model_kind)
    early_stop_split = _resolve_early_stop_split(selection, early_stop_mode)
    git_info = _git_provenance()
    region = str(test_split.metadata.get("region", "unknown"))
    test_sample_hash = str(test_split.metadata.get("sample_hash", ""))
    started_utc = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    _atomic_write_json(
        marker_path,
        {
            "status": "in_progress",
            "model": model_kind,
            "region": region,
            "seeds": list(seeds),
            "started_at_utc": started_utc,
            "frozen_best_path": str(frozen_best_path),
            "test_sample_hash": test_sample_hash,
            **git_info,
        },
    )
    # Record the attempt before any test label is scored: an interrupted run must leave a trace.
    append_test_ledger(
        ledger_path,
        {
            "timestamp_utc": started_utc,
            "status": "started",
            "model": model_kind,
            "region": region,
            "seeds": [int(s) for s in seeds],
            "early_stop_mode": early_stop_mode,
            "early_stop_sample_hash": str(early_stop_split.metadata.get("sample_hash", "")),
            "test_sample_hash": test_sample_hash,
            "test_input_hash": str(test_split.metadata.get("input_hash", "")),
            "frozen_best_path": str(frozen_best_path),
            "output_dir": str(out),
            **git_info,
        },
    )
    print(
        f"[fair_eval_test] {model_kind}/{region} started seeds={list(seeds)} "
        f"early_stop_mode={early_stop_mode} commit={git_info['git_short_commit']}",
        flush=True,
    )

    per_seed = []
    if model_kind == "rolling_lear_cp":
        if calibration is None:
            raise ValueError("rolling_lear_cp test evaluation requires train, selection, calibration, and test splits")
        from .lear.rolling import combine_splits_chronologically, run_rolling_lear

        started = time.monotonic()
        timeline = combine_splits_chronologically([train, selection, calibration, test_split])
        res = run_rolling_lear(
            timeline,
            int(test_split.origin_unix[0]),
            int(test_split.origin_unix[-1]) + 1,
            window_preset=str(frozen["params"].get("window_preset", "dual_84_365")),
            refit_days=int(frozen["params"].get("refit_days", 7)),
            cp_window_days=int(frozen["params"].get("cp_window_days", 56)),
        )
        elapsed = time.monotonic() - started
        sorted_q = np.sort(np.asarray(res["quantiles"], dtype=np.float64), axis=-1)
        point = np.asarray(res["point"], dtype=np.float64)
        out.mkdir(parents=True, exist_ok=True)
        for seed in seeds:
            np.savez_compressed(
                out / f"seed{int(seed)}.npz",
                quantiles=sorted_q,
                point=point,
                actual=np.asarray(test_split.actual, dtype=np.float64),
                origin_unix=np.asarray(test_split.origin_unix, dtype=np.int64),
                target_time_unix=np.asarray(test_split.target_time_unix, dtype=np.int64),
                quantile_levels=np.asarray(QUANTILE_LEVELS, dtype=np.float64),
            )
            per_seed.append({
                "seed": int(seed),
                "metrics": dict(res["metrics"]),
                "scored_full": dict(res["metrics"]),
                "diagnostics": {
                    "recalibration": res["metadata"]["recalibration"],
                    "blocks_evaluated": res["metadata"]["blocks_evaluated"],
                },
                "seconds": elapsed,
            })
    else:
      for seed in seeds:
        started = time.monotonic()
        metrics, quantiles, diag = _run_single_trial(
            model_kind,
            frozen["params"],
            train,
            early_stop_split,
            test_split,
            base_config,
            seed=int(seed),
            device=device,
            calibration=calibration,
            tree_overrides=tree_overrides,
            neural_overrides=neural_overrides,
        )
        elapsed = time.monotonic() - started
        print(
            f"[fair_eval_test] {model_kind}/{region} seed={seed} done in {elapsed:.0f}s diag={diag}",
            flush=True,
        )
        sorted_q = np.sort(np.asarray(quantiles, dtype=np.float64), axis=-1)
        point = sorted_q[..., 2]
        artifact = make_prediction_artifact(
            actual=test_split.actual,
            origin_unix=test_split.origin_unix,
            target_time_unix=test_split.target_time_unix,
            quantiles=sorted_q,
            point=point,
            quantile_levels=QUANTILE_LEVELS,
            metadata={
                "protocol_id": str(test_split.metadata.get("protocol_id", "fair-baselines-v1")),
                "model": model_kind,
                "source": f"fair_eval_test:{model_kind}",
                "region": region,
                "seed": int(seed),
                "split": "test",
                "sample_hash": test_sample_hash,
                "input_hash": str(test_split.metadata.get("input_hash", "")),
                "preprocessing_hash": str(test_split.metadata.get("preprocessing_hash", "")),
                "prediction_space": "raw_rrp",
                "output_type": "quantile",
                "early_stop_mode": early_stop_mode,
                "early_stop_sample_hash": str(early_stop_split.metadata.get("sample_hash", "")),
                "git_commit": git_info["git_commit"],
            },
        )
        scored = score_predictions(artifact)
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out / f"seed{int(seed)}.npz",
            quantiles=sorted_q,
            point=point,
            actual=np.asarray(test_split.actual, dtype=np.float64),
            origin_unix=np.asarray(test_split.origin_unix, dtype=np.int64),
            target_time_unix=np.asarray(test_split.target_time_unix, dtype=np.int64),
            quantile_levels=np.asarray(QUANTILE_LEVELS, dtype=np.float64),
        )
        per_seed.append({
            "seed": int(seed),
            "metrics": metrics,
            "scored_full": {
                "qs": float(scored["quantile_score_proxy"]),
                "mae": float(scored["mae"]),
                "rmse_pooled": float(scored["rmse_pooled"]),
                "coverage_80": float(scored["coverage_80"]),
                "coverage_90": float(scored["coverage_90"]),
            },
            "diagnostics": diag,
            "seconds": elapsed,
        })

    qs_vals = [r["metrics"]["qs"] for r in per_seed]
    mae_vals = [r["metrics"]["mae"] for r in per_seed]
    rmse_vals = [r["metrics"]["rmse_pooled"] for r in per_seed]
    finished_utc = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    result = {
        "model": model_kind,
        "region": region,
        "split": "test",
        "seeds": [int(s) for s in seeds],
        "frozen_best_path": str(frozen_best_path),
        "selected_trial": frozen.get("selected_trial"),
        "selected_hpo_rank": frozen.get("selected_hpo_rank"),
        "params": frozen["params"],
        "early_stop_mode": early_stop_mode,
        "early_stop_sample_hash": str(early_stop_split.metadata.get("sample_hash", "")),
        "test_sample_hash": test_sample_hash,
        "test_input_hash": str(test_split.metadata.get("input_hash", "")),
        "test_preprocessing_hash": str(test_split.metadata.get("preprocessing_hash", "")),
        "price_transform": str(train.metadata.get("price_transform", "identity")),
        "device": _device_metadata(device),
        "executed_at_utc": finished_utc,
        **git_info,
        "qs_mean": float(np.mean(qs_vals)),
        "qs_std": float(np.std(qs_vals, ddof=1)) if len(qs_vals) > 1 else 0.0,
        "mae_mean": float(np.mean(mae_vals)),
        "mae_std": float(np.std(mae_vals, ddof=1)) if len(mae_vals) > 1 else 0.0,
        "rmse_mean": float(np.mean(rmse_vals)),
        "rmse_std": float(np.std(rmse_vals, ddof=1)) if len(rmse_vals) > 1 else 0.0,
        "per_seed": per_seed,
    }
    _atomic_write_json(out / "test_metrics.json", result)

    append_test_ledger(
        ledger_path,
        {
            "timestamp_utc": finished_utc,
            "status": "completed",
            "model": model_kind,
            "region": region,
            "seeds": [int(s) for s in seeds],
            "early_stop_mode": early_stop_mode,
            "early_stop_sample_hash": result["early_stop_sample_hash"],
            "test_sample_hash": test_sample_hash,
            "test_input_hash": result["test_input_hash"],
            "frozen_best_path": str(frozen_best_path),
            "output_dir": str(out),
            "qs_mean": result["qs_mean"],
            "mae_mean": result["mae_mean"],
            **git_info,
        },
    )
    _atomic_write_json(
        marker_path,
        {
            "status": "completed",
            "model": model_kind,
            "region": region,
            "seeds": [int(s) for s in seeds],
            "completed_at_utc": finished_utc,
            "test_sample_hash": test_sample_hash,
            "test_metrics_path": str(out / "test_metrics.json"),
            "ledger_path": str(ledger_path),
            **git_info,
        },
    )
    print(
        f"[fair_eval_test] {model_kind}/{region} completed at {finished_utc}; "
        f"results in {out / 'test_metrics.json'}",
        flush=True,
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--region", required=True, choices=("NSW1", "QLD1", "TAS1"))
    parser.add_argument("--model", required=True, choices=(*SEARCH_SPACES, "rolling_lear_cp"))
    parser.add_argument("--frozen-best", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER_PATH)
    parser.add_argument(
        "--early-stop-mode",
        default="selection_full",
        choices=("selection_full", "selection_60pct"),
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[2026, 2027, 2028])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--n-jobs", type=int, default=8)
    parser.add_argument("--allow-dirty", action="store_true",
                        help="Permit running with uncommitted changes to tracked files (recorded in the ledger).")
    args = parser.parse_args()

    # Check frozen_best, duplicate-execution marker and code provenance before loading any test data.
    load_frozen_best(args.frozen_best, expected_model=args.model)
    marker = args.output / MARKER_FILENAME
    if marker.exists():
        raise FileExistsError(f"Refusing duplicate test evaluation: marker already exists at {marker}")
    if _git_provenance()["git_dirty"] and not args.allow_dirty:
        raise SystemExit(
            "Refusing to run: tracked files have uncommitted changes. "
            "Commit the code that will be evaluated, or pass --allow-dirty to override."
        )

    cfg = load_test_eval_config(args.config)
    splits = build_aligned_splits(
        cfg,
        args.region,
        split_names=("train", "selection", "calibration", "test"),
        end_exclusive=None,
    )
    tree_ov = {"n_jobs": int(args.n_jobs)} if args.model in ("lightgbm", "xgboost") else None
    print(
        "[fair_eval_test] splits loaded: "
        + " ".join(f"{name}={len(split)}" for name, split in splits.items())
        + f" (origins; effective cutoff {splits['test'].metadata.get('load_end_exclusive', 'n/a')})",
        flush=True,
    )
    try:
        evaluate_frozen_on_test(
            args.model,
            args.frozen_best,
            splits["train"],
            splits["selection"],
            splits["test"],
            cfg,
            output_dir=args.output,
            ledger_path=args.ledger,
            calibration=splits["calibration"],
            seeds=tuple(args.seeds),
            device=args.device,
            early_stop_mode=args.early_stop_mode,
            tree_overrides=tree_ov,
        )
    except BaseException as exc:  # every abort, including Ctrl-C, must leave a trace
        record_failure(args.output, args.ledger, exc)
        raise


if __name__ == "__main__":
    main()
