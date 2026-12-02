"""Tests for Problem 2: nonlinear exogenous adapter, LR schedulers, and equal-budget HPO."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from forecasting.aligned_inputs import AlignedSplit, INPUT_KEYS
from forecasting.aligned_runner import fit_neural
from forecasting.fair_hpo import run_equal_budget_hpo, sample_trials


def make_synthetic_splits():
    rng = np.random.default_rng(7)
    def build(start, n):
        inputs = {
            "history_values": rng.normal(size=(n, 16, 2)).astype(np.float32),
            "history_calendar": rng.normal(size=(n, 16, 3)).astype(np.float32),
            "future_calendar": rng.normal(size=(n, 6, 3)).astype(np.float32),
            "origin_context": rng.normal(size=(n, 1)).astype(np.float32),
            "future_exogenous": rng.normal(size=(n, 6, 2)).astype(np.float32),
            "ctf_exogenous": rng.normal(size=(n, 6, 1)).astype(np.float32),
            "quantile_exogenous": rng.normal(size=(n, 6, 1)).astype(np.float32),
        }
        # Inject nonlinear scarcity interaction between future_exogenous and history_calendar
        scarcity = np.maximum(inputs["future_exogenous"][:, :, 0], 0.0) * (1.0 + np.abs(inputs["history_calendar"][:, -1:, 0]))
        target = (0.5 * inputs["history_values"][:, -6:, 0] + scarcity).astype(np.float32)
        origins = np.arange(start, start + n * 6, 6, dtype=np.int64) * 3600
        return AlignedSplit(
            inputs, target * 15.0 + 50.0, origins, origins[:, None] + np.arange(6, dtype=np.int64) * 3600,
            {"protocol_id": "fair-hpo-test-v1", "region": "NSW1", "preprocessing_hash": "h",
             "input_hash": f"i-{start}", "sample_hash": f"s-{start}",
             "target_mean": 50.0, "target_std": 15.0, "price_transform": "identity"},
            target,
        )
    return build(0, 32), build(1000, 12), build(2000, 8)


@pytest.mark.parametrize("kind", ["patchtst", "dlinear", "gatets_adapter"])
def test_nonlinear_adapter_trains_and_consumes_history_calendar(kind):
    train, selection, evaluation = make_synthetic_splits()
    cfg = {
        "training": {"weight_decay": 1e-4},
        "model_baselines": {kind: {"adapter_type": "nonlinear", "adapter_hidden": 16, "adapter_dropout": 0.1}},
    }
    if kind == "patchtst":
        cfg["model_baselines"][kind].update(patch=8, stride=4, d_model=16, heads=4, layers=1, d_ff=32)
    q, _, meta = fit_neural(
        kind, train, selection, evaluation, cfg,
        epochs=2, batch_size=8, learning_rate=1e-3, lr_scheduler="cosine",
    )
    assert q.shape == (8, 6, 5)
    assert np.isfinite(q).all()
    assert meta["native_unused_blocks"] == []
    assert meta["lr_scheduler"] == "cosine"


def test_plain_mlp_supports_multilayer_and_equal_budget_hpo(tmp_path):
    train, selection, evaluation = make_synthetic_splits()
    cfg = {"training": {"weight_decay": 1e-4}}
    res_mlp = run_equal_budget_hpo(
        "mlp", train, selection, cfg, hpo_eval=evaluation, budget=3, seed=2026, device="cpu",
        output_dir=tmp_path / "mlp",
        neural_overrides={"epochs": 2, "patience": 2, "batch_size": 8},
    )
    assert res_mlp["trials_executed"] == 3
    assert (tmp_path / "mlp/hpo_trials.json").is_file()
    assert (tmp_path / "mlp/best_params.json").is_file()
    assert res_mlp["best_selection_metrics"]["qs"] == min(t["selection_metrics"]["qs"] for t in res_mlp["trials"])

    res_lgb = run_equal_budget_hpo(
        "lightgbm", train, selection, cfg, hpo_eval=None, budget=3, seed=2026, device="cpu",
        output_dir=tmp_path / "lgb",
        tree_overrides={"n_estimators": 4, "early_stopping_rounds": 2, "min_child_samples": 3, "n_jobs": 1},
    )
    assert res_lgb["trials_executed"] == 3
    assert len(sample_trials("patchtst", budget=12, seed=2026)) == 12
