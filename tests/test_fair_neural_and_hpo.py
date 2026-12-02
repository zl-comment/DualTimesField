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


def test_hpo_saves_incremental_predictions_and_aligns_lear_eval_window_and_2022h2_dev_eval(tmp_path):
    from forecasting.fair_hpo import evaluate_frozen_on_dev, purge_split_for_hpo, purge_three_way_for_hpo
    train, selection, evaluation = make_synthetic_splits()
    # Build longer selection split (40 origins) so three-way purge is valid
    rng = np.random.default_rng(19)
    n, L, H = 40, 16, 6
    origins = np.arange(500, 500 + n * H, H, dtype=np.int64) * 3600
    long_sel = AlignedSplit(
        {k: rng.normal(size=(n, *v.shape[1:])).astype(np.float32) for k, v in selection.inputs.items()},
        rng.normal(50.0, 15.0, size=(n, H)).astype(np.float64),
        origins, origins[:, None] + np.arange(H, dtype=np.int64) * 3600,
        selection.metadata, rng.normal(size=(n, H)).astype(np.float32),
    )
    _, hpo_ev_std = purge_split_for_hpo(long_sel)
    _, _, hpo_ev_lear = purge_three_way_for_hpo(long_sel)
    assert hpo_ev_std.metadata["sample_hash"] == hpo_ev_lear.metadata["sample_hash"]

    res = run_equal_budget_hpo(
        "lear_cp", train, long_sel, {}, budget=2, seed=2026,
        output_dir=tmp_path / "lear_hpo",
        tree_overrides={"alphas": [0.1, 0.01]},
    )
    assert res["hpo_eval_sample_hash"] == hpo_ev_std.metadata["sample_hash"]
    assert (tmp_path / "lear_hpo/trials/trial_00.npz").is_file()
    assert (tmp_path / "lear_hpo/trials/trial_01.npz").is_file()

    # Secondary dev evaluation on evaluation (mimicking 2022H2 calibration split)
    dev_res = evaluate_frozen_on_dev(
        "mlp", {"hidden": 32, "layers": 1, "dropout": 0.0, "use_layer_norm": False,
                "learning_rate": 1e-3, "weight_decay": 1e-4, "lr_scheduler": "none"},
        train, selection, evaluation, {"training": {}},
        seeds=(2026, 2027), device="cpu", output_dir=tmp_path / "dev_eval",
        neural_overrides={"epochs": 2, "patience": 2, "batch_size": 8},
    )
    assert (tmp_path / "dev_eval/dev_eval.json").is_file()
    assert (tmp_path / "dev_eval/seed2026.npz").is_file()
    assert (tmp_path / "dev_eval/seed2027.npz").is_file()
    assert len(dev_res["per_seed"]) == 2


def test_evaluate_topk_on_dev_selects_by_2022h2_mean_qs_and_records_device(tmp_path):
    import yaml
    from forecasting.fair_hpo import evaluate_topk_on_dev

    train, selection, evaluation = make_synthetic_splits()
    cfg = {"training": {"weight_decay": 1e-4}}
    hpo = run_equal_budget_hpo(
        "mlp", train, selection, cfg, hpo_eval=evaluation, budget=4, seed=2026,
        device="cpu", output_dir=tmp_path / "mlp_hpo",
        neural_overrides={"epochs": 2, "patience": 2, "batch_size": 8},
    )
    assert hpo["device"]["device_resolved"] == "cpu"

    # Build a separate dev split mimicking 2022H2 strictly after evaluation
    rng = np.random.default_rng(99)
    origins = evaluation.origin_unix + 500 * 3600
    dev2 = AlignedSplit(
        evaluation.inputs,
        evaluation.actual.copy(),
        origins,
        origins[:, None] + np.arange(6, dtype=np.int64) * 3600,
        dict(evaluation.metadata, split="calibration", sample_hash="dev2-hash"),
        evaluation.target.copy(),
    )
    topk_summary = evaluate_topk_on_dev(
        "mlp", hpo, train, selection, dev2, cfg,
        topk=3, seeds=(2026, 2027), device="cpu",
        output_dir=tmp_path / "mlp_hpo/topk_2022h2",
        neural_overrides={"epochs": 2, "patience": 2, "batch_size": 8},
    )
    assert len(topk_summary["candidates"]) == 3
    best_2022h2 = min(topk_summary["candidates"], key=lambda c: (c["dev_2022h2"]["qs_mean"], c["hpo_eval_metrics"]["qs"], c["trial"]))
    assert topk_summary["selected_trial"] == best_2022h2["trial"]
    assert topk_summary["device"]["device_resolved"] == "cpu"
    assert (tmp_path / "mlp_hpo/topk_2022h2/topk_2022h2_summary.json").is_file()
    assert (tmp_path / "mlp_hpo/frozen_best.json").is_file()

    # Verify 'full' model works in fair_hpo with fair_baseline_v1.yaml model+loss config
    fair_cfg = yaml.safe_load(Path("configs/fair_sota/fair_baseline_v1.yaml").read_text())
    fair_cfg["forecast_protocol"].update(input_hours=16, output_hours=6, calendar_features=["a", "b", "c"])
    fair_cfg["future_exogenous"]["dimension"] = 2
    fair_cfg["predispatch_exogenous"]["enabled"] = False
    fair_cfg["interconnector_exogenous"]["enabled"] = False
    fair_cfg["quantile_exogenous"]["shortfall_below_train_quantiles"] = None
    fair_cfg["quantile_exogenous"]["features"] = ["q"]
    res_full = run_equal_budget_hpo(
        "full", train, selection, fair_cfg, hpo_eval=evaluation, budget=2, seed=2026,
        device="cpu", output_dir=tmp_path / "full_hpo",
        neural_overrides={"epochs": 2, "patience": 2, "batch_size": 8},
    )
    assert res_full["trials_executed"] == 2


def test_linear_search_space_and_hpo(tmp_path):
    from forecasting.fair_hpo import DEFAULT_ANCHORS, SEARCH_SPACES, sample_trials

    assert "linear" in SEARCH_SPACES
    assert "linear" in DEFAULT_ANCHORS
    trials = sample_trials("linear", budget=4, seed=2026)
    assert len(trials) == 4
    assert all(t["adapter_type"] == "nonlinear" for t in trials)

    train, selection, evaluation = make_synthetic_splits()
    cfg = {"training": {"weight_decay": 1e-4}}
    res = run_equal_budget_hpo(
        "linear", train, selection, cfg, hpo_eval=evaluation, budget=2, seed=2026,
        device="cpu", output_dir=tmp_path / "linear_hpo",
        neural_overrides={"epochs": 2, "patience": 2, "batch_size": 8},
    )
    assert res["trials_executed"] == 2
    assert (tmp_path / "linear_hpo/best_params.json").is_file()
