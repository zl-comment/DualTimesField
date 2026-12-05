"""Unit tests for Route 3 robust local anchor normalization & fit_neural_route3."""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest

from forecasting.aligned_inputs import AlignedSplit, INPUT_KEYS, _array_hash
from forecasting.datasets import load_forecast_config
from forecasting.drift_adaptation import (
    RobustAnchorTransform,
    asinh_tail_compress,
    fit_neural_route3,
)

CONFIG_PATH = Path("configs/fair_sota/fair_baseline_v1.yaml")


def _make_synthetic_split(
    n: int,
    start_unix: int,
    *,
    shift: float = 0.0,
    noise_scale: float = 4.0,
    seed: int = 0,
    split_name: str = "train",
    spike_at_first_row: bool = False,
) -> AlignedSplit:
    rng = np.random.default_rng(seed)
    l_in, h_out = 72, 24
    origin = start_unix + np.arange(n, dtype=np.int64) * 3600
    target_time = origin[:, None] + np.arange(1, h_out + 1, dtype=np.int64)[None, :] * 3600

    base_level = 50.0 + shift
    raw_hist = base_level + 8.0 * np.sin(np.linspace(0, 6.0 * np.pi, l_in))[None, :] + rng.normal(
        scale=noise_scale, size=(n, l_in)
    )
    if spike_at_first_row:
        raw_hist[0, 10] = 15000.0

    raw_pd = (
        base_level
        + 4.0 * np.cos(np.linspace(0, 2.0 * np.pi, h_out))[None, :]
        + rng.normal(scale=noise_scale * 0.5, size=(n, h_out))
    )
    actual = (
        0.5 * raw_pd
        + 0.5 * np.median(raw_hist, axis=1, keepdims=True)
        + rng.normal(scale=noise_scale * 0.5, size=(n, h_out))
    ).astype(np.float64)

    t_mean, t_std = 60.0, 100.0
    pd_mean, pd_std = 65.0, 95.0

    hist_vals = np.empty((n, l_in, 2), dtype=np.float32)
    hist_vals[..., 0] = ((raw_hist - t_mean) / t_std).astype(np.float32)
    hist_vals[..., 1] = rng.normal(size=(n, l_in)).astype(np.float32)

    fut_exog = rng.normal(size=(n, h_out, 11)).astype(np.float32)
    fut_exog[..., 0] = ((raw_pd - pd_mean) / pd_std).astype(np.float32)
    fut_exog[..., 4] = 1.0  # binary predispatch_covered flag
    fut_exog[..., 9] = 1.0  # binary ic_covered flag

    inputs = {
        "history_values": hist_vals,
        "history_calendar": rng.uniform(-1.0, 1.0, size=(n, l_in, 10)).astype(np.float32),
        "future_calendar": rng.uniform(-1.0, 1.0, size=(n, h_out, 10)).astype(np.float32),
        "origin_context": rng.normal(size=(n, 1)).astype(np.float32),
        "future_exogenous": fut_exog,
        "ctf_exogenous": rng.normal(size=(n, h_out, 1)).astype(np.float32),
        "quantile_exogenous": np.clip(rng.normal(size=(n, h_out, 3)), 0.0, 3.0).astype(np.float32),
    }
    target = ((actual - t_mean) / t_std).astype(np.float32)
    meta = {
        "protocol_id": "test-route3",
        "region": "NSW1",
        "split": split_name,
        "input_hash": _array_hash(inputs),
        "sample_hash": _array_hash({"origin": origin, "target_time": target_time, "actual": actual}),
        "preprocessing_hash": "syn_prep",
        "target_mean": t_mean,
        "target_std": t_std,
        "price_transform": "identity",
        "price_transform_location": 0.0,
        "price_transform_scale": 1.0,
        "predispatch_rrp_index": 0,
        "predispatch_rrp_mean": pd_mean,
        "predispatch_rrp_std": pd_std,
    }
    return AlignedSplit(inputs, actual, origin, target_time, meta, target, None)


def test_route3_guards_test_paths_and_splits() -> None:
    tr = _make_synthetic_split(32, 1_600_000_000, split_name="train")
    test_sp = _make_synthetic_split(16, 1_600_200_000, split_name="test")

    t = RobustAnchorTransform().fit(tr)
    with pytest.raises(RuntimeError, match="held-out test split"):
        t.transform_split(test_sp)

    sel = _make_synthetic_split(16, 1_600_120_000, split_name="selection")
    cfg = load_forecast_config(CONFIG_PATH)
    with pytest.raises(RuntimeError, match="held-out test split"):
        fit_neural_route3("dlinear", tr, sel, test_sp, cfg, epochs=1, batch_size=16, device="cpu")


def test_asinh_tail_compress_properties() -> None:
    x = np.array([-1e6, -10.0, -4.0, 0.0, 4.0, 10.0, 1e6], dtype=np.float64)
    y = asinh_tail_compress(x, threshold=4.5)
    assert np.isfinite(y).all()
    assert np.allclose(y[2:5], x[2:5])
    assert np.all(np.diff(y) > 0)
    assert abs(y[-1]) < 30.0


def test_robust_anchor_roundtrip_and_spike_resistance() -> None:
    tr = _make_synthetic_split(64, 1_600_000_000, split_name="train", seed=1)
    clean_ev = _make_synthetic_split(8, 1_600_400_000, split_name="eval", seed=2, spike_at_first_row=False)
    spike_ev = _make_synthetic_split(8, 1_600_400_000, split_name="eval", seed=2, spike_at_first_row=True)

    tf = RobustAnchorTransform(gamma_pd=0.35, tau_price=6.0, tau_exog=4.5).fit(tr)
    clean_tf, clean_stats = tf.transform_split(clean_ev, include_targets=True)
    spike_tf, spike_stats = tf.transform_split(spike_ev, include_targets=True)

    # Exact target reconstruction check
    q_loc_exact = np.repeat(clean_tf.target[..., None], 5, axis=-1)
    q_raw_rec, p_raw_rec = tf.invert_predictions(q_loc_exact, clean_stats, point_local=clean_tf.target)
    assert np.allclose(q_raw_rec[..., 2], clean_ev.actual, atol=1e-4)
    assert np.allclose(p_raw_rec, clean_ev.actual, atol=1e-4)

    # Spike resistance vs naive RevIN (mean/std)
    med_rel = abs(spike_stats.median[0, 0] - clean_stats.median[0, 0]) / max(1.0, abs(clean_stats.median[0, 0]))
    sig_rel = abs(spike_stats.sigma[0, 0] - clean_stats.sigma[0, 0]) / clean_stats.sigma[0, 0]
    assert med_rel < 0.05
    assert sig_rel < 0.05

    clean_hist0 = clean_ev.inputs["history_values"][0, :, 0] * 100.0 + 60.0
    spike_hist0 = spike_ev.inputs["history_values"][0, :, 0] * 100.0 + 60.0
    assert float(np.std(spike_hist0)) > 5.0 * float(np.std(clean_hist0))

    # Binary flags must stay exact 1.0 even with tau_exog active
    assert np.all(clean_tf.inputs["future_exogenous"][..., 4] == 1.0)
    assert np.all(clean_tf.inputs["future_exogenous"][..., 9] == 1.0)


@pytest.mark.parametrize("kind", ["dlinear", "patchtst", "full"])
def test_fit_neural_route3_dlinear_patchtst_and_full_smoke(kind: str) -> None:
    cfg = copy.deepcopy(load_forecast_config(CONFIG_PATH))
    if kind in ("dlinear", "patchtst"):
        cfg.setdefault("model_baselines", {})[kind] = {
            "learning_rate": 1e-3,
            "weight_decay": 1e-4,
            "adapter_type": "nonlinear",
            "adapter_hidden": 16,
            "adapter_dropout": 0.05,
        }
        if kind == "dlinear":
            cfg["model_baselines"][kind]["kernel"] = 13
        else:
            cfg["model_baselines"][kind].update({"d_model": 32, "dropout": 0.1})
    else:
        cfg["model"].update({"hidden_dim": 16, "num_layers": 2, "calibrator_hidden": 16})

    tr = _make_synthetic_split(48, 1_600_000_000, shift=0.0, split_name="train", seed=10)
    sel = _make_synthetic_split(16, 1_600_300_000, shift=10.0, split_name="selection", seed=11)
    warm = _make_synthetic_split(16, 1_600_450_000, shift=80.0, split_name="warmup", seed=12)
    ev = _make_synthetic_split(16, 1_600_600_000, shift=120.0, split_name="eval", seed=13)

    # 1. Route 3 mode
    res_r3 = fit_neural_route3(
        kind,
        tr,
        sel,
        ev,
        cfg,
        warmup_eval=warm,
        route3_params={"gamma_pd": 0.35, "tau_price": 6.0, "tau_exog": 4.5, "beta_sigma": 0.5},
        seed=2026,
        epochs=2,
        batch_size=16,
        learning_rate=1e-3,
        patience=5,
        device="cpu",
    )
    assert res_r3["eval_quantiles"].shape == (16, 24, 5)
    assert res_r3["warmup_quantiles"].shape == (16, 24, 5)
    assert np.isfinite(res_r3["eval_quantiles"]).all()
    assert np.isfinite(res_r3["warmup_quantiles"]).all()
    assert np.all(np.diff(res_r3["eval_quantiles"], axis=-1) >= -1e-12)
    assert res_r3["metadata"]["mode"] == "Route3"

    # 2. GlobalZ baseline mode for identical train/eval splits
    res_gz = fit_neural_route3(
        kind,
        tr,
        sel,
        ev,
        cfg,
        warmup_eval=warm,
        route3_params=None,
        seed=2026,
        epochs=2,
        batch_size=16,
        learning_rate=1e-3,
        patience=5,
        device="cpu",
    )
    assert res_gz["eval_quantiles"].shape == (16, 24, 5)
    assert np.isfinite(res_gz["eval_quantiles"]).all()
    assert res_gz["metadata"]["mode"] == "GlobalZ"
