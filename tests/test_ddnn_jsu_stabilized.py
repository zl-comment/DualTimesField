"""Tests for Problem 4: stabilized DDNN-JSU with asinh VST, bounded sigma, NLL/QS5 selection, and HPO."""
import numpy as np
import torch

from forecasting.aligned_inputs import AlignedSplit
from forecasting.ddnn_jsu.model import DDNNJSU, fit_ddnn_jsu
from forecasting.fair_hpo import run_equal_budget_hpo


def make_heavy_tail_splits(n_train=96, n_sel=36, n_eval=32):
    rng = np.random.default_rng(42)
    L, H = 16, 4

    def build(start, n):
        hv = rng.normal(0.0, 0.7, size=(n, L, 2)).astype(np.float32)
        hc = rng.normal(size=(n, L, 2)).astype(np.float32)
        fc = rng.normal(size=(n, H, 2)).astype(np.float32)
        oc = rng.normal(size=(n, 1)).astype(np.float32)
        fe = rng.normal(size=(n, H, 2)).astype(np.float32)
        ce = rng.normal(size=(n, H, 1)).astype(np.float32)
        qe = rng.normal(size=(n, H, 1)).astype(np.float32)
        latent = 0.6 * hv[:, -H:, 0] + 0.7 * fe[:, :, 0] + rng.normal(0.0, 0.35, size=(n, H))
        actual = (np.sinh(latent * 1.6) * 20.0 + 55.0).astype(np.float64)
        # Inject NSW1-style sharp spike outliers into training & eval
        if n >= 32:
            actual[5, 1] = 8500.0
            actual[12, 2] = -300.0
        origins = np.arange(start, start + n * H, H, dtype=np.int64) * 3600
        return AlignedSplit(
            {
                "history_values": hv,
                "history_calendar": hc,
                "future_calendar": fc,
                "origin_context": oc,
                "future_exogenous": fe,
                "ctf_exogenous": ce,
                "quantile_exogenous": qe,
            },
            actual,
            origins,
            origins[:, None] + np.arange(H, dtype=np.int64) * 3600,
            {
                "protocol_id": "ddnn-jsu-test-v1",
                "region": "NSW1",
                "preprocessing_hash": "jsu-hash",
                "input_hash": f"in-{start}",
                "sample_hash": f"sa-{start}",
                "target_mean": 55.0,
                "target_std": 450.0,
                "price_transform": "identity",
            },
            ((actual - 55.0) / 450.0).astype(np.float32),
        )

    return build(0, n_train), build(1000, n_sel), build(2000, n_eval)


def test_bounded_sigma_prevents_extreme_sigma_explosion():
    model = DDNNJSU(
        input_dim=32,
        horizon=4,
        params={"hidden_dims": [16], "use_batch_norm": False, "dropout_rate": 0.0, "max_sigma": 0.6, "max_lam": 1.2, "max_mu": 1.0, "xi_bounds": [-3.0, 7.0]},
    )
    x = torch.randn(16, 32) * 50.0
    mu, sigma, xi, lam = model(x)
    assert torch.all(mu >= -1.0) and torch.all(mu <= 1.0)
    assert torch.all(xi >= -3.0) and torch.all(xi <= 7.0)
    assert torch.all(sigma >= 0.1) and torch.all(sigma <= 0.6)
    assert torch.all(lam >= 0.1) and torch.all(lam <= 1.2)


def test_stabilized_ddnn_jsu_with_asinh_and_nll_selection_and_hpo(tmp_path):
    train, sel, ev = make_heavy_tail_splits()
    res_qs = fit_ddnn_jsu(
        train, sel, ev,
        seed=2026, epochs=4, batch_size=16, learning_rate=1e-3, patience=4,
        params={"hidden_dims": [32, 16], "use_batch_norm": True, "dropout_rate": 0.1,
                "max_sigma": 0.45, "max_lam": 1.0, "max_mu": 0.8, "selection_metric": "qs5"},
        lr_scheduler="cosine", fit_internal_asinh=True,
    )
    assert res_qs.metadata["vst_mode"] == "internal_train_asinh"
    assert np.isfinite(res_qs.quantiles).all()
    assert np.max(np.abs(res_qs.quantiles)) < 50000.0

    res_nll = fit_ddnn_jsu(
        train, sel, ev,
        seed=2026, epochs=4, batch_size=16, learning_rate=1e-3, patience=4,
        params={"hidden_dims": [32, 16], "use_batch_norm": True, "dropout_rate": 0.1,
                "max_sigma": 0.45, "max_lam": 1.0, "max_mu": 0.8, "selection_metric": "nll"},
        fit_internal_asinh=True,
    )
    assert res_nll.metadata["selection_metric"] == "nll"
    assert np.isfinite(res_nll.quantiles).all()

    hpo = run_equal_budget_hpo(
        "ddnn_jsu", train, sel, {"training": {"weight_decay": 1e-4}},
        hpo_eval=ev, budget=3, seed=2026, device="cpu",
        output_dir=tmp_path / "ddnn_hpo",
        neural_overrides={"epochs": 3, "patience": 3, "batch_size": 16, "fit_internal_asinh": True},
    )
    assert hpo["trials_executed"] == 3
    assert (tmp_path / "ddnn_hpo/best_params.json").is_file()
