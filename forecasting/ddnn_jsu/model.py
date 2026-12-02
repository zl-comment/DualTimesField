"""DDNN-JSU: distributional deep network with a Johnson SU parameter head.

Method reimplementation. The J34 companion repository (lebeand/uq-epf) ships a
DDNN with a Normal parameterization; the Johnson SU parameterization follows
the paper's distributional formulation implemented locally from its
normal-transform representation:

    W ~ N(mu_w, sigma_w^2),   X = xi + lambda * sinh(W)
    x_q = xi + lambda * sinh(mu_w + sigma_w * Phi^-1(q))

(equivalent to the classic gamma/delta form with gamma = -mu_w/sigma_w and
delta = 1/sigma_w; chosen because its degenerate direction collapses tails
instead of exploding them).

The network shape follows the official ddnn_normal.py pattern (Kaiming-hidden /
Xavier-output MLP, optional batch-norm/dropout, Adam). Training maximizes the
exact JSU likelihood (NLL) in the shared standardized price space; the five
common quantiles come from the analytic inverse CDF and are inverted to raw
RRP. Selection between epochs uses the declared raw-price common five-quantile
QS, so checkpoint choice matches the public scoring even though training
optimizes NLL. The JSU location is not claimed to be the median: the q50 used
for point metrics is the true distribution median.

论文链接与引用 / References
--------------------------
DDNN-JSU 的方法重实现。J34 配套仓库的 Normal 网络为网络形态参考；JSU 参数化在本地实现。Marcjasz 等为更早的电价 DDNN/JSU 来源；未复现两文完整数据与调参流程。

BibTeX（可直接复制）: 本目录 CITATIONS.bib；逐项用途与核对来源: source.json。

[marcjasz2023distributional] 电价 DDNN/Johnson SU 原论文
Marcjasz, Grzegorz; Narajewski, Michał; Weron, Rafał; Ziel, Florian (2023). Distributional neural
networks for electricity price forecasting. Energy Economics, 125, 106843.
https://doi.org/10.1016/j.eneco.2023.106843

[lebedev2026uncertainty] J34 比较论文及本地网络形态参考
Lebedev, Andreas; Das, Abhinav; Pappert, Sven; Schlüter, Stephan (2026). Analyzing Uncertainty
Quantification in Statistical and Deep Learning Models for Probabilistic Electricity Price
Forecasting. IEEE Access, 14, 52162–52189.
https://doi.org/10.1109/ACCESS.2026.3672716
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from ..aligned_baselines import BaselinePrediction
from ..aligned_inputs import invert_target_values
from ..aligned_scoring import QUANTILE_LEVELS
from ..common.frozen_base import _expansion_artifacts
from ..common.native_trainer import block_tensors, train_native

MIN_SCALE = 0.1     # softplus floor on sigma_w and lambda


class JohnsonSUHead(nn.Module):
    """MLP emitting the normal-transform parameters (mu_w, sigma_w, xi, lambda).

    Johnson SU is parameterized through its underlying normal: with
    W ~ N(mu_w, sigma_w^2), X = xi + lambda * sinh(W). This is algebraically
    identical to the classic (gamma, delta) form with gamma = -mu_w/sigma_w and
    delta = 1/sigma_w, but numerically far safer: the degenerate training
    direction (sigma_w -> 0) collapses the tails instead of exploding them as
    delta -> 0 does, and tail growth with sigma_w is smooth (sinh(1.645*sigma_w)).
    """

    def __init__(self, input_dim: int, horizon: int, *, hidden_dims: list[int],
                 use_batch_norm: bool, dropout_rate: float,
                 max_sigma: float | None = None, max_lam: float | None = None,
                 max_mu: float | None = None, xi_bounds: tuple[float, float] | None = None,
                 init_sigma_bias: float = 1.0, init_lam_bias: float = 1.0):
        super().__init__()
        if max_sigma is not None and max_sigma <= MIN_SCALE:
            raise ValueError(f"max_sigma must exceed MIN_SCALE={MIN_SCALE}")
        if max_lam is not None and max_lam <= MIN_SCALE:
            raise ValueError(f"max_lam must exceed MIN_SCALE={MIN_SCALE}")
        if max_mu is not None and max_mu <= 0.0:
            raise ValueError("max_mu must be positive")
        if xi_bounds is not None and (len(xi_bounds) != 2 or xi_bounds[0] >= xi_bounds[1]):
            raise ValueError("xi_bounds must be a strictly increasing (low, high) pair")
        self.horizon = horizon
        self.max_sigma = float(max_sigma) if max_sigma is not None else None
        self.max_lam = float(max_lam) if max_lam is not None else None
        self.max_mu = float(max_mu) if max_mu is not None else None
        self.xi_low = float(xi_bounds[0]) if xi_bounds is not None else None
        self.xi_high = float(xi_bounds[1]) if xi_bounds is not None else None
        layers: list[nn.Module] = []
        previous = input_dim
        for width in hidden_dims:
            linear = nn.Linear(previous, width)
            nn.init.kaiming_uniform_(linear.weight, nonlinearity="relu")
            nn.init.constant_(linear.bias, 0.0)
            block: list[nn.Module] = [linear]
            if use_batch_norm:
                block.append(nn.BatchNorm1d(width))
            block.append(nn.ReLU())
            if dropout_rate > 0:
                block.append(nn.Dropout(dropout_rate))
            layers.append(nn.Sequential(*block))
            previous = width
        output = nn.Linear(previous, 4 * horizon)
        nn.init.xavier_uniform_(output.weight)
        # Shrink the head so the initial distribution sits near the bias-set
        # prior (mu~0, sigma/lambda ~ softplus(1) ~ 1.3): a full-variance Xavier
        # head scatters raw outputs across +-3 and starts a subset of cells
        # deep in the sinh-sensitive regime.
        with torch.no_grad():
            output.weight.mul_(0.1)
        nn.init.constant_(output.bias, 0.0)
        with torch.no_grad():
            output.bias.view(horizon, 4)[:, 1] = float(init_sigma_bias)
            output.bias.view(horizon, 4)[:, 3] = float(init_lam_bias)
            if self.xi_low is not None and self.xi_high is not None and self.xi_low < 0.0 < self.xi_high:
                p0 = -self.xi_low / (self.xi_high - self.xi_low)
                output.bias.view(horizon, 4)[:, 2] = float(torch.logit(torch.tensor(p0)).item())
        self.hidden = nn.Sequential(*layers) if layers else nn.Identity()
        self.output = output

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        raw = self.output(self.hidden(x)).view(-1, self.horizon, 4)
        mu, sigma_t, xi, lam_t = raw.unbind(dim=-1)
        if self.max_mu is not None:
            mu = self.max_mu * torch.tanh(mu / self.max_mu)
        if self.xi_low is not None and self.xi_high is not None:
            xi = self.xi_low + (self.xi_high - self.xi_low) * torch.sigmoid(xi)
        if self.max_sigma is not None:
            # Smoothly bound sigma_w without clipping the analytic inverse CDF.
            sigma = MIN_SCALE + (self.max_sigma - MIN_SCALE) * torch.sigmoid(sigma_t)
        else:
            sigma = torch.nn.functional.softplus(sigma_t) + MIN_SCALE
        if self.max_lam is not None:
            lam = MIN_SCALE + (self.max_lam - MIN_SCALE) * torch.sigmoid(lam_t)
        else:
            lam = torch.nn.functional.softplus(lam_t) + MIN_SCALE
        return mu, sigma, xi, lam


def jsu_negative_log_likelihood(target: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor,
                                xi: torch.Tensor, lam: torch.Tensor) -> torch.Tensor:
    """Exact JSU NLL in the normal-transform parameterization; mean over cells.

    With w = (asinh((x - xi)/lambda) - mu)/sigma ~ N(0, 1):
        -log f(x) = -log phi(w) + log sigma + log lambda + log cosh(asinh-term)
    The Jacobian term is log lambda + log cosh(w_transformed); all pieces are
    computed through log-space stabilizations, so extreme standardized prices
    yield finite losses and gradients.
    """
    transformed = torch.asinh((target - xi) / lam)
    w = (transformed - mu) / sigma
    log_phi = -0.5 * (w * w + math.log(2.0 * math.pi))
    # log cosh(u) = logaddexp(u, -u) - log 2, stable for extreme u.
    log_cosh = torch.logaddexp(transformed, -transformed) - math.log(2.0)
    return (-log_phi + torch.log(sigma) + torch.log(lam) + log_cosh).mean()


def jsu_quantiles(mu: torch.Tensor, sigma: torch.Tensor, xi: torch.Tensor, lam: torch.Tensor,
                  levels: torch.Tensor) -> torch.Tensor:
    """Analytic quantiles x_q = xi + lambda*sinh(mu + sigma*Phi^-1(q)); [N, H, Q].

    Compute the unbounded inverse CDF in float64, including Phi^-1. Returning
    float64 avoids casting finite tails back into float32 overflow. No argument
    or prediction clipping is permitted: selection and export must describe
    the same Johnson SU distribution as the training likelihood. Invalid
    parameters or unrepresentable results fail explicitly.
    """
    if levels.ndim != 1 or not levels.numel():
        raise ValueError('JSU levels must be a nonempty vector')
    if not bool(torch.isfinite(levels).all() and ((levels > 0) & (levels < 1)).all()):
        raise ValueError('JSU levels must be finite and strictly between zero and one')
    if not all(bool(torch.isfinite(value).all()) for value in (mu, sigma, xi, lam)):
        raise ValueError('JSU parameters must be finite')
    if not bool((sigma > 0).all() and (lam > 0).all()):
        raise ValueError('JSU sigma and lambda must be positive')
    mu, sigma, xi, lam = (value.to(torch.float64) for value in (mu, sigma, xi, lam))
    levels = levels.to(device=mu.device, dtype=torch.float64)
    z = torch.erfinv(2.0 * levels - 1.0) * math.sqrt(2.0)  # [Q] -> Phi^-1(q)
    argument = mu.unsqueeze(-1) + sigma.unsqueeze(-1) * z.view(*[1] * mu.dim(), -1)
    quantiles = xi.unsqueeze(-1) + lam.unsqueeze(-1) * torch.sinh(argument)
    if not bool(torch.isfinite(quantiles).all()):
        raise FloatingPointError('Unbounded JSU inverse CDF exceeded float64; refusing to clip predictions')
    return quantiles  # [N, H, Q]


class DDNNJSU(nn.Module):
    """Consumes every shared block flattened in the canonical INPUT_KEYS order."""

    def __init__(self, input_dim: int, horizon: int, params: dict[str, Any]):
        super().__init__()
        max_sigma = params.get("max_sigma")
        max_lam = params.get("max_lam")
        max_mu = params.get("max_mu")
        xi_bounds = params.get("xi_bounds")
        self.head = JohnsonSUHead(
            input_dim, horizon,
            hidden_dims=list(params["hidden_dims"]),
            use_batch_norm=bool(params["use_batch_norm"]),
            dropout_rate=float(params["dropout_rate"]),
            max_sigma=float(max_sigma) if max_sigma is not None else None,
            max_lam=float(max_lam) if max_lam is not None else None,
            max_mu=float(max_mu) if max_mu is not None else None,
            xi_bounds=(float(xi_bounds[0]), float(xi_bounds[1])) if xi_bounds is not None else None,
            init_sigma_bias=float(params.get("init_sigma_bias", 1.0)),
            init_lam_bias=float(params.get("init_lam_bias", 1.0)),
        )
        self.horizon = horizon

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return self.head(x)


def _flatten(batch: dict[str, torch.Tensor]) -> torch.Tensor:
    from ..aligned_inputs import INPUT_KEYS

    return torch.cat([batch[key].reshape(batch[key].shape[0], -1) for key in INPUT_KEYS], dim=1)


def run_expansion(context: Any) -> BaselinePrediction:
    params = dict(context.config["model_baselines"]["ddnn_jsu"])
    expected = {"hidden_dims", "use_batch_norm", "dropout_rate", "selection_metric"}
    if set(params) != expected:
        raise ValueError(f"Unexpected ddnn_jsu model parameters: {sorted(params)}")
    if params["selection_metric"] != "qs5":
        raise ValueError("ddnn_jsu first version fixes selection_metric=qs5")
    training = context.config["training"]
    artifacts = _expansion_artifacts("ddnn_jsu", context)
    device = torch.device(context.device)
    torch.manual_seed(context.seed)
    train, selection, test = context.splits["train"], context.splits["selection"], context.splits["test"]
    horizon = train.target.shape[1]
    train_tensors = block_tensors(train, device, include_target=True)
    selection_tensors = block_tensors(selection, device, include_target=False)
    input_dim = _flatten(train_tensors).shape[1]
    model = DDNNJSU(input_dim, horizon, params).to(device)
    mean, std = float(train.metadata["target_mean"]), float(train.metadata["target_std"])
    levels = torch.tensor(QUANTILE_LEVELS, dtype=torch.float64, device=device)

    def compute_loss(batch: dict[str, torch.Tensor]) -> torch.Tensor:
        mu, sigma, xi, lam = model(_flatten(batch))
        return jsu_negative_log_likelihood(batch["target"], mu, sigma, xi, lam)

    def predict_std_quantiles(tensors: dict[str, torch.Tensor]) -> torch.Tensor:
        mu, sigma, xi, lam = model(_flatten(tensors))
        return jsu_quantiles(mu, sigma, xi, lam, levels)

    def predict_raw(tensors: dict[str, torch.Tensor]) -> np.ndarray:
        return invert_target_values(predict_std_quantiles(tensors).cpu().numpy(), train.metadata, dtype=np.float64)

    artifacts.progress("train_start", epochs=training["epochs"], seed=context.seed)
    checkpoint_path = Path(context.run_root) / context.job["output"] / "best_model.pt"
    history = train_native(
        model=model, compute_loss=compute_loss, predict_raw=predict_raw,
        train_tensors=train_tensors, selection_tensors=selection_tensors,
        selection_actual=selection.actual, quantile_levels=tuple(QUANTILE_LEVELS),
        selection_metric="qs5", epochs=int(training["epochs"]),
        batch_size=int(training["batch_size"]), learning_rate=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]), patience=int(training["patience"]),
        seed=context.seed, device=device, checkpoint_path=checkpoint_path,
        progress_path=artifacts.progress_path, model_id="ddnn_jsu",
        metadata={"distribution": "johnson_su", "params": params,
                  "target_space": "shared_standardized_asinh_price" if train.metadata.get("price_transform", "identity") == "asinh" else "shared_standardized_price", "price_transform": str(train.metadata.get("price_transform", "identity")), "train_mean": mean, "train_std": std})
    model.eval()
    with torch.no_grad():
        test_tensors = block_tensors(test, device, include_target=False)
        quantiles = predict_raw(test_tensors)
    point = np.sort(quantiles, axis=-1)[..., 2].copy()
    metadata = {
        "model": "ddnn_jsu", "task": "quantile", "seed": context.seed,
        "distribution": "johnson_su", "distribution_parametrization":
            "normal-transform: x_q=xi+lambda*sinh(mu_w+sigma_w*Phi^-1(q)); "
            "equivalent to gamma=-mu_w/sigma_w, delta=1/sigma_w",
        "native_training_objective": "exact_jsu_negative_log_likelihood",
        "inverse_cdf": {"precision": "float64", "argument_clipping": False,
                        "prediction_clipping": False, "nonfinite_policy": "raise"},
        "selection_metric": "raw_price_common_five_quantile_qs5",
        "paper_selection_difference": "J34 selects by validation NLL and tunes hyperparameters; "
                                      "this adaptation selects by the public raw-price QS with fixed parameters",
        "prediction_space": "raw_rrp", "point_definition": "analytic_jsu_median",
        "quantile_levels": list(QUANTILE_LEVELS),
        "training_history": history,
        "package_versions": {"torch": torch.__version__, "numpy": np.__version__},
        "implementation_identity": "method_reimplementation_from_paper_formulas",
        "official_reference_implementation": "https://github.com/lebeand/uq-epf (Normal head only)",
        "requested_params": params,
        "supports_negative_prices": True,
        "calibration": "none_first_version_no_post_hoc_calibrator",
    }
    artifacts.finish(metadata, dict(train=train.metadata, selection=selection.metadata,
                                    test=test.metadata))
    return BaselinePrediction(point, quantiles, metadata)


def fit_ddnn_jsu(
    train: Any,
    selection: Any,
    evaluation: Any,
    *,
    seed: int = 2026,
    epochs: int = 100,
    batch_size: int = 256,
    learning_rate: float = 3e-4,
    weight_decay: float = 1e-4,
    patience: int = 15,
    device: str = "cpu",
    params: dict[str, Any] | None = None,
    lr_scheduler: str | None = None,
    fit_internal_asinh: bool = False,
    checkpoint_path: Path | None = None,
    progress_path: Path | None = None,
) -> BaselinePrediction:
    """Train DDNN-JSU on train, select on selection (qs5 or nll), and predict evaluation."""
    from ..datasets import _fit_price_transform

    split_transform_hint = str(train.metadata.get("price_transform", "identity"))
    using_asinh = (split_transform_hint == "asinh") or fit_internal_asinh
    cfg = {
        "hidden_dims": [128, 64],
        "use_batch_norm": True,
        "dropout_rate": 0.1,
        "max_sigma": 0.45 if using_asinh else 2.0,
        "max_lam": 1.0 if using_asinh else 5.0,
        "max_mu": 0.8 if using_asinh else 2.0,
        "init_sigma_bias": -1.0 if using_asinh else -0.5,
        "init_lam_bias": -0.5 if using_asinh else 0.0,
        "selection_metric": "qs5",
    }
    if params:
        cfg.update(params)
    selection_metric = str(cfg["selection_metric"])
    if selection_metric not in {"qs5", "nll"}:
        raise ValueError("ddnn_jsu selection_metric must be qs5 or nll")

    dev = torch.device(device)
    torch.manual_seed(seed)
    horizon = train.target.shape[1]
    split_transform = str(train.metadata.get("price_transform", "identity"))
    train_tensors = block_tensors(train, dev, include_target=True)
    selection_tensors = block_tensors(selection, dev, include_target=True)
    eval_tensors = block_tensors(evaluation, dev, include_target=False)

    if split_transform != "asinh" and fit_internal_asinh:
        vst_mode = "internal_train_asinh"
        pt = _fit_price_transform("asinh", np.asarray(train.actual, dtype=np.float64).ravel())
        tr_a = pt.forward(np.asarray(train.actual, dtype=np.float64))
        t_mean, t_std = float(tr_a.mean()), float(tr_a.std())
        if not np.isfinite(t_std) or t_std <= 0.0:
            t_std = 1.0
        train_tensors["target"] = torch.from_numpy(((tr_a - t_mean) / t_std).astype(np.float32)).to(dev)
        sel_a = pt.forward(np.asarray(selection.actual, dtype=np.float64))
        selection_tensors["target"] = torch.from_numpy(((sel_a - t_mean) / t_std).astype(np.float32)).to(dev)

        def to_raw(arr: np.ndarray) -> np.ndarray:
            return pt.inverse(np.asarray(arr, dtype=np.float64) * t_std + t_mean)
    else:
        vst_mode = "shared_split_asinh" if split_transform == "asinh" else "identity"

        def to_raw(arr: np.ndarray) -> np.ndarray:
            return invert_target_values(arr, train.metadata, dtype=np.float64)

    if cfg.get("xi_bounds") is None:
        t_vals = train_tensors["target"]
        t_min = float(t_vals.min().item())
        t_max = float(t_vals.max().item())
        if t_max > t_min:
            scale_margin = 0.85 if using_asinh else 1.0
            cfg["xi_bounds"] = [t_min * scale_margin, t_max * scale_margin]
    input_dim = _flatten(train_tensors).shape[1]
    model = DDNNJSU(input_dim, horizon, cfg).to(dev)
    levels = torch.tensor(QUANTILE_LEVELS, dtype=torch.float64, device=dev)

    def compute_loss(batch: dict[str, torch.Tensor]) -> torch.Tensor:
        mu, sigma, xi, lam = model(_flatten(batch))
        return jsu_negative_log_likelihood(batch["target"], mu, sigma, xi, lam)

    def predict_std_quantiles(tensors: dict[str, torch.Tensor]) -> torch.Tensor:
        mu, sigma, xi, lam = model(_flatten(tensors))
        return jsu_quantiles(mu, sigma, xi, lam, levels)

    def predict_raw(tensors: dict[str, torch.Tensor]) -> np.ndarray:
        return to_raw(predict_std_quantiles(tensors).cpu().numpy())

    history = train_native(
        model=model,
        compute_loss=compute_loss,
        predict_raw=predict_raw,
        train_tensors=train_tensors,
        selection_tensors=selection_tensors,
        selection_actual=selection.actual,
        quantile_levels=tuple(QUANTILE_LEVELS),
        selection_metric=selection_metric,
        epochs=int(epochs),
        batch_size=int(batch_size),
        learning_rate=float(learning_rate),
        weight_decay=float(weight_decay),
        patience=int(patience),
        seed=seed,
        device=dev,
        checkpoint_path=checkpoint_path,
        progress_path=progress_path,
        model_id="ddnn_jsu",
        metadata={"distribution": "johnson_su", "params": cfg, "vst_mode": vst_mode,
                  "price_transform": split_transform},
        lr_scheduler=lr_scheduler,
        selection_loss_fn=compute_loss if selection_metric == "nll" else None,
    )
    model.eval()
    with torch.no_grad():
        quantiles = predict_raw(eval_tensors)
    point = np.sort(quantiles, axis=-1)[..., 2].copy()
    metadata = {
        "model": "ddnn_jsu",
        "task": "quantile",
        "seed": seed,
        "distribution": "johnson_su",
        "max_sigma": cfg["max_sigma"],
        "vst_mode": vst_mode,
        "price_transform": split_transform,
        "selection_metric": selection_metric,
        "prediction_space": "raw_rrp",
        "point_definition": "analytic_jsu_median",
        "quantile_levels": list(QUANTILE_LEVELS),
        "training_history": history,
        "requested_params": cfg,
    }
    return BaselinePrediction(point, quantiles, metadata)
