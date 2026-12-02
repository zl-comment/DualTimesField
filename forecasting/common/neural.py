"""Shared quantile loss and known-covariate adapter; no fitted preprocessing."""
from __future__ import annotations

import torch
from torch import nn

QUANTILES = (0.05, 0.10, 0.50, 0.90, 0.95)


def _known_future(batch: dict) -> torch.Tensor:
    from ..baselines import _known_future as known_future

    return known_future(batch)


def pinball(quantile: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    levels = torch.tensor(QUANTILES, device=quantile.device, dtype=quantile.dtype)
    error = target[..., None] - quantile
    return torch.maximum(levels * error, (levels - 1) * error).mean()


class QuantileBaseline(nn.Module):
    """Shared loss and prediction for models whose forward returns [B, H, Q]."""

    def loss(self, batch: dict) -> torch.Tensor:
        return pinball(self(batch), batch["target_price"][..., 0])

    @torch.no_grad()
    def predict(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        quantile = self(batch)
        return quantile[..., QUANTILES.index(0.5)], quantile


class KnownInputAdapter(nn.Module):
    """Linear map from known future inputs and exogenous history to the outputs."""

    def __init__(self, future_dim: int, history_exog_dim: int, input_hours: int, output_hours: int):
        super().__init__()
        self.output_hours = output_hours
        self.linear = nn.Linear(output_hours * future_dim + input_hours * history_exog_dim,
                                output_hours * len(QUANTILES))

    def forward(self, batch: dict) -> torch.Tensor:
        parts = [_known_future(batch).flatten(1), batch["history_values"][..., 1:].flatten(1)]
        return self.linear(torch.cat(parts, dim=1)).view(-1, self.output_hours, len(QUANTILES))


def _known_history_exog(batch: dict) -> torch.Tensor:
    parts = [batch["history_values"][..., 1:]]
    if "history_calendar" in batch and batch["history_calendar"].shape[-1] > 0:
        parts.append(batch["history_calendar"])
    return torch.cat(parts, dim=-1)


class NonlinearKnownInputAdapter(nn.Module):
    """Nonlinear gated fusion of history covariates/calendar and known future blocks."""

    uses_history_calendar = True

    def __init__(
        self,
        future_dim: int,
        history_exog_dim: int,
        input_hours: int,
        output_hours: int,
        *,
        history_calendar_dim: int = 0,
        hidden_dim: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        if hidden_dim < 1:
            raise ValueError("hidden_dim must be positive")
        self.input_hours = input_hours
        self.output_hours = output_hours
        self.history_exog_dim = history_exog_dim
        self.history_calendar_dim = history_calendar_dim
        total_hist_dim = history_exog_dim + history_calendar_dim
        self.future_skip = nn.Linear(future_dim, len(QUANTILES))
        if total_hist_dim > 0:
            self.hist_step = nn.Sequential(
                nn.Linear(total_hist_dim, hidden_dim),
                nn.GELU(),
                nn.LayerNorm(hidden_dim),
            )
            self.hist_attn = nn.Linear(hidden_dim, 1)
            hist_summary_dim = hidden_dim * 3
        else:
            self.hist_step = None
            self.hist_attn = None
            hist_summary_dim = 0
        self.fusion = nn.Sequential(
            nn.Linear(future_dim + hist_summary_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )
        self.head = nn.Linear(hidden_dim, len(QUANTILES))
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, batch: dict) -> torch.Tensor:
        future = _known_future(batch)  # [B, H, F]
        if self.hist_step is not None:
            hist_in = _known_history_exog(batch)
            # In case a synthetic batch omits history_calendar despite non-zero init dim or vice versa:
            if hist_in.shape[-1] == 0:
                hist_summary = future.new_zeros(future.shape[0], 0)
            else:
                h = self.hist_step(hist_in)  # [B, L, D]
                weights = torch.softmax(self.hist_attn(h), dim=1)
                pooled = (weights * h).sum(dim=1)
                mean_h = h.mean(dim=1)
                last_h = h[:, -1, :]
                hist_summary = torch.cat([last_h, mean_h, pooled], dim=-1)  # [B, 3D]
            hist_exp = hist_summary[:, None, :].expand(-1, self.output_hours, -1)
            fused_in = torch.cat([future, hist_exp], dim=-1)
        else:
            fused_in = future
        return self.future_skip(future) + self.head(self.fusion(fused_in))


def build_input_adapter(
    adapter_type: str,
    future_dim: int,
    history_exog_dim: int,
    input_hours: int,
    output_hours: int,
    *,
    history_calendar_dim: int = 0,
    hidden_dim: int = 64,
    dropout: float = 0.1,
) -> nn.Module:
    if adapter_type == "linear":
        return KnownInputAdapter(future_dim, history_exog_dim, input_hours, output_hours)
    if adapter_type == "nonlinear":
        return NonlinearKnownInputAdapter(
            future_dim,
            history_exog_dim,
            input_hours,
            output_hours,
            history_calendar_dim=history_calendar_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )
    raise ValueError(f"Unknown adapter_type: {adapter_type}")
