# DualTimesField

最新 Agent 计划：[冻结预测器＋API LLM＋版本化 skills，接入已有主表](docs/research/agent_forecasting/r14_frozen_api_agent_alignment_20261102.txt)（2026-11-02，v0.2，复用已有基线，不重训；尚未运行）；[R12 与主基线的同目标样本参考排名](logs/forecasting/r13_main_table_comparison_20261102/results_cn.txt)。

研究阶段报告：[论文章节版 Word、PDF 与实验审计材料](docs/research/progress_report_20261026/README.md)（2026-10-26）。

第二批基础模型：[已并入主表的基础模型与能力限制](logs/forecasting/foundation_baselines_20261023/README.md) · [Codex 审查记录](docs/foundation_baselines_codex_review_20261024.md)。

基线维护：[2026-10-24 限定修复、数据审计与重跑记录](logs/forecasting/baseline_maintenance_20261024/README.md)。当前主表由冻结来源索引生成；不覆盖历史预测档案。

电价预测代码索引：[各模型实现与来源](forecasting/README.md) · [按模型划分的配置](configs/README.md)。

最新电价预测基线比较（`fair-baselines-v1`）：[公平基线主表入口](logs/forecasting/main_comparison_20261204/README.md) · [三 seed 主表（仅含公平重跑的 10 个基线输出）](logs/forecasting/main_comparison_20261204/main.csv) · [验证记录](logs/forecasting/main_comparison_20261204/VALIDATION.md) · [测试评估与完整诊断](logs/forecasting/fair_baselines_test_20261203/README.md)。

校正稳健性研究：[无需重训的误差诊断](logs/forecasting/v5_calibration_diagnosis_20261023/README.md) · [两项独立改动的完整结果](logs/forecasting/v5_calibration_robustness_20261023/README.md) · [固定实验协议](docs/v5_calibration_robustness_20261023.md)。36 次训练与全部核验已完成；限幅通过种子均值门槛、尚未通过所有 seed 的稳定门槛。开发实验使用原 2021/2022 折，正式主表仍保留已发布结果。

后续[机理状态驱动的校正约束](forecasting/full_v5_mechanism_state/README.md)研究“同类供需状态下校正证据不足或跨时间不一致”的问题。[固定协议](docs/v5_mechanism_state_20261023.md)区分机制证据、预测指标和短流程验收，设置同等平均收缩的固定门对照；[第一阶段诊断与实现验证](logs/forecasting/v5_mechanism_state_20261023/README.md)已归档。诊断尚未一致支持该机制，完整确认未启动，正式主表保持不变。

**Rethinking Time Series as Continuous-Time Trends and Events**

<p align="center">
  <img src="pics/DualTimesField.png" alt="DualTimesField framework" width="90%">
</p>

**Accepted at ICML 2026 (Seoul, South Korea).** Proceedings of the 43rd International Conference on Machine Learning.

DualTimesField conceptualizes time series as the superposition of continuous trends and discrete events from a continuous-time perspective. By coupling bandwidth-limited Implicit Neural Representations (INR) with learnable Gabor atoms, it overcomes the spectral bias and frequency entanglement of single-field INRs and the resolution/irregularity limits of discrete-time models.

## Overview

Time series signals exhibit a fundamental **dual structure**:

$$
\mathbf{x}(t) = \Phi_{\text{CTF}}(t) + \Psi_{\text{DGF}}(t)
$$

| Component | Description | Mathematical Basis |
|-----------|-------------|-------------------|
| **CTF** | Continuous Time Field for smooth trends | Band-limited Fourier features + MLP |
| **DGF** | Discrete Geometric Field for sparse events | Learnable Gabor atoms with gate mechanism |

## Key Features

- **Explicit trend–event decomposition** — structurally prevents trend/event interference instead of relying on implicit disentanglement
- **Bandwidth-limited parameterization** — explicit spectral cutoffs enforce frequency separation between the two fields
- **Gated sparse event modeling** — context-dependent amplitudes and gates adaptively activate atoms based on signal complexity
- **Coarse-to-fine scale annealing** — atoms first localize broadly, then sharpen, avoiding the non-convexity of narrow basis functions
- **Continuous-time inference** — query at arbitrary timestamps, native support for irregular sampling
- **Interpretable atoms** — each active Gabor atom has explicit $(\tau, \sigma, \omega, \phi)$ semantics for event location, duration, frequency, phase

## Installation

```bash
git clone https://github.com/WisdomTogether/DualTimesField.git
cd DualTimesField
pip install -r requirements.txt
```

## Quick Start

### Reconstruction

```bash
# Train reconstruction model
python -m reconstruction.train --datasets ETTh1 ETTh2 --epochs 300

# Evaluate
python -m reconstruction.evaluate --datasets ETTh1

# Compare with baselines
python -m reconstruction.compare --datasets ETTh1 \
    --models DualTimesField SIREN WIRE Fourier PCA N-BEATS PatchTST iTransformer TimesNet

# Multi-seed comparison (5 seeds, incremental CSV updates)
python -m reconstruction.run_multi_seed_comparison --datasets ETTh1 --models DualTimesField SIREN
```

### Interpolation (Irregularly Sampled Data)

```bash
# Run interpolation experiment (recommended entry point)
python -m interpolation.run_experiments --dataset physionet --num-epochs 1000 --lr 1e-3

# Other supported datasets:
# physionet | ushcn | personactivity | epa-air | clustertrace | fnspid

# Generate visualizations
python -m interpolation.visualize
```

> **Note:** On high-dimensional datasets (e.g. `traffic` with 862 variables), transformer baselines such as PatchTST may require a smaller `--batch_size` to fit in GPU memory.

## Project Structure

The layout below matches the repository code (excluding generated artifacts such as `outputs/`, checkpoints, and downloaded data under `data/`):

```
DualTimesField/
├── pics/                       # Figures for README and paper
│   ├── DualTimesField.png
│   ├── reconstruction.png
│   └── interpolation.png
├── docs/
│   └── mathtype.md             # MathType / equation notes
├── src/dualfield/              # Core module (shared)
│   ├── core.py                 # DualTimesField core model
│   │   ├── ContinuousTimeField   # CTF — bandwidth-limited trend field
│   │   ├── DiscreteGeometricField # DGF — gated Gabor atom field
│   │   └── DualTimesField        # Joint model
│   ├── losses.py               # Multi-objective loss (rec + dgf + sparse + smooth)
│   ├── metrics.py              # MSE / MAE / R²
│   └── trainer.py              # Training utilities + scale annealing schedule
│
├── reconstruction/             # Long-horizon reconstruction task
│   ├── datasets.py             # ETT, Electricity, Exchange, Traffic, Weather, ILI
│   ├── baselines.py            # SIREN, WIRE, Fourier, PCA, N-BEATS, PatchTST, iTransformer, TimesNet
│   ├── train.py
│   ├── evaluate.py
│   ├── compare.py
│   └── run_multi_seed_comparison.py
│
├── interpolation/              # Interpolation task on irregular data
│   ├── models.py
│   ├── datasets.py             # PhysioNet, USHCN, PersonActivity, EPA-Air, ClusterTrace, FNSPID
│   ├── baseline_results.py     # Published baseline numbers for comparison tables
│   ├── train.py                # Per-sample training loop
│   ├── run_experiments.py      # CLI for dataset experiments
│   ├── run.sh                  # Batch runner (PhysioNet + USHCN)
│   ├── utils.py
│   └── visualize.py
│
├── outputs/                    # Generated locally (not required for release)
└── data/                       # Downloaded / preprocessed datasets (not shipped)
```

## Model Architecture

### Continuous Time Field (CTF)

- Learnable Fourier features with explicit cutoff: $f_k = \sigma(b_k) \cdot f_{\max}$
- Frequency-domain low-pass filtering with smooth rolloff (cutoff at $N/16$) to avoid Gibbs artifacts
- Parallel time/data MLP encoders fused into the trend output
- First-order temporal smoothness regularization

### Discrete Geometric Field (DGF)

- Gabor atoms: $g_k(t) = \exp\!\left(-\frac{(t-\tau_k)^2}{2\sigma_k^2}\right)\cos(\omega_k(t-\tau_k) + \phi_k)$
- Context-conditioned amplitudes $A \in \mathbb{R}^{M\times D}$ and gates $z \in \mathbb{R}^M$ from observed mean
- Sparsity loss with target activation $\rho = 0.3$
- Spectral-guided initialization (atom frequencies = dominant FFT peaks; centers = energy peaks with local suppression)

### Training

The model is optimized with a multi-objective loss:

$$
\mathcal{L} = \mathcal{L}_{\text{rec}} + \lambda_r \mathcal{L}_{\text{dgf}} + \mathcal{L}_{\text{sparse}} + \lambda_m \mathcal{L}_{\text{smooth}}
$$

- **Scale annealing**: cosine schedule from $\eta=1$ (broad atoms) to $\eta=0$ (sharp atoms) after a 30% warmup
- **Optimizer**: AdamW (lr $10^{-3}$, weight decay $10^{-4}$), gradient clipping at 1.0
- **Reparameterizations**: $\sigma_k = \text{softplus}(\tilde\sigma_k) + \epsilon$, $\omega_k = \text{softplus}(\tilde\omega_k)$

## Experimental Results

### External AEMO Reference: RE-Price (Paper-Reported)

The closest published reference for the forecasting task in this repository is RE-Price, evaluated separately on hourly NSW, QLD, and TAS data from 2015-01-01 to 2024-12-31. It uses the previous 72 hours to forecast the next 24 hours with a chronological 70%/10%/20% split.

| Region | MAE | RMSE | CRPS |
|--------|----:|-----:|-----:|
| NSW | 23.48 | 34.15 | 17.36 |
| QLD | 25.85 | 37.15 | 20.58 |
| TAS | 18.96 | 22.81 | 13.13 |

These values are **paper-reported**, not reproduced by this repository. The authors report average improvements of 15.63% in MAE, 17.72% in RMSE, and 15.70% in CRPS over the five selected baselines. RE-Price uses price, load forecast, temperature, and more than 2,000 WattClarity news articles, whereas the current DualTimesField forecasting pipeline uses numerical inputs without news. The values therefore serve as an external reference under a closely related data protocol, not as a directly comparable local leaderboard or proof of a global Australian SOTA.

Reference: Chen, H., Xu, Y., Wu, W., and Sun, H. *Reasoning-enhanced probabilistic electricity price forecasting using parameter-efficient large language models*. Applied Energy (2026). [DOI: 10.1016/j.apenergy.2026.128712](https://doi.org/10.1016/j.apenergy.2026.128712).

### Trigonometric gated CTF/DGF fusion

The optional trigonometric fusion mode first produces separate linear forecasts
from CTF and DGF features. A horizon-specific gate then maps the combined CTF,
DGF, and known-future calendar context to an angle in `[0, pi/2]`. The final
weights are `cos(theta)^2` and `sin(theta)^2`, so they are non-negative and sum
to one. The gate is initialized to an equal 50/50 mixture.

```bash
python -m forecasting.train \
  --config configs/legacy/aemo_forecast_trigonometric_gate.yaml \
  --region NSW1
```

The original configuration defaults to `concatenate`; gated outputs are isolated
under `outputs/forecasting/trigonometric_gate/`.

### Complementary additive CTF/DGF fusion

The additive trigonometric mode treats the two fields as complementary rather
than competing experts. CTF is always retained as the low-frequency backbone,
while a non-negative horizon-specific gate scales the DGF event correction:
`forecast = CTF forecast + sin(theta)^2 * DGF correction`. This prevents the
gate from suppressing CTF and preserves direct gradient flow into the CTF head.

```bash
python -m forecasting.train \
  --config configs/legacy/aemo_forecast_additive_trigonometric_gate.yaml \
  --region NSW1
```

Outputs are isolated under
`outputs/forecasting/additive_trigonometric_gate/`.

### Temporal convolutional forecast heads

The TCN-head ablation keeps the complementary additive CTF/DGF fusion but
preserves each field's 72-step time axis. Separate CTF and DGF heads use five
causal residual blocks with kernel size 3 and dilations 1, 2, 4, 8, and 16.
Their 125-step receptive field covers the full history. The final historical
state is combined separately with each of the 24 known-future calendar vectors
before point and quantile decoding.

```bash
python -m forecasting.train \
  --config configs/legacy/aemo_forecast_additive_tcn_head.yaml \
  --region NSW1
```

Outputs are isolated under `outputs/forecasting/additive_tcn_head/`.

### Horizon-specific TCN history attention

The attention TCN head retains all 72 temporal outputs instead of reducing them
to the final TCN state. Each of the 24 future calendar embeddings becomes a
query over the full historical key/value sequence, producing a distinct
history summary for every forecast hour. Separate attention maps are exposed
for the CTF and DGF branches.

```bash
python -m forecasting.train \
  --config configs/legacy/aemo_forecast_additive_tcn_attention_head.yaml \
  --region NSW1
```

Outputs are isolated under
`outputs/forecasting/additive_tcn_attention_head/`.

### Point-in-time AEMO supply-demand margin

The maximum-spare-capacity experiment adds one known-future factor without
changing the historical CTF/DGF decomposition or the additive fusion gate.
For each hourly forecast origin, the builder selects only AEMO PASA runs that
were already published. PD PASA supplies the available next-day intervals and
ST PASA supplies the short tail where PD PASA stops at the market-day boundary.
Each hourly value is the minimum of its two half-hour margins.

```bash
python -m forecasting.build_pdpasa_exogenous \
  --start-year 2015 --end-year 2024

python -m forecasting.train \
  --config configs/legacy/aemo_forecast_max_spare.yaml \
  --region NSW1
```

The future margin is projected into each horizon-specific attention query.
Outputs are isolated under
`outputs/forecasting/max_spare_future_context/`.

### DGF-only maximum-spare residual adapter

The follow-up experiment preserves the TCN-attention baseline exactly at
initialization. It loads the selected regional baseline checkpoint, freezes all
existing parameters, and trains only a zero-initialized nonlinear adapter. The
calendar embedding continues to form the attention query; maximum spare is
added only after attention in the DGF event forecast head. Validation total
loss, MAE, and RMSE each receive an independently selected checkpoint.

```bash
python -m forecasting.train \
  --config configs/legacy/aemo_forecast_max_spare_dgf_adapter.yaml \
  --region NSW1
```

Outputs are isolated under
`outputs/forecasting/max_spare_dgf_residual_adapter/`.

### Stable progressive DGF fine-tuning

The stable fine-tuning experiment preserves the DGF-only maximum-spare model
and extends only its optimization procedure. It trains for at most 120 epochs,
uses adapter, decoder, and temporal stages with discriminative learning rates,
five-epoch stage-local warmups followed by cosine decay, gradient clipping,
EMA validation weights, and a validation-relative MAE/RMSE composite for model
selection. Early stopping cannot activate before epoch 80, ensuring every
fine-tuning stage is exercised. CTF and the dual-field decomposition remain
frozen throughout.

```bash
python -m forecasting.train \
  --config configs/legacy/aemo_forecast_stable_dgf_finetuning.yaml \
  --region NSW1
```

Outputs are isolated under `outputs/forecasting/stable_dgf_finetuning/`.

### Stable training from scratch

To separate optimizer effects from checkpoint fine-tuning, the from-scratch
configuration disables warm starts and trains all model parameters. It retains
AdamW, blended Huber/MSE point loss, gradient clipping, EMA, a five-epoch
linear warmup, cosine learning-rate decay, and validation-based early stopping.

```bash
python -m forecasting.train \
  --config configs/legacy/aemo_forecast_stable_from_scratch.yaml \
  --region NSW1
```

Outputs are isolated under `outputs/forecasting/stable_from_scratch/`.

### Asinh price target

This configuration keeps the additive trigonometric CTF/DGF fusion unchanged
and applies a variance-stabilizing `asinh((price - median) / MAD)` transform to
the price channel before standardization. The median and normalized MAD are
fitted on the training split only. Forecasts and quantiles are mapped back to
AUD/MWh with the inverse transform before any metric is computed.

```bash
python -m forecasting.train \
  --config configs/legacy/aemo_forecast_asinh_additive_trigonometric_gate.yaml \
  --region NSW1
```

Outputs are isolated under `outputs/forecasting/asinh_additive_trigonometric_gate/`.
RE-Price style metrics for archived checkpoints can be recomputed with
`python -m forecasting.evaluate_paper_metrics`; see
[`logs/forecasting/PAPER_METRICS.md`](logs/forecasting/PAPER_METRICS.md).
Passing `--calibration-dir` additionally fits per-horizon asymmetric conformal
interval offsets on the validation split and scores the calibrated intervals.

### Price-space quantiles

Setting `data.quantile_target: price` keeps the asinh target for the point
head but trains the quantile head's pinball loss against the raw price,
standardized with training statistics. No parameters are added.

```bash
python -m forecasting.train \
  --config configs/legacy/aemo_forecast_asinh_price_space_quantiles.yaml \
  --region NSW1
```

Outputs are isolated under `outputs/forecasting/asinh_price_space_quantiles/`.

### Reconstruction residual path

Setting `model.residual_path: true` feeds the remainder
`history - CTF - DGF` to the CTF expert's linear heads, so history that
neither field reconstructs still reaches the forecast. It requires a gated
fusion mode with linear heads.

```bash
python -m forecasting.train \
  --config configs/legacy/aemo_forecast_residual_skip_path.yaml \
  --region NSW1
```

Outputs are isolated under `outputs/forecasting/residual_skip_path/`.

### Gas-price CTF context

The `origin_context` block adds one scalar per forecast origin to the CTF
expert's linear heads: the log mean Victorian DWGM gas price over the seven
gas days completed before the origin. The source is AEMO's
`dwgm-prices-and-demand.xlsx`, sheet `Prices`, converted once to
`data/aemo_exogenous/raw_gas/dwgm_prices.csv` with the columns `Gas_Date`,
`Hour`, and `Price`.

```bash
python -m forecasting.train \
  --config configs/legacy/aemo_forecast_gas_price_ctf.yaml \
  --region NSW1
```

Outputs are isolated under `outputs/forecasting/gas_price_ctf/`.

### PD PASA scarcity for the DGF expert

Setting `model.future_exogenous_mode: dgf_linear` with a `future_exogenous`
block feeds the point-in-time 24-hour PD PASA `MAXSPARECAPACITY` trajectory
to the DGF point and quantile heads and to the fusion gate. The CTF expert
does not see it. The `.npz` inputs are built by
`python -m forecasting.build_pdpasa_exogenous`.

```bash
python -m forecasting.train \
  --config configs/legacy/aemo_forecast_pdpasa_dgf.yaml \
  --region NSW1
```

Outputs are isolated under `outputs/forecasting/pdpasa_dgf/`.

### PD PASA net load for the CTF expert

The builder writes one `<region>_pdpasa.npz` per region with the hourly
point-in-time PD PASA fields `max_spare_capacity_mw` (hourly minimum) and
`demand10_mw`, `demand50_mw`, `demand90_mw`, `uigf_mw`, and
`available_capacity_mw` (hourly means). Each field is filled from the newest
run that had already published it. Years can be built in parallel and then
joined:

```bash
python -m forecasting.build_pdpasa_exogenous build \
  --start-year 2024 --end-year 2024 \
  --output-dir data/aemo_exogenous/yearly_pdpasa/2024
python -m forecasting.build_pdpasa_exogenous merge \
  --shard-root data/aemo_exogenous/yearly_pdpasa \
  --start-year 2015 --end-year 2024
```

A `ctf_exogenous` block feeds listed features to the CTF point and quantile
heads only. Besides the stored fields, `net_load_mw` (`demand50_mw -
uigf_mw`) and `demand_spread_mw` (`demand10_mw - demand90_mw`) are derived on
load. Setting `clip_to_train_quantiles: [low, high]` in the block clips each
standardized feature to those quantiles of its training values. Adding
`out_of_range: log` keeps values inside the bounds unchanged and compresses
the excess beyond each bound with `log1p` instead of clipping it
(`configs/legacy/aemo_forecast_pdpasa_netload_softclip_ctf.yaml`).

```bash
python -m forecasting.train \
  --config configs/legacy/aemo_forecast_pdpasa_netload_ctf.yaml \
  --region NSW1
```

Outputs are isolated under `outputs/forecasting/pdpasa_netload_ctf/`.

### Same-data baselines and the RE-Price comparison

`forecasting/gbdt_baseline.py` fits one gradient-boosted tree per horizon on
the same splits and inputs as a configuration.
`forecasting/protocol_alignment.py` caches the trunk's forecasts over seeds
and scores them with the baselines under raw, capped, and
spike-window-removed prices. `forecasting/baselines.py` re-implements
RE-Price's XGBoost, GRU, and DeepAR baselines on the same inputs, and
`forecasting/summarize_baselines.py` tabulates them against the trunk
(`logs/forecasting/BASELINES.md`). Setting `data.price_cap: <c>` clips the price
column at `c` before training and scoring
(`configs/legacy/aemo_forecast_capped650_trunk.yaml`). The results and commands are in
`logs/forecasting/PROTOCOL_ALIGNMENT.md`.

Setting `model.quantile_gate: true` gives each quantile level and horizon
its own affine rescaling of the fusion-gate logit, so the tail quantiles can
weight the DGF event field differently from the point forecast
(`configs/legacy/aemo_forecast_quantile_gate.yaml`). A `quantile_exogenous` block
feeds forecast features to the DGF quantile head only; with
`shortfall_below_train_quantiles: [q, ...]` each feature is replaced by its
shortfalls `max(knot - value, 0)` below those training quantiles
(`configs/legacy/aemo_forecast_scarcity_quantile_inputs.yaml`). For ablations,
`model.head_input: raw_history` feeds the raw history to both expert heads
instead of the CTF and DGF fields
(`configs/legacy/aemo_forecast_ablation_raw_history.yaml`).
`model.dgf_type: detected` replaces the Gabor DGF with events detected
explicitly in the price channel, as the largest departures from the window
median with non-maximum suppression, so the CTF fits only what remains
(`configs/legacy/aemo_forecast_detected_dgf.yaml`); `adaptive` locates atoms by
attention, and `model.event_echo` echoes events 24 and 48 hours into the
horizon. `model.detected_events`, `detected_min_separation`,
`detected_learn_threshold`, and `detected_baseline` set the detector for
ablations. `forecasting/significance.py` runs Diebold-Mariano tests between
methods on per-origin errors averaged over seeds.

Setting `training.device_batches: true` builds each split's samples once and
serves batches from tensors on the training device, in the same order as the
`DataLoader` with the same seed; a TAS1 trunk run reproduces its stored
metrics exactly and takes 234 s instead of 375 s. `training.torch_threads`
caps the CPU threads per process when several runs share a machine.

Any configuration can be retrained with another seed for variance checks;
`--seed N` overrides `training.seed` and writes to
`<output_directory>_seed<N>`:

```bash
python -m forecasting.train \
  --config configs/legacy/aemo_forecast_gas_price_ctf.yaml \
  --region NSW1 --seed 2027
```

### Reconstruction (9 long-horizon benchmarks, mean over 5 seeds)

<p align="center">
  <img src="pics/reconstruction.png" alt="Reconstruction results" width="95%">
</p>

DualTimesField achieves the best MSE on all 9 benchmarks, with a 51.2% average MSE reduction and 29.8% average MAE reduction over the strongest deep-learning baseline (TimesNet). Largest gains: ETTm2 (96.9%), Weather (75.0%), ETTh2 (59.5%).

### Interpolation on Irregularly Sampled Data (MSE $\times 10^{-3}$)

<p align="center">
  <img src="pics/interpolation.png" alt="Interpolation results" width="60%">
</p>

Best on 5 of 6 datasets. On PhysioNet, DualTimesField cuts MSE by 52.4% over LS4. On EPA-Air and Human Activity, the margin exceeds 90%. USHCN remains slightly better for state-space methods (LS4, CRU), which aligns with our design intuition: USHCN is dominated by smooth seasonal patterns with few localized events, the regime where explicit event modeling has limited returns.

### Interpretable Decomposition (ECG5000)

On the ECG5000 dataset, the dual-field decomposition recovers clinically meaningful structure without any supervision on heartbeat categories:

- **Normal beats** — minimal DGF activation, CTF tracks the full waveform
- **R-on-T PVC** — concentrated late-phase atom activation matching abnormal ventricular depolarization
- **Supraventricular** — dual activation peaks for the characteristic double-bump morphology
- **PVC** — multiple distributed atoms capturing complex multi-component transients

All reconstructions achieve MSE $< 1.2 \times 10^{-2}$.

## Datasets

### Reconstruction (Regularly Sampled, 9 Long-Horizon Benchmarks)

- **ETT**: ETTh1, ETTh2, ETTm1, ETTm2 (Electricity Transformer Temperature)
- **Electricity**: ElectricityLoadDiagrams (321 variables)
- **Exchange**: Exchange Rate
- **Weather**: BGC Jena meteorological station
- **Traffic**: PEMS-SF (862 sensors)
- **ILI**: CDC FluView Influenza-Like Illness surveillance

### Interpolation (Irregularly Sampled, 6 Benchmarks)

- **PhysioNet**: Multivariate ICU records, asynchronous observations (auto-download supported)
- **USHCN**: Long-term climate records, 5 variables, irregular masks (auto-download supported)
- **Person Activity** (`personactivity`): 3D body-sensor positions with asynchronous timestamps (Shukla & Marlin protocol)
- **EPA-Air** (`epa-air`): Air quality monitoring (trigger-based irregularity)
- **ClusterTrace** (`clustertrace`): Cloud-computing cluster traces (constraint-based irregularity)
- **FNSPID** (`fnspid`): Financial news with stock prices (artifact-based irregularity)

## Usage Examples

### Core Model

```python
from src.dualfield import DualTimesField

model = DualTimesField(
    num_variables=7,
    seq_length=336,
    num_frequencies=16,
    hidden_dim=64,
    num_atoms=16,
)

output, ctf_out, dgf_out = model(x, t)

print(f"Active atoms: {model.dgf.get_active_atoms()}")
```

### Interpolation

```python
from interpolation.models import DualTimesFieldInterpolator
from interpolation.datasets import PhysioNetDataset, create_interpolation_task

dataset = PhysioNetDataset(split='test')
sample = dataset[0]

observed_mask, target_mask = create_interpolation_task(
    sample['times'], sample['values'], sample['mask'], sample_rate=0.5,
)

model = DualTimesFieldInterpolator(num_variables=sample['values'].shape[1], embed_dim=128)
model.fit(
    sample['times'], sample['values'],
    observed_mask, target_mask=target_mask,
    num_epochs=500,
)

predictions = model.predict(sample['times'])
```

## Default Hyperparameters

| Parameter | Symbol | Value | Parameter | Symbol | Value |
|-----------|--------|-------|-----------|--------|-------|
| Number of frequencies | $K$ | 16 | DGF loss weight | $\lambda_r$ | 0.1 |
| Frequency cutoff | $f_{\max}$ | 8.0 Hz | Smoothness weight | $\lambda_m$ | 0.001 |
| Hidden dimension | $H$ | 64 | Base scale | $\sigma_{\text{base}}$ | 0.1 |
| Number of atoms | $M$ | 16 | Scale floor | $\epsilon$ | 0.02 |
| Gate temperature | $\alpha$ | 5 | Warmup ratio | $e_{\text{warm}}/E$ | 0.3 |
| Target sparsity | $\rho$ | 0.3 | Learning rate | — | $10^{-3}$ |
| Sparsity penalty | $\beta$ | 10 | Weight decay | — | $10^{-4}$ |
| Sparsity weight | $\lambda_s$ | 0.001 | Gradient clip norm | — | 1.0 |

Typical model size: ~35K parameters ($D=7$, $K=16$, $M=16$, $H=64$). Training: 2–5 min for reconstruction (300 epochs, batch 32) and 10–30 min per sample for interpolation (500 epochs) on a single RTX 3090.

## Planning Documents

- [Forecasting exploration plan](docs/forecasting_exploration_plan.md) — frozen protocol of the 2026-10-11 exploration run.
- [Fair-comparison and SOTA experiment plan](docs/fair_sota_plan_zl.md) — plan only (no new results; also carries the pre-registered, not-yet-executed E1–E8 Full root-cause matrix and R-P0–R-P4 gating): protocol defects found in the exploration run, a fair 3-region × 3-seed protocol, new baselines (TabPFN, Chronos-2, LEAR+CP), significance testing, ablations and pre-registered SOTA criteria. Draft config: [`configs/fair_sota/protocol_v1.draft.yaml`](configs/fair_sota/protocol_v1.draft.yaml).
- [Full-vs-XGBoost root-cause diagnosis](docs/full_underperformance_diagnosis_zl.md) — evidence-based decomposition of where and why `full` trails XGBoost on macro MAE/CRPS~ (static protocol), with Confirmed / Strong evidence / Hypothesis grading; supersedes the hypothesis-only list in the fair-comparison plan §1.2. Reproduce with `python3 forecasting/analysis/full_vs_xgboost_gap.py`; outputs in `logs/forecasting/full_diagnosis_20261012/`.

## 🥳 Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{zhang2026dualtimesfield,
  title     = {DualTimesField: Rethinking Time Series as Continuous-Time Trends and Events},
  author    = {Zhang, Wencheng and Li, Long and Qin, Huayi and Wu, Zongjuan and Li, Jing and Chen, Wanghu},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning (ICML)},
  series    = {Proceedings of Machine Learning Research},
  year      = {2026},
  address   = {Seoul, South Korea},
  publisher = {PMLR},
}
```

## References

### Reconstruction Baselines

1. Sitzmann et al. SIREN: Implicit Neural Representations with Periodic Activation Functions. NeurIPS 2020.
2. Saragadam et al. WIRE: Wavelet Implicit Neural Representations. CVPR 2023.
3. Tancik et al. Fourier Features Let Networks Learn High Frequency Functions in Low Dimensional Domains. NeurIPS 2020.
4. Oreshkin et al. N-BEATS: Neural Basis Expansion Analysis for Interpretable Time Series Forecasting. ICLR 2020.
5. Nie et al. PatchTST: A Time Series is Worth 64 Words. ICLR 2023.
6. Liu et al. iTransformer: Inverted Transformers Are Effective for Time Series Forecasting. ICLR 2024.
7. Wu et al. TimesNet: Temporal 2D-Variation Modeling for General Time Series Analysis. ICLR 2023.

### Interpolation Baselines

1. Chung et al. RNN-VAE / GRU. arXiv 2014.
2. Che et al. GRU-D: Recurrent Networks for Multivariate Time Series with Missing Values. Scientific Reports 2018.
3. Rubanova et al. Latent ODE / ODE-RNN for Irregularly-Sampled Time Series. NeurIPS 2019.
4. Du et al. SAITS: Self-Attention-based Imputation for Time Series. ESWA 2023.
5. Schirmer et al. CRU: Modeling Irregular Time Series with Continuous Recurrent Units. ICML 2022.
6. Zhou et al. LS4: Deep Latent State Space Models for Time-Series Generation. ICML 2023.

### Datasets

1. PhysioNet/CinC Challenge 2012 (Silva et al.)
2. USHCN Climate Network (Menne et al.)
3. Time-IMM benchmark (Chang et al., NeurIPS 2025 D&B) for EPA-Air, ClusterTrace, FNSPID
4. FNSPID (Dong et al., KDD 2024)
5. Human Activity protocol (Shukla & Marlin, ICLR 2021)

## Acknowledgments

We thank the authors of the baseline methods for open-sourcing their implementations, and in particular:

- [GRU-ODE-Bayes](https://github.com/edebrouwer/gru_ode_bayes) for PhysioNet and USHCN data
- [CRU](https://github.com/boschresearch/Continuous-Recurrent-Units) for data preprocessing
- Time-IMM for irregular benchmarks

## License

MIT License
