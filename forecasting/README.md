# 电价概率预测与三路线抗漂移自适应体系（`forecasting/`）

本目录仅保留主路线代码（**`DualTimesField` + 路线 1 / 2 / 3 抗漂移消融与融合**）及严格对齐的 `fair-baselines-v1` 10 模型基准核心组件，所有早期探索性模块与历史实验日志均已移除（历史快照保留于 Git 标签 `archive/legacy-v5-agent-and-fair-baselines`）。

## 1. 核心抗漂移自适应模块（`forecasting/drift_adaptation/`）

- `rolling_gbdt.py` / `_lgbm_worker.py`：**路线 1（训练期时序适应）**——双时间尺度指数混合加权 + 42 天严格因果滚动重拟合 LightGBM（`roll42_balanced`）。
- `online_calibrator.py`：**路线 2（推理期在线校准）**——严格 24 小时成熟滞后（`t - 24h`）的非对称位置–尺度在线共形校准（`LS-ACI` / `LS-CQR` / `R28`）及 7 天成对块自助法置信区间。
- `robust_anchor_norm.py`：**路线 3（表征层抗尖峰局部锚定）**——72 小时滚动中位数与截断四分位距局部归一化 `RobustAnchorTransform`、因果 `predispatch_rrp` 预调度电价锚定及 `asinh_tail_compress` 平滑尾部压缩，统一适配 `full`（`DualTimesField`）、`patchtst`、`dlinear` 等神经底座。

## 2. 主模型与 `fair-baselines-v1` 10 大公平对比基线

| 子包 | 模型标识 | 角色 |
|---|---|---|
| `full/` (`no_fields/`) | `full` (`DualTimesField`) | 本文连续时间趋势（CTF）+ 离散事件场（DGF）主模型及去场消融 |
| `dlinear/` | `dlinear` | 静态 HPO 神经基线 & 路线 3 跨底座验证 |
| `patchtst/` | `patchtst` | 静态 HPO 神经基线 & 路线 3 跨底座验证 |
| `timexer/` | `timexer` | 静态 HPO 神经基线 |
| `gatets/` | `gatets_adapter` | 静态 HPO 神经基线 |
| `mlp/` | `mlp` | 静态 HPO 神经基线 |
| `linear/` | `linear` | 静态 HPO 线性神经基线 |
| `ddnn_jsu/` | `ddnn_jsu` | 静态 HPO 分布参数化神经基线（Johnson SU） |
| `lightgbm/` | `lightgbm` | 静态 HPO 树基线 & 路线 1 冻结树结构基座 |
| `xgboost/` | `xgboost` | 静态 HPO 树基线 |
| `lear/` (`lasso/`) | `rolling_lear_cp` | 周期滚动再校准线性 + 共形区间基线 |

## 3. 实验与正式评估入口（`scripts/`）

- **开发集验证（严格仅限 2023 年前）**：
  - 路线 1：`PYTHONPATH=. .venv/bin/python scripts/run_route1_dev_validation.py`
  - 路线 2：`PYTHONPATH=. .venv/bin/python scripts/run_route2_dev_validation.py`
  - 路线 3 与三路线融合：`PYTHONPATH=. .venv/bin/python scripts/run_route3_dev_validation.py`
- **正式测试集一次性受控评估（`2023–2024`）**：
  - `PYTHONPATH=. .venv/bin/python scripts/run_drift_adaptation_test_eval.py --dry-run`
- **单元测试**：
  - `PYTHONPATH=. .venv/bin/python -m pytest -q`
