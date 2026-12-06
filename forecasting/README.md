# 电价概率预测：三层正交抗漂移框架与公平基线库（`forecasting/`）

本目录包含本文提出的三路线正交抗漂移自适应预测模块（`forecasting/drift_adaptation/`）以及统一数据对齐下的 `fair-baselines-v1` 对比基线与外部验证底座。

## 1. 本文核心创新模块（`forecasting/drift_adaptation/`）

- `rolling_gbdt.py` / `_lgbm_worker.py`：**路线 1（参数层自适应）**——双时间尺度指数加权（730 天长窗 + 底权 `0.05` 防尖峰爆炸 + 快慢双核衰减）配合严格 `t - 24h` 因果边界的 42 天周期滚动 LightGBM。
- `online_calibrator.py`：**路线 2（推理层在线校准）**——严格 24 小时成熟滞后的非对称位置–尺度在线共形推断（`LS-ACI` / `LS-CQR` / `R28`）及 7 天日历同步块自助法统计检验。
- `robust_anchor_norm.py`：**路线 3（表征层即插即用局部锚定）**——72h 滚动中位数与截断四分位距尺度归一化 `RobustAnchorTransform`、因果 `predispatch_rrp` 预调度电价融合锚定及 `asinh_tail_compress` 平滑尾部压缩，跨架构兼容 `dlinear`、`patchtst`、`full` 等异构神经底座。

## 2. 对比基线与外部验证底座

| 子包 | 模型标识 | 角色说明 |
|---|---|---|
| `lightgbm/` | `lightgbm` | `fair-baselines-v1` 静态树基线 & 路线 1 冻结树结构基座 |
| `xgboost/` | `xgboost` | `fair-baselines-v1` 静态树基线 |
| `dlinear/` | `dlinear` | `fair-baselines-v1` 静态分解神经基线 & 路线 3 跨架构验证底座 |
| `patchtst/` | `patchtst` | `fair-baselines-v1` 静态 Transformer 基线 & 路线 3 跨架构验证底座 |
| `timexer/` | `timexer` | `fair-baselines-v1` 外生增强 Transformer 静态基线 |
| `gatets/` | `gatets_adapter` | `fair-baselines-v1` 门控时序静态基线 |
| `mlp/` | `mlp` | `fair-baselines-v1` 多层感知机静态基线 |
| `linear/` | `linear` | `fair-baselines-v1` 线性分位静态基线 |
| `ddnn_jsu/` | `ddnn_jsu` | `fair-baselines-v1` 分布参数化电价概率基线（Johnson SU） |
| `lear/` (`lasso/`) | `rolling_lear_cp` | `fair-baselines-v1` 周期滚动再校准线性 + 共形区间基线 |
| `full/` (`no_fields/`) | `full` (`DualTimesField`) | 外部连续时间神经场预测底座（Zhang et al., 2026），用于验证路线 3 与融合框架在神经场架构上的通用性 |
