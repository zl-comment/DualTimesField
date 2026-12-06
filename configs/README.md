# 配置目录（`configs/`）

本目录仅保留主路线与 `fair-baselines-v1` 公平评估所需的有效配置：

- `fair_sota/fair_baseline_v1.yaml`：统一数据边界、特征工程、`identity` 原始电价空间及训练协议主配置（路线 1 / 2 / 3 开发集与 `2023–2024` 正式测试集共同锚点）。
- `fair_sota/frozen_protocol_v1.yaml`：`fair-baselines-v1` 预注册协议元数据锁。
- `<model>/aligned.yaml`（`full`、`no_fields`、`dlinear`、`patchtst`、`timexer`、`gatets`、`mlp`、`linear`、`ddnn_jsu`、`lightgbm`、`xgboost`、`lasso`）：各模型独立对齐配置参考。
- 路线 1 / 2 / 3 在开发集 Stage 1 冻结的选型超参数 JSON 统一存放在 `docs/research/route{1,2,3}_selection_frozen_*.json`（经 SHA256 硬锁校验）。
