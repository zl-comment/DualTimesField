# DualTimesField: Three-Route Anti-Drift Probabilistic Electricity Price Forecasting

面向多制度漂移电力市场（澳洲国家电力市场 AEMO `NSW1` / `QLD1` / `TAS1`，`2015–2024`）的概率电价预测专属代码库，包含连续时间趋势与离散事件双场模型（`DualTimesField`）、**三路线正交抗漂移自适应体系（路线 1 / 2 / 3 独立消融与融合）**以及严格同口径重跑的 **`fair-baselines-v1` 10 模型基准体系**。

---

## 1. 核心结果与实验文档索引

- **`2023–2024` 正式测试集一次性盲测报告**：[`docs/research/drift_adaptation_test_result_20261205.md`](docs/research/drift_adaptation_test_result_20261205.md)
  - [预注册盲测协议](docs/research/drift_adaptation_test_protocol_20261205.md) · [测试审计台账](docs/research/drift_adaptation_test_ledger.json)
- **`2020–2022` 开发集三路线选型与验证总览**：[`docs/research/drift_adaptation_routes123_dev_summary_20261205.md`](docs/research/drift_adaptation_routes123_dev_summary_20261205.md)
  - **路线 1（双窗因果滚动 GBDT）**：[方案](docs/research/route1_rolling_gbdt_plan_20261204.md) · [冻结参数](docs/research/route1_selection_frozen_20261204.json) · [结果](docs/research/route1_rolling_gbdt_result_20261204.md)
  - **路线 2（非对称位置–尺度在线共形校准 `LS-ACI`）**：[方案](docs/research/route2_asymmetric_aci_plan_20261204.md) · [冻结参数](docs/research/route2_selection_frozen_20261204.json) · [结果](docs/research/route2_asymmetric_aci_result_20261204.md)
  - **路线 3（鲁棒局部中位数/IQR 归一化 + 预调度电价锚定）**：[方案](docs/research/route3_robust_anchor_plan_20261205.md) · [冻结参数](docs/research/route3_selection_frozen_20261205.json) · [结果](docs/research/route3_robust_anchor_result_20261205.md)
- **`fair-baselines-v1` 官方 10 基线对照表**：[`logs/forecasting/main_comparison_20261204/README.md`](logs/forecasting/main_comparison_20261204/README.md) · [协议](docs/research/fair_baselines_protocol_20261202.md) · [基线台账](docs/research/fair_baselines_test_ledger.json)

---

## 2. 仓库目录结构

```text
DualTimesField/
├── src/dualfield/                  # 底层连续趋势场 (CTF) 与离散事件场 (DGF) 核心算子
│   ├── __init__.py
│   └── core.py
├── forecasting/                    # 电价概率预测主模块与公平基线
│   ├── drift_adaptation/           # 三路线抗漂移核心实现
│   │   ├── rolling_gbdt.py         # 路线 1：双时间尺度加权 42d 因果滚动 LightGBM
│   │   ├── _lgbm_worker.py         # LightGBM 直方图复用多进程并行核
│   │   ├── online_calibrator.py    # 路线 2：严格 24h 成熟滞后非对称 LS-ACI / LS-CQR
│   │   └── robust_anchor_norm.py   # 路线 3：局部中位数/IQR 归一化 + predispatch 锚定
│   ├── full/ & no_fields/          # 本文 DualTimesField 电价预测主模型及去场消融
│   ├── {dlinear,patchtst,timexer,gatets,mlp,linear,ddnn_jsu,lightgbm,xgboost,lear,lasso}/
│   │                               # fair-baselines-v1 10 个公平对比基线实现
│   ├── aligned_inputs.py           # 统一无泄露 72h→24h 时序特征与样本哈希对齐
│   ├── aligned_scoring.py          # 统一五分位 [0.05,0.10,0.50,0.90,0.95] 评分器
│   ├── fair_hpo.py                 # 三地区独立等预算 HPO 与 Top-K 冻结评估
│   └── fair_eval_test.py           # 基线一次性受控测试评估器
├── configs/                        # 数据边界与模型配置（fair_sota/fair_baseline_v1.yaml）
├── scripts/                        # 路线 1/2/3 开发集验证与 2023–2024 正式测试评估入口
├── docs/research/                  # 预注册协议、Stage-1 冻结 JSON、审计台账与实验报告
├── logs/forecasting/               # 已发布 fair-baselines-v1 10 基线测试主表与核验文件
└── tests/                          # 122 项因果性、防泄露、数值等价与端到端单元测试
```

---

## 3. 核心实验总览（`NSW1` / `QLD1` / `TAS1` 三地区 × 3 种子宏平均）

| 评估层级 | 代表方法 | `2021` 平稳折 QS | `2022H2` 危机折 QS | `2023–2024` 测试 QS ± SD | 测试 MAE ± SD | 测试 RMSE | 测试 80% / 90% 覆盖 |
|---|---|---:|---:|---:|---:|---:|---:|
| 官方静态树最优 | `FairHPO-Static-LGBM` | 20.28* | 38.59 ± 0.05 | 24.01 ± 0.01 | 37.06 ± 0.01 | 276.9 | 72.4% / 84.9% |
| 官方静态神经最优 | `FairHPO-Static-DLinear` | — | 36.57 ± 0.43 | 26.11 ± 0.21 | 44.46 ± 0.51 | 275.4 | 78.2% / 90.2% |
| 官方开发期神经最优 | `FairHPO-Static-TimeXer` | — | 34.16 ± 0.37 | 29.30 ± 0.18 | 46.33 ± 0.43 | 278.0 | 74.0% / 86.2% |
| 官方滚动再校准基线 | `Rolling-LEAR+CP` | — | 34.38 ± 0.00 | 30.05 ± 0.00 | 45.07 ± 0.00 | 2309.8 | 80.3% / 89.8% |
| 原始静态双场对照 | `DualTimesField (GlobalZ)` | 21.31 | 39.08 ± 1.79 | 27.14 ± 0.51 | 46.28 ± 1.20 | 269.3 | 73.6% / 86.3% |
| **本文纯静态（仅路线 3）** | **`DualTimesField + R3`** | **20.24** | **31.79 ± 0.30** | **26.11 ± 0.10** | **38.75 ± 0.17** | **271.8** | 84.8% / 93.2% |
| **本文纯神经（路线 3 + 2）** | **`DualTimesField + R3 + LS-ACI`** | **20.09** | **30.25 ± 0.20** | **25.46 ± 0.03** | **38.47 ± 0.16** | **271.8** | **82.0% / 91.4%** |
| **本文滚动树（路线 1 + 2）** | **`Route1_RollLGBM + LS-ACI`** | **19.69** | **29.60 ± 0.03** | **23.01 ± 0.01** | **34.50 ± 0.01** | 275.0 | **78.4% / 88.9%** |
| **本文三路线旗舰统一系统** | **`Unified (R1 + DualTimesField_R3) + LS-ACI`** | **18.95** | **27.72 ± 0.06** | **23.19 ± 0.02** | **35.15 ± 0.06** | **273.0** | **81.2% / 91.1%** |

---

## 4. 快速复现与验证命令

```bash
# 1. 运行全部 122 项单元测试（因果遮断、测试集防泄露、断点逐位等价、评分契约）
PYTHONPATH=. .venv/bin/python -m pytest -v

# 2. 开发集验证（严格仅限 2023 年前切分）
PYTHONPATH=. .venv/bin/python scripts/run_route2_dev_validation.py
PYTHONPATH=. .venv/bin/python scripts/run_route1_dev_validation.py --workers 24 --threads-per-worker 4
PYTHONPATH=. .venv/bin/python scripts/run_route3_dev_validation.py --backbones dlinear patchtst full --stage dry-run

# 3. 2023–2024 正式测试集受控评估（含 SHA256 冻结校验与防重跑锁）
PYTHONPATH=. .venv/bin/python scripts/run_drift_adaptation_test_eval.py --dry-run
```

## License

MIT License
