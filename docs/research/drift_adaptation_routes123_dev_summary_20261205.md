# 抗漂移自适应预测体系（路线 1 / 2 / 3）2023 年前开发集完整归档总览

**归档分支：** `feat/drift-adaptation`  
**综合里程碑 Tag：** `archive/drift-adaptation-routes123-dev`  
**分阶段里程碑 Tags：**
- `archive/legacy-v5-agent-and-fair-baselines`（`6a91990`）：10 模型公平基线及清理前完整归档点
- `archive/route2-asymmetric-aci-dev`（`4678571`）：路线 2（非对称 `LS-CQR` / `LS-ACI` 在线共形校准）开发验证归档
- `archive/route1-rolling-gbdt-dev`（`4babafc`）：路线 1（双窗指数混合加权因果滚动 LightGBM + `LS-ACI`）开发验证归档
- `archive/route3-robust-anchor-dev`（`eedf4bc`）：路线 3（鲁棒局部中位数/IQR 归一化 + 因果预调度锚定 + 三路线集成）开发验证归档

**测试集隔离审计：** 全流程通过 `assert_no_test_split_path` 强制拦截 `2023–2024` 测试路径；`docs/research/fair_baselines_test_ledger.json` 与 `archive/legacy-v5-agent-and-fair-baselines` 逐字节完全一致（零接触）。

---

## 1. 代码模块、验证脚本与单测结构

### 1.1 核心包：`forecasting/drift_adaptation/`
- [`__init__.py`](../../forecasting/drift_adaptation/__init__.py)：统一公共导出接口（17 个核心类与函数）。
- [`online_calibrator.py`](../../forecasting/drift_adaptation/online_calibrator.py)：**路线 2**——严格 24h 成熟滞后因果在线校准（`Identity`、`R28`、`LS-CQR`、`LS-ACI`）、7 天成对块自助法置信区间 `paired_block_bootstrap_ci`、测试集路径守卫 `assert_no_test_split_path`。
- [`_lgbm_worker.py`](../../forecasting/drift_adaptation/_lgbm_worker.py) & [`rolling_gbdt.py`](../../forecasting/drift_adaptation/rolling_gbdt.py)：**路线 1**——双时间尺度指数混合权重 `compute_dual_window_weights`、无未来泄露双时间线 memmap 缓存 `TimelineMemmapCache`、`Dataset.set_label` 直方图复用与多频率共享块调度 `run_batched_kernel_specs`（支持 `_ckpt_rounds` / `_ckpt_blocks` 原子断点续跑）。
- [`robust_anchor_norm.py`](../../forecasting/drift_adaptation/robust_anchor_norm.py)：**路线 3**——因果 72h 局部中位数/截断四分位距归一化 `RobustAnchorTransform`、无泄露原始预调度电价提取 `extract_raw_predispatch_rrp`、平滑尾部压缩 `asinh_tail_compress`（自动保护二值标志列）以及适配 `dlinear`/`patchtst`/`full (DualTimesField)` 的统一训练评估器 `fit_neural_route3`。

### 1.2 开发集验证脚本与单元测试
| 路线 | 验证脚本 | 单元测试 | 预注册方案与结果报告 | Stage 1 冻结参数与 SHA256 |
|---|---|---|---|---|
| **路线 2** | `scripts/run_route2_dev_validation.py` | `tests/test_drift_aci.py` (6 项) | `route2_asymmetric_aci_plan_20261204.md`<br>`route2_asymmetric_aci_result_20261204.md` | `route2_selection_frozen_20261204.json`<br>`83d42da404c767cd...` |
| **路线 1** | `scripts/run_route1_dev_validation.py` | `tests/test_drift_rolling_gbdt.py` (6 项) | `route1_rolling_gbdt_plan_20261204.md`<br>`route1_rolling_gbdt_result_20261204.md` | `route1_selection_frozen_20261204.json`<br>`229faea99763a535...` |
| **路线 3** | `scripts/run_route3_dev_validation.py`<br>`scripts/run_route3_dev.sh` | `tests/test_drift_route3_norm.py` (6 项) | `route3_robust_anchor_plan_20261205.md`<br>`route3_robust_anchor_result_20261205.md` | `route3_selection_frozen_20261205.json`<br>`7f4c1498b1bb0282...` |

---

## 2. 跨路线开发集核心指标总表（`2021` 常态安全折 + `2022H2` 危机漂移折 3 种子）

| 路线层级 | 代表模型 / 组合 | `2021` 常态宏 QS | `2021` 宏 MAE | `2021` 80%/90% 覆盖 | `2022H2` 危机宏 QS ± SD | `2022H2` 宏 MAE ± SD | `2022H2` 80%/90% 覆盖 | 预注册全门槛判定 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 静态神经参照 | `TimeXer` (`fair-baselines-v1`) | — | — | — | 34.16 | — | — | 基线参照 |
| 静态树基线 | `FairHPO-Static-LGBM` | — | — | — | 38.59 ± 0.05 | 67.26 ± 0.12 | 62.20% / 77.11% | 基线参照 |
| 静态外部神经场对照 | `DualTimesField (full, GlobalZ)` | 21.31 | 33.84 | 72.69% / 87.09% | 39.08 ± 1.79 | 75.46 ± 3.45 | 67.00% / 83.98% | 基线参照 |
| **仅路线 2** | `FairHPO-Static-LGBM + LS-ACI` | — | — | — | 33.29 ± 0.04 | 58.46 ± 0.08 | 76.06% / 86.77% | **R2 ALL PASS** |
| **仅路线 2** | `DLinear (fair_hpo) + LS-ACI` | — | — | — | 32.67 ± 0.30 | 61.79 ± 1.19 | 77.80% / 88.70% | 跨底座零调参增益 |
| **仅路线 1** | `roll42_balanced` (42d 双窗滚动 GBDT) | 19.66 | 29.74 | 73.76% / 86.75% | 30.35 ± 0.00 | 49.00 ± 0.02 | 62.40% / 78.06% | G1/G2 过，G3 欠覆盖未过 |
| **路线 1 + 2** | **`roll42_balanced + LS-ACI`** | **19.69** | **29.56** | **78.79% / 89.34%** | **29.60 ± 0.03** | **48.39 ± 0.01** | **75.39% / 87.02%** | **R1+R2 ALL PASS** |
| **仅路线 3** | `full + anchor70_t6` | 20.24 | 29.30 | 84.13% / 91.81% | 31.79 ± 0.30 | 53.46 ± 0.59 | 77.70% / 88.94% | R3-G1 过，常态偏保守未过 G2/G3 |
| **路线 3 + 2** | `DLinear + anchor35_t4 + LS-ACI` | 19.66 | 28.77 | 80.83% / 90.39% | 30.73 ± 0.31 | 46.63 ± 0.39 | 81.81% / 90.71% | S3-G1 过，2021 轻微波动 |
| **路线 3 + 2** | `PatchTST + anchor70_t6 + LS-ACI` | 20.63 | 30.75 | 80.88% / 90.48% | 30.99 ± 0.23 | 47.91 ± 0.82 | 81.76% / 90.89% | **S3 ALL PASS** |
| **路线 3 + 2** | **`full + anchor70_t6 + LS-ACI`** | **20.09** | **29.19** | **81.20% / 90.56%** | **30.25 ± 0.20** | **51.26 ± 0.49** | **80.58% / 90.64%** | **S3 ALL PASS（Stage1 严格可行）** |
| **路线 1 + 3 + 2** | **`Unified(DLinear, w=0.50) + LS-ACI`** | **18.77** | **27.45** | **80.65% / 90.56%** | **28.12 ± 0.14** | **45.54 ± 0.31** | **80.17% / 90.04%** | **U ALL PASS** |
| **路线 1 + 3 + 2** | **`Unified(PatchTST, w=0.50) + LS-ACI`** | **19.14** | **28.15** | **80.77% / 90.68%** | **28.11 ± 0.15** | **45.80 ± 0.38** | **80.46% / 90.29%** | **U ALL PASS** |
| **路线 1 + 3 + 2** | **`Unified(full, w=0.50) + LS-ACI`** | **18.95** | **27.72** | **80.90% / 90.64%** | **27.72 ± 0.06** | **46.74 ± 0.18** | **79.83% / 90.18%** | **U ALL PASS** |

---

## 3. 核心机制正交性结论

1. **路线 1（参数层时序适应）**：42 天双指数混合加权滚动重训解决了树模型分裂点随市场制度老化的偏差（`MAE: 67.26 → 49.00`），但有限重训步长无法消除日内突发异方差冲击下的区间欠覆盖（`cov80 = 62.4%`）。
2. **路线 3（表征层局部尺度与预调度锚定）**：消除了全局 `GlobalZ` 在电价中枢迁移与 `\$15,000/MWh` 尖峰下的表征失真，使 `DLinear`、`PatchTST` 与外部连续神经场底座 `full` 在危机折均实现大幅跃升（叠加 `LS-ACI` 后达 `30.25–30.99`），但单独使用时在平稳期略微保守过覆盖。
3. **路线 2（推理期非对称在线共形校准 `LS-ACI`）**：双向动态调节上下分位尺度，既能弥补路线 1 危机期的欠覆盖，又能收紧路线 3 平稳期的过覆盖，使 **`R1+R2`**、**`full(R3)+R2`** 与 **`Unified(R1+full(R3))+R2`** 全部零重调参通过预注册常态安全、漂移显著增益与双制度覆盖率校准三重门槛。

---

## 4. 本地实验产物缓存路径（`server89`，gitignore 隔离）
- 路线 1 缓存与预测：`outputs/drift_adaptation/route1_dev_20261204/`
- 路线 3 缓存与预测：`outputs/drift_adaptation/route3_dev_20261205/`
