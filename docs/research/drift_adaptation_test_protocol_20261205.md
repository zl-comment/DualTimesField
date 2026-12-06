# 抗漂移自适应预测体系（路线 1 / 2 / 3）一次性正式测试集（`2023–2024`）预注册评估协议

**协议编号：** `drift-adaptation-test-v1`（严格对齐 `fair-baselines-v1` 一次性盲测规范）  
**代码基线与开发集冻结归档点：** `archive/drift-adaptation-routes123-dev`（分支 `feat/drift-adaptation`）  
**配置锚点：** `configs/fair_sota/fair_baseline_v1.yaml`（通过 `load_test_eval_config` 将 `load_end_exclusive` 解锁至 `2025-01-01`，所有特征/目标统计量严格仅在 `train: 2015-01-01..2022-01-01` 上拟合，`preprocessing_hash` 保持逐位不变）  
**受控执行入口：** `scripts/run_drift_adaptation_test_eval.py`  
**测试审计台账：** `docs/research/drift_adaptation_test_ledger.json`（保持原 `docs/research/fair_baselines_test_ledger.json` 10 模型基线记录只读不修改）

---

## 1. 预注册冻结超参数与 SHA256 硬锁（零测试集调参）

评估启动前强制校验工作树 `git_dirty == False` 且以下三份开发集冻结文件 SHA256 逐字节一致，任何不匹配直接拒绝运行：

1. **路线 1 冻结配置**（`docs/research/route1_selection_frozen_20261204.json`）
   - **SHA256**：`229faea99763a535ff7e363440ad073b04356cfd5e5eb37f2f79369cb254b142`
   - **锁定参数（`roll42_balanced`）**：`window_long_days=730, refit_days=42, tau_slow_days=540.0, tau_fast_days=56.0, alpha_fast=0.35, min_weight=0.05`；树结构超参数严格沿用各地区 `outputs/fair_hpo_v3/<REGION>/lightgbm/frozen_best.json`。
2. **路线 2 冻结配置**（`docs/research/route2_selection_frozen_20261204.json`）
   - **SHA256**：`83d42da404c767cd03454c326dcb8918d8c0ecca0b9ba70b2e760998dc2fb411`
   - **锁定参数（`LS-ACI`）**：`w_loc=28, beta_loc=1.0, c_loc=40.0, eta=0.03, rho=0.001`（附带记录 `LS-CQR`：`w_loc=28, beta_loc=1.0, c_loc=40.0, w_scale=56, lambda_scale=0.65`）。
3. **路线 3 与三路线融合冻结配置**（`docs/research/route3_selection_frozen_20261205.json`）
   - **SHA256**：`7f4c1498b1bb02821bded41eff14b6202dd6bd34bf55ac493dd89573c923482e`
   - **`full (DualTimesField)`**：`anchor70_t6`（`gamma_pd=0.70, tau_price=6.0, tau_exog=4.5, c_pd=8.0, sigma_floor=10.0, beta_sigma=0.0`），冻结混合权重 `best_w_r1 = 0.50`。
   - **`patchtst`**：`anchor70_t6`，`best_w_r1 = 0.50`。
   - **`dlinear`**：`anchor35_t4`（`gamma_pd=0.35, tau_price=4.0, tau_exog=3.5, c_pd=8.0, sigma_floor=10.0, beta_sigma=0.0`），`best_w_r1 = 0.50`。

---

## 2. 三档信息时窗分层与完整消融评估矩阵

为消除任何信息时窗不对称争议，同时完整验证分开单路线与组合系统的正交增益，一次性评估以下三档方法（三地区 `NSW1/QLD1/TAS1` × 三随机种子 `[2026, 2027, 2028]`，每地区测试集严格对齐 `17,521` 个起点 × `24` 小时）：

### Tier 1：纯静态模型组（Zero Post-2021 Weight/Residual Update，与 9 个 `fair-baselines-v1` HPO 基线 100% 同信息量）
- 训练边界：`train [2015-01-01, 2022-01-01)`；早停边界：`selection_full [2022-01-01, 2022-07-01)`（与 `fair_eval_test.py` 完全一致，**不将 2022 并入训练**）；`RobustAnchorTransform` 分位阈值严格仅在 `train` 上拟合。
1. `DualTimesField_GlobalZ`（外部神经场底座 `full` 原始静态全局 Z-score 对照）
2. **`DualTimesField_R3`**（`full + anchor70_t6`，仅路线 3，验证路线 3 在连续神经场底座上的增益）
3. **`PatchTST_R3`**（`patchtst + anchor70_t6`，仅路线 3，验证路线 3 在分块 Transformer 上的增益）
4. **`DLinear_R3`**（`dlinear + anchor35_t4`，仅路线 3，验证路线 3 在线性分解底座上的增益）

### Tier 2：静态底座 + 推理期 24h 因果在线共形校准组（Post-hoc Online Conformal Recalibration，底座不重训）
- 统一因果预热契约：所有模型均以各自的 `calibration (2022H2, 4,393 起点)` 真实样本外预测拼接 `test (2023–2024, 17,521 起点)` 组成 `21,914` 起点流输入 `calibrate_trajectory_ls_aci`（严格 `origin_unix[j] + 86400 <= origin_unix[t]`），截取后 `17,521` 个测试起点评分。
5. `DualTimesField_GlobalZ+LS-ACI`（仅路线 2 作用在外部 `full` 底座上）
6. **`DualTimesField_R3+LS-ACI`、`PatchTST_R3+LS-ACI`、`DLinear_R3+LS-ACI`**（**路线 3 + 路线 2 组合**，跨三类异构神经底座）
7. **外部公平基线同装 `LS-ACI` 对照组**（读取 `outputs/fair_hpo_v3/<R>/<M>/topk_2022h2` 对应冻结 trial 的 `2022H2` 预测 + `outputs/fair_hpo_v3_test/<R>/<M>` 测试预测，零训练开销同口径套用冻结 `LS-ACI`）：
   - `FairHPO_LightGBM+LS-ACI`、`FairHPO_XGBoost+LS-ACI`、`FairHPO_DLinear+LS-ACI`、`FairHPO_PatchTST+LS-ACI`、`FairHPO_TimeXer+LS-ACI`

### Tier 3：周期因果滚动重拟合 + 在线共形校准组（Periodic Causal Rolling Refit，同口径对标 `rolling_lear_cp`）
- 滚动边界：在拼接时间线 `[train, selection, calibration, test]` 上自 `calibration` 起点（`2022-07-01`）起每 `42` 天滚动重拟合（Block-0 轮次选择严格仅使用 `2022-07-01` 前因果历史，绝不接触 `2022H2` 或 `2023–2024` 标签；每个滚动块严格满足 `target_time_unix[:, -1] <= block_origin - 86400`）。
8. `Route1_RollLGBM`（**仅路线 1**：`roll42_balanced` 未校准输出）
9. **`Route1_RollLGBM+LS-ACI`**（**路线 1 + 路线 2 组合**：`roll42_balanced + LS-ACI`）
10. `Unified_Full_NoACI`（**路线 1 + 路线 3 组合**，无路线 2：`0.5 * roll42_balanced + 0.5 * DualTimesField_R3`）
11. **`Unified_DLinear+LS-ACI`、`Unified_Full+LS-ACI`、`Unified_PatchTST+LS-ACI`**（**路线 1 + 路线 3 + 路线 2 三路线全组合**，跨三类异构神经底座融合验证）

---

## 3. 防重跑锁、样本对齐校验与统计诊断要求

1. **一次性防重跑标记**：评分前在 `outputs/drift_adaptation_eval_2023_2024/.test_eval_executed.json` 写入状态锁并在 `docs/research/drift_adaptation_test_ledger.json` 记录 `started`；完成后置为 `completed`，此后拒绝任何重复评估运行（仅允许 `--render-only` 从既有 `test_results.json` 重排版报告）。
2. **逐元素对齐硬断言**：每个地区的 `test` `sample_hash`、`origin_unix`、`target_time_unix` 与 `actual` 必须与 `outputs/fair_hpo_v3_test/<REGION>/lightgbm/seed2026.npz` 100% 逐元素相等。
3. **成对统计检验与分制度剖析**：
   - 7 天日历同步成对块自助法 95% CI（`B=2000, seed=2026`）；
   - 按年份（`2023` vs `2024`）及按真实电价制度（常规 `0 <= y < 300`、尖峰 `y >= 300 AUD/MWh`、负电价 `y < 0 AUD/MWh`）输出分层 `QS`、`MAE` 与覆盖率诊断；
   - 按协议第 4.3 条检查全预测张量是否存在非有限值或超出市场上限（`$16,600/MWh`）的数值发散。
