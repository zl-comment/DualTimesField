# 第 0 步：公平基线复现冻结协议（`fair-baselines-v1`）

**状态：** 测试集尚未开启（`2023–2024` `test` 切分在各模型完成开发期冻结前严禁加载或评分）  
**配置锚点：** `configs/fair_sota/frozen_protocol_v1.yaml`、`configs/fair_sota/fair_baseline_v1.yaml`（`price_transform: identity`）  
**分支：** `fix/fair-baselines-vst-hpo`

---

## 1. 两项锁定口径

1. **最终测试期拟合与早停口径（与开发期及历史主表一致）：**
   - 训练集严格固定为 `train`（`2015-01-01` 至 `2022-01-01`，左闭右开）；**不**将 2022 年并入训练。
   - 早停集使用 `selection`（`2022-01-01` 至 `2022-07-01`）。
     - 注：开发期 `run_equal_budget_hpo` 内部在 `2022H1` 前 60%（经 `purge_split_for_hpo` 净化切分）上早停、在后 40%（危机窗口 `hpo_eval`）上对 12 个 trial 排名；随后 `evaluate_topk_on_dev` 在 `2022H2` 上使用完整 `splits["selection"]` 早停（`fair_hpo.py:698`），与 `aligned_experiment.py`、`Full_joint` 及基础模型归档一致。Step 4 `forecasting/fair_eval_test.py` 默认采用 `selection_full` 并显式记录 `early_stop_mode` 与 `early_stop_sample_hash`。
   - 测试集 `test`（`2023-01-01` 至 `2025-01-01`）仅在所有地区 `frozen_best.json` 全部冻结后**一次性**运行 3 个种子 `[2026, 2027, 2028]`，严禁在测试集上做任何挑选或重试。

2. **三地区独立调参口径：**
   - `NSW1`、`QLD1`、`TAS1` 三地区各自独立运行相同预算的 HPO（不跨地区迁移 NSW1 超参）。
   - 每个 `(region, model)` 运行 12 个确定性采样 trial（`trial 0` 为 `DEFAULT_ANCHORS`，`seed=2026`），全部在统一 `identity` 原始电价（AUD/MWh）下评估。

---

## 2. 选配置规则（`PREDECLARED_TOPK_RULE`）

> Among the top-K distinct HPO trials ranked by 2022H1 `hpo_eval` QS (ascending), evaluate each across `--eval-seeds` (`[2026, 2027, 2028]`) on `2022H2` (`calibration` split) and select the finalist with the lowest 3-seed mean `2022H2` QS (tie-breaker: lowest `2022H1` QS, then trial index).

- 本协议固定 `K = 3`。每个地区 × 每个模型最终只产出一份 `frozen_best.json`。

---

## 3. 完整基线名单与不对称性披露

### 3.1 核心等预算 HPO 基线（9 个，均纳入 `fair_hpo.SEARCH_SPACES`）
1. `patchtst`
2. `timexer`
3. `dlinear`
4. `gatets_adapter`
5. `mlp`
6. `ddnn_jsu`（已修复 `mu`/`xi` 有界约束与 `identity` 目标空间）
7. `lightgbm`
8. `xgboost`
9. `linear`

### 3.2 滚动再校准基线（1 个，固定配方不调参）
- `rolling_lear_cp`（`forecasting/lear/rolling.py`）：`window_preset=dual_84_365`，每 `refit_days=7` 天滚动重拟合 Lasso 与各窗口 `asinh` location/scale，并在过去 `cp_window_days=56` 天 OOS 滚动残差上校准共形区间。
- **表内必须单独标注「滚动再校准」**：其使用了 `2022–2024` 截至 `t-1h` 的近期已实现电价与外生输入，与静态仅拟合于 `2015–2021` 的基线存在信息时窗不对称。

### 3.3 沿用已核验归档的 4 个基础模型
- `tabpfn_v3`（`Q` 表，公共输入，`pretraining_overlap=unaudited`）
- `chronos2_zeroshot`（`Q` 表，受限输入，`pretraining_overlap=unaudited`）
- `moirai2_zeroshot`（`P` 表，受限输入，`pretraining_overlap=unaudited`）
- `timesfm25_xreg`（`P` 表，受限输入，`pretraining_overlap=unaudited`）
- 因测试切分与拟合边界未改变，沿用 `DualTimesField-foundation-baselines` 原始预测并在统一 `score_predictions` 口径下重算核验，种子列标注确定性单次结果（无伪重复方差）。

### 3.4 本轮不纳入行 & 本文主体方法
- **本轮不做**：`lasso_arx72_cp`、`pricefm`、`nhits_qra`、`lightgbm_cp`、`lightgbm_qra`、`xgboost_cp`。
- **本文方法 `Full_joint`**：不属于基线，不在基线调参表占行，留到最后单独跑并单列对比；`NSW1` 本批已运行的静态 `full` 仅保留作内部参照，移出基线总表。

---

## 4. 有效行标准与测试集样本哈希一致性要求

1. **格子完整性**：随机性基线须完整跑齐 `3 regions × 3 seeds = 9` 格（`[2026, 2027, 2028]`），先逐 seed 计算三地区等权宏平均，再报告 3 seed 均值 ± 样本标准差（`ddof=1`）。
2. **Q/P 表分离**：`Q` 表（`[0.05, 0.10, 0.50, 0.90, 0.95]`）主指标为 `QS = 2 × mean_pinball`、排序后 `q50 MAE`、地区平均 `RMSE_pooled`、`80%/90%` 覆盖率；`P` 表仅报告中位数 MAE 与 RMSE，不混排 QS。
3. **异常与发散处理**：开发期及测试期出现数值发散（非有限值、数量级爆炸）或覆盖率严重偏离目标（例如 `90%` 覆盖率显著失真/区间塌缩）的模型，**必须在汇总表下方单独列出诊断，不得静默删行、换种子或截断替换**。
4. **测试集 `sample_hash` 与起点一致性**：Step 4 与 Step 5 必须校验同一地区全部基线（含新跑模型、`rolling_lear_cp` 及复用基础模型）的 `test` `sample_hash`、`origin_unix` 与 `target_time_unix` 逐元素完全一致；Step 4 执行脚本 `forecasting/fair_eval_test.py` 强制校验 `frozen_best.json`、防重标记 `.test_eval_executed.json` 并写入项目测试集使用台账。

---

## 5. 各地区/模型运行时实际代码 Commit 溯源记录

由于 `NSW1` 启动期间同步修复了滚动 LEAR 与协议脚手架，以下如实记录各任务实际进程启动时磁盘对应的 commit：

| 地区 | 模型 | 运行时 `git commit` | 进程启动时间（UTC） / 状态 |
|---|---|---|---|
| `NSW1` | `ddnn_jsu`、`patchtst`、`timexer`、`lightgbm`、`full`（内部参照） | `c714204` | `2026-12-02T12:31:04Z`（前 4 项已完成，`lightgbm` 运行中） |
| `NSW1` | `mlp`、`xgboost` | `bbdcd96` | `12:45:39Z`（完成）、`13:08:09Z`（运行中） |
| `NSW1` | `dlinear`、`gatets_adapter` | `6a9a6b4` | `13:15:29Z`（完成）、`13:56:xxZ`（运行中） |
| `NSW1` | `linear`、`rolling_lear_cp` | `577f668` | 待启动（本协议提交后即运行） |
| `QLD1` | 全部 9 个 HPO 模型 + `rolling_lear_cp` | `577f668` | 待启动（本协议提交后即运行） |
| `TAS1` | 全部 9 个 HPO 模型 + `rolling_lear_cp` | `577f668` | 待启动（本协议提交后即运行） |
