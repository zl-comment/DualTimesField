# 路线 1 开发规划与预注册验证协议：双窗加权滚动 GBDT 及其与路线 2（`LS-ACI`）叠加净增益验证（仅限 2023 年前）

## 1. 问题与核心假设
- **静态树模型的漂移痛点**：在 `fair-baselines-v1` 中，静态均匀训练的 `LightGBM` 对 `2015–2021` 历史样本赋予相同梯度权重且不再更新分裂节点，在 `2022H2` 危机漂移折上仅为 `38.59 ± 0.05` QS（排第 6，远逊于同协议 `TimeXer 34.16` 与 `PatchTST 34.38`）。
- **短期线性滚动的局限**：仅依赖 84/365 天样本重拟合的 `rolling_lear_cp` 虽在 `2022H2` 降至 `34.38`，但在极端电价尖峰期缺少长期罕见稀缺案例支撑，测试期出现多次 >\$16,600/MWh 的预测爆炸（`RMSE = 2309.8`）。
- **路线 1 假设（双时间尺度指数混合加权 + 严格因果滚动重拟合）**：
  1. 保留完整 2 年（`window_long_days = 730`，涵盖两轮完整年度四季与罕见尖峰样本）的历史窗口并设定样本底权 `w_min = 0.05`，防止树模型在尾部 5%/95% 分位缺少稀缺支撑而发散；
  2. 通过双指数混合权重将有效梯度重心向近期快速漂移窗口收敛：
     $$u(\Delta t) = (1 - \alpha_{\text{fast}}) \exp\left(-\frac{\Delta t}{\tau_{\text{slow}}}\right) + \alpha_{\text{fast}} \exp\left(-\frac{\Delta t}{\tau_{\text{fast}}}\right)$$
     先按均值归一化 $u \leftarrow u / \bar{u}$，再截断底权 $u \leftarrow \max(u, w_{\min})$，最后再按均值归一化使 $\mathbb{E}[w] = 1$（保证有效学习率与 `min_child_samples` 尺度稳定）；
  3. 每隔 `refit_days` 天（`84` 天季度重训与 `42` 天半季度重训）在严格因果边界 `target_time_unix[:, -1] <= block_origin - 86400` 上滚动重拟合各地区冻结的超参数 `LightGBM` 五分位树，复用完全相同的 1,465 维 `flatten_inputs` 输入与 `fair_hpo_v3` 冻结树结构超参数（零额外树结构 HPO）；
  4. 与冻结的路线 2（`docs/research/route2_selection_frozen_20261204.json`，零重调参）直接串行叠加，检验**训练期时序适应（路线 1）+ 推理期在线共形校准（路线 2）**是否产生真实净增益。

---

## 2. 严格护栏与零泄露时间线
- **测试集绝对零接触**：全流程拒绝读取或写入 `outputs/fair_hpo_v3_test` 与任何 `2023–2024` 测试切分，所有路径均经 `assert_no_test_split_path` 强制校验，`docs/research/fair_baselines_test_ledger.json` 保持未修改。
- **两套严格无未来统计泄露的历史时间线**：
  1. `t_2015_2021`（`load_end_exclusive = '2022-01-01'`，特征标准化仅拟合于 `2015–2019`）：
     - `train`：`2015-01-01` 至 `2020-01-01`
     - `selection`：`2020` 常态选型折（`8,761` 起点）
     - `calibration`：`2021` 常态保留确认折（`8,737` 起点，Stage 2 前绝对不看；前面附带 56 天因果预热段供路线 2 状态收敛）
  2. `t_2015_2022`（`fair_baseline_v1.yaml`，`load_end_exclusive = '2023-01-01'`，特征标准化拟合于 `2015–2021`）：
     - `train`：`2015-01-01` 至 `2022-01-01`
     - `selection`：`2022H1` 危机选型折（`4,321` 起点）
     - `calibration`：`2022H2` 危机保留确认折（`4,393` 起点，Stage 2 前绝对不看；前面精确拼接与 `FairHPO-Static-LGBM` 一致的 `1,706` 起点预热段，组成严格相同的 `1,706 + 4,393 = 6,099` 起点流）

---

## 3. Stage 1 选型折协议（`2020` + `2022H1`，`seed=2026`）
对 `B_lgbm`（`static_uniform`，全因果历史等权重 `w=1`）与预注册的 **8 组候选配置**（覆盖静态 `2y` 对照、季度 `84d` 滚动与半季度 `42d` 滚动）进行评估：
1. `static_unif2y`: `mode="static_weighted", window_long_days=730, refit_days=None, tau_slow=1e9, tau_fast=1e9, alpha_fast=0.0, min_weight=0.05`
2. `sw_balanced`: `mode="static_weighted", window_long_days=730, refit_days=None, tau_slow=540.0, tau_fast=56.0, alpha_fast=0.35, min_weight=0.05`
3. `sw_agile`: `mode="static_weighted", window_long_days=730, refit_days=None, tau_slow=365.0, tau_fast=28.0, alpha_fast=0.50, min_weight=0.05`
4. `roll84_unif2y`: `mode="rolling_weighted", window_long_days=730, refit_days=84, tau_slow=1e9, tau_fast=1e9, alpha_fast=0.0, min_weight=0.05`
5. `roll84_balanced`: `mode="rolling_weighted", window_long_days=730, refit_days=84, tau_slow=540.0, tau_fast=56.0, alpha_fast=0.35, min_weight=0.05`
6. `roll84_agile`: `mode="rolling_weighted", window_long_days=730, refit_days=84, tau_slow=365.0, tau_fast=28.0, alpha_fast=0.50, min_weight=0.05`
7. `roll42_balanced`: `mode="rolling_weighted", window_long_days=730, refit_days=42, tau_slow=540.0, tau_fast=56.0, alpha_fast=0.35, min_weight=0.05`
8. `roll42_agile`: `mode="rolling_weighted", window_long_days=730, refit_days=42, tau_slow=365.0, tau_fast=28.0, alpha_fast=0.50, min_weight=0.05`

**选型与冻结规则**：
- 可行性过滤（相对 `B_lgbm`）：`macro_QS_2020 <= 1.005 * B_QS_2020` 且两选型折（`2020`、`2022H1`）× 三地区 × `{80%, 90%}` 最大覆盖率绝对偏差恶化 `<= 0.015`（若无满足者则按最小违约度兜底并如实披露）。
- 在可行配置中最小化等权比值目标：
  $$J = 0.5 \cdot \frac{\text{macro\_QS}_{2020}}{\text{B\_QS}_{2020}} + 0.5 \cdot \frac{\text{macro\_QS}_{2022\text{H}1}}{\text{B\_QS}_{2022\text{H}1}}$$
- 冻结并落盘 SHA256 后方解锁 Stage 2：记录 `SW-Winner`（组 `1–3` 静态加权最优）、`Roll-Winner`（组 `4–8` 滚动加权最优）与 `R1-Winner`（8 组全局最优）。

---

## 4. Stage 2 双制度保留确认折与叠加门槛（`2021` 常态 + `2022H2` 漂移，3 种子 `2026/2027/2028`）
在 `2021`（`seed=2026`）与 `2022H2`（3 种子 `[2026, 2027, 2028]`；其中 `NSW1` 因 `subsample=1.0, colsample_bytree=1.0` 跨种子确定性完全一致，验证后复用 `seed=2026` 轨迹；`QLD1` 与 `TAS1` 实跑全部 3 种子）上形成 **底座 × 校准 (`Identity`, `R28`, `LS-CQR`, `LS-ACI`)** 完整因子矩阵，所有成对统计检验采用 7 天同期成对块自助法（`B=2000`, `seed=2026`）：

1. **路线 1 独立门槛（相对 `B_lgbm`）**：
   - **`R1-G1`（`2022H2` 漂移收益）**：宏 `QS` 与宏 `MAE` 均严格优于 `B_lgbm`，且 7 天块自助法 95% CI 上界 `< 0`；
   - **`R1-G2`（`2021` 常态安全）**：`macro_QS <= 1.005 * B_QS`、`macro_MAE <= 1.005 * B_MAE` 且单区 `QS` 退化不超过 `1.0%`；
   - **`R1-G3`（覆盖率校准保持）**：`2021` 与 `2022H2` 上三地区 `{80%, 90%}` 覆盖绝对偏差相对 `B_lgbm` 恶化均 `<= 0.010`。

2. **路线 1 + 路线 2 叠加净增益门槛（零重调参使用冻结 `LS-ACI`）**：
   - **`S-G1`（`2022H2` 净增益）**：`macro_QS(R1-Winner + LS-ACI)` 同时严格低于 `FairHPO-Static-LGBM + LS-ACI` 与 `B_lgbm + LS-ACI`（3 种子均值及 7 天块自助法 95% CI）；
   - **`S-G2`（`2021` 常态安全）**：`macro_QS(R1-Winner + LS-ACI) <= 1.005 * macro_QS(B_lgbm + LS-ACI)` 且通过 `R1-G2`；
   - **`S-G3`（叠加后覆盖保持）**：`2021` 与 `2022H2` 上均满足 `R1-G3`（覆盖绝对偏差恶化相对 `B_lgbm <= 0.010`）。
