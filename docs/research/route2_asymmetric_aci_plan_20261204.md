# 路线 2 预注册设计与双制度开发验证方案：非对称位置–尺度在线共形校准（`LS-CQR` 与 `LS-ACI`）

**日期：** 2026-12-04  
**分支：** `feat/drift-adaptation`  
**状态：** 预注册方案（尚未读取或评分任何 `2021` / `2022H2` 验证结果，严禁触碰 `2023–2024` 测试集）

---

## 1. 目标与问题定义

直接针对 `mature_residual_controls_20261027` 中 `R28` 暴露出的单一失败根因进行修复：
- `R28`（过去 28 天成熟残差中位数平移）在 `2022H2` 漂移期上将三地区宏 `MAE` 降低了 `8.22`（`68.40 → 60.18`）、宏 `QS` 降低了 `2.88`（`39.06 → 36.18`），甚至优于 `Full_joint`（`37.02`）；
- 但 `R28` 对五个分位数做等量平移而**保持区间宽度 `W80/W90` 完全冻结**，导致 `QLD1` 与 `TAS1` 覆盖率绝对偏差恶化 `1.3%–3.2%`（超出 `1.0%` 红线）而被判失败。

本方案设计并严格预注册两类纯因果**位置–尺度自适应后校准器**（`LS-CQR` 与 `LS-ACI`）：在保留近期位置纠偏能力的同时，根据近期成熟误差对**上尾（$q_{90}, q_{95}$）与下尾（$q_{05}, q_{10}$）**分别做非对称自适应放缩。

---

## 2. 严格因果成熟度契约与测试集隔离

1. **成熟度定义**：在预测起点 $t$（输出 $[t, t+23\text{h}]$），历史起点 $j$ 的残差与覆盖反馈仅当其完整 24 小时目标窗口已严格实现后才可见：
   $$\text{origin}[j] + 24 \times 3600 \le \text{origin}[t]$$
2. **测试集硬隔离**：代码显式禁止加载或读取任何包含 `fair_hpo_v3_test` 或 `/test` 的路径；所有选参、调优与确认均限制在 `2019–2022H2`（`2023-01-01` 之前）。

---

## 3. 数学形式与对照家族

设基础预测排序后五分位为 $\hat{q}_{t,h,\tau}$（$\tau \in \{0.05, 0.10, 0.50, 0.90, 0.95\}$），记中位数 $\hat{m}_{t,h} = \hat{q}_{t,h,0.50}$，上偏展宽 $\hat{s}^+_{t,h,\tau} = \max(\hat{q}_{t,h,\tau} - \hat{m}_{t,h}, s_{\min})$（$\tau \in \{0.90, 0.95\}$），下偏展宽 $\hat{s}^-_{t,h,\tau} = \max(\hat{m}_{t,h} - \hat{q}_{t,h,\tau}, s_{\min})$（$\tau \in \{0.05, 0.10\}$），其中 $s_{\min} = 2.0\text{ AUD/MWh}$。

1. **`identity`（`B` 静态底座）**：$\tilde{q}_{t,h,\tau} = \hat{q}_{t,h,\tau}$。
2. **`r28_location_only`（`R28` 历史对照）**：同 lead $h$ 上统计满足 `t - 28*86400 < j` 且 `j + 24*3600 <= t` 的成熟残差 $y_{j,h} - \hat{m}_{j,h}$ 中位数，以 $\beta=1.0$、限幅 `[-30, 30]` 统一平移五分位。
3. **`ls_cqr`（位置–非对称滚动共形尺度校准）**：
   - **位置项**：在 `(t - W_loc*86400, t - 24*3600]` 上按 lead 计算成熟残差中位数 $d_{t,h}$，得 $\tilde{m}_{t,h} = \hat{m}_{t,h} + \beta_{\text{loc}} \cdot \operatorname{clip}(d_{t,h}, -C_{\text{loc}}, C_{\text{loc}})$。
   - **非对称尺度项**：在 `(t - W_scale*86400, t - 24*3600]` 窗口内池化 24 个 lead，以经位置校正后的轨迹 $\tilde{m}_{j,h}$ 为基准计算无量纲一致化比值：
     $$r^+_{j,h,\tau} = \frac{y_{j,h} - \tilde{m}_{j,h}}{\hat{s}^+_{j,h,\tau}} \ (\tau \in \{0.90, 0.95\}), \qquad r^-_{j,h,\tau} = \frac{\tilde{m}_{j,h} - y_{j,h}}{\hat{s}^-_{j,h,\tau}} \ (\tau \in \{0.05, 0.10\})$$
     取 $q^+_\tau = \operatorname{Quantile}_\tau(r^+_\tau)$、$q^-_\tau = \operatorname{Quantile}_{1-\tau}(r^-_\tau)$（样本起点数不足 `min_scale_origins=48` 时回退 $1.0$），向先验尺度 $1.0$ 收缩并限幅：$\kappa^\pm_{t,\tau} = \operatorname{clip}(1.0 + \lambda_{\text{scale}}(q^\pm_\tau - 1.0), \kappa_{\min}, \kappa_{\max})$。
     重构 $\tilde{q}_{t,h,\tau} = \tilde{m}_{t,h} \pm \kappa^\pm_{t,\tau} \hat{s}^\pm_{t,h,\tau}$，并从 $\tilde{m}_{t,h}$ 向外执行单调累积投影以保证 $q_{05} \le q_{10} \le q_{50} \le q_{90} \le q_{95}$。
4. **`ls_aci`（位置–在线非对称 ACI 尺度反馈）**：
   - 位置项同 `ls_cqr`。
   - 为上下分位分别维护对数尺度状态 $\ell^+_\tau$（$\tau \in \{0.90, 0.95\}$，目标上超率 $\alpha^+_\tau = 1-\tau$）与 $\ell^-_\tau$（$\tau \in \{0.05, 0.10\}$，目标下超率 $\alpha^-_\tau = \tau$），初始 $0.0$（$\kappa=1.0$）。
   - 在起点 $t$ 按时间顺序处理所有新成熟的历史起点 $j$（用其当时实际发布的校准分位 $\tilde{q}_{j,h,\tau}$）：
     $$u^+_{j,\tau} = \frac{1}{H}\sum_{h=1}^H \mathbf{1}\{y_{j,h} > \tilde{q}_{j,h,\tau}\}, \quad \ell^+_\tau \leftarrow \operatorname{clip}\big((1-\rho)\ell^+_\tau + \eta(u^+_{j,\tau} - \alpha^+_\tau),\ \log\kappa_{\min},\ \log\kappa_{\max}\big)$$
     $$u^-_{j,\tau} = \frac{1}{H}\sum_{h=1}^H \mathbf{1}\{y_{j,h} < \tilde{q}_{j,h,\tau}\}, \quad \ell^-_\tau \leftarrow \operatorname{clip}\big((1-\rho)\ell^-_\tau + \eta(u^-_{j,\tau} - \alpha^-_\tau),\ \log\kappa_{\min},\ \log\kappa_{\max}\big)$$
   - 以 $\kappa^\pm_{t,\tau} = \exp(\ell^\pm_\tau)$ 重构五分位并从 $\tilde{m}_{t,h}$ 向外保证单调性。

---

## 4. 三阶段前测试开发验证协议与冻结门槛

### 数据流
拼接 `outputs/forecasting/v5_joint_history_20261019_full_r1/oof/<REGION>/{2019,2020,2021,2022,2022H2}/bundle.npz`（三地区 `NSW1/QLD1/TAS1`，每区共 `34,944` 个严格递增起点；`2019` 仅作 `2020` 的因果预热）。

### Stage 1：选型折（仅使用 `2020` 平稳折 + `2022` [`2022H1`] 危机折）
对 `ls_cqr` 与 `ls_aci` 各自预先固定的 12 组网格：
- `ls_cqr`：`W_loc ∈ {14, 28}`，`beta_loc ∈ {0.75, 1.0}`，`C_loc = 40.0`，`W_scale = 56`，`lambda_scale ∈ {0.35, 0.65, 1.0}`，`kappa_bounds = (0.65, 2.2)`。
- `ls_aci`：`W_loc ∈ {14, 28}`，`beta_loc ∈ {0.75, 1.0}`，`C_loc = 40.0`，`eta ∈ {0.03, 0.06, 0.12}`，`rho = 0.001`，`kappa_bounds = (0.65, 2.2)`。

在满足 `macro_QS_2020 <= 1.005 * B_QS_2020` 及两折三地区 `80%/90%` 覆盖率绝对偏差恶化均 `<= 0.01` 的可行配置中，最小化 `0.5 * (macro_QS_2020 / B_QS_2020) + 0.5 * (macro_QS_2022H1 / B_QS_2022H1)`（若无配置满足 `0.01` 覆盖过滤，则优先取最大覆盖偏差恶化最小者并如实披露）。冻结后写入 `selection_frozen.json` 及 SHA256，**再解锁 Stage 2**。

### Stage 2：双制度保留确认折（`2021` 常态安全折 + `2022H2` 漂移收益折）
三项硬门槛同时成立方为通过：
- **Gate G1（`2022H2` 漂移收益）**：宏 `QS` 与宏 `MAE` 严格优于 `B`，且 7 天同步成对块自助法（`B=2000`, `seed=2026`）95% CI 上界 `< 0`。
- **Gate G2（`2021` 常态安全）**：宏 `QS <= 1.005 * B_QS` 且宏 `MAE <= 1.005 * B_MAE`，且任一单区 `QS` 退化不超过 `1.0%`。
- **Gate G3（覆盖率校准门槛）**：在 `2021` 与 `2022H2` 两折上，全部 3 个地区 × `{80%, 90%}` 均满足 `|C - nominal| - |C_B - nominal| <= 0.01`（`1.0` 个百分点）。

### Stage 3：跨底座泛化检验（`fair-baselines-v1` `2022H2`，零重调参）
将 Stage 1 冻结的唯一 `ls_cqr` 与 `ls_aci` 配置原封不动迁移到 `outputs/fair_hpo_v3/{NSW1,QLD1,TAS1}/{lightgbm,dlinear,patchtst}` 的 `2022H1_tail + 2022H2`（3 种子 `2026/2027/2028`）上，检验在树模型、线性分解模型与 Transformer 底座上是否一致有效。
