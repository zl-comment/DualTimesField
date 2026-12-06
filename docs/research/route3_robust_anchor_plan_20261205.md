# 路线 3 规划、架构设计及完整测试运行手册：鲁棒局部归一化 + Predispatch 锚定（仅限 2023 年前）

## 1. 动机与核心数学原理
为什么神经网络底座（`DLinear`、`PatchTST`、`DualTimesField / full`）在静态训练下面对跨市场年度制度迁移（`2015–2021 → 2022H2` 或 `→ 2023–2024`）表现大幅波动？
1. **全局 Z-score 与均值/方差 RevIN 的结构缺陷**：
   - 全局 `train_zscore` 将静态均值与方差锁死在旧制度上，输入水平与方差随燃料价格/发电结构漂移时出现分布外平移；
   - `RevIN` 按每条 72 小时历史序列的 `mean / std` 做归一化，但澳洲电价富含极少数高达 `+\$15,000/MWh` 的孤立尖峰：只要 72h 窗口内出现 1 个尖峰，`std` 就会被瞬间撑大 5–15 倍，导致同窗口内其余 71 小时的正常价格波形被挤压成零，解码反归一化后产生严重失真。
2. **路线 3 四重机制（`forecasting/drift_adaptation/robust_anchor_norm.py`）**：
   - **鲁棒局部中心与尺度**：用 72h 历史原价的滚动中位数 $m_t = \operatorname{median}(y_{t-71:t})$ 替代均值，用截断归一化四分位距 $\sigma_t = \operatorname{clip}\big((Q_{75} - Q_{25})/1.349,\ \sigma_{\min}, \sigma_{\max}\big)$ 替代标准差（上下界 $\sigma_{\min}=\max(\sigma_{\text{floor}}, Q^{\text{train}}_{10})$、$\sigma_{\max}=Q^{\text{train}}_{99}$ 严格仅由训练集拟合）。
   - **因果预调度价差锚定**：从 `future_exogenous` 无泄露提取原始预调度预测价 `predispatch_rrp` $\hat{p}^{\text{pd}}_{t,h}$，限幅后与局部中位数线性融合构建非静态条件基线：
     $$a_{t,h} = (1 - \gamma_{\text{pd}}) m_t + \gamma_{\text{pd}} \operatorname{clip}(\hat{p}^{\text{pd}}_{t,h},\ m_t - c_{\text{pd}} \sigma_t,\ m_t + c_{\text{pd}} \sigma_t)$$
     网络只预测无量纲条件残差 $z_{t,h} = (y_{t,h} - a_{t,h}) / \sigma_t$，推理时按 $\hat{q}_{t,h,\tau} = a_{t,h} + \sigma_t \hat{z}_{t,h,\tau}$ 精准还原至真实 AUD/MWh 空间。
   - **分段平滑尾部压缩 `asinh_tail_compress`**：对标准化后超过阈值 $\tau$ 的极端输入（历史价格残差与非二值外生变量）应用 $x \mapsto \operatorname{sign}(x)(\tau + \operatorname{arcsinh}(|x|-\tau))$，保留正常区间线性精度同时防止极端外生变量打爆线性/注意力权重；**自动跳过二值标志列**（`predispatch_covered`、`ic_covered`）。
   - **可选高波动率样本加权 `beta_sigma`**：训练损失按 $(\sigma_t / \bar{\sigma}_{\text{train}})^{\beta_\sigma}$ 加权，抑制低波动样本主导全部梯度。

---

## 2. 预注册验证协议与门槛（全流程严禁接触 `2023–2024` 测试集）
- **Stage 1（`2020 + 2022H1`，`seed=2026`）**：每个底座对比 `GlobalZ` 与 6 组候选：
  `{med_iqr_t6, med_iqr_t6_bs05, anchor35_t6, anchor35_t6_bs05, anchor70_t6, anchor35_t4}`。
  约束：`macro_QS_2020 <= 1.005 * GlobalZ_QS_2020` 且最大单区覆盖恶化 `<= 0.015`，最小化等权比 $0.5 \cdot (QS_{2020}/QS_{2020}^{\text{base}}) + 0.5 \cdot (QS_{2022\text{H}1}/QS_{2022\text{H}1}^{\text{base}})$。同时在 Stage 1 上从网格 `{1.0, 0.85, 0.75, 0.65, 0.50}` 冻结 `R1+R3` 凸混合权重 `best_w_r1`，写入 [route3_selection_frozen_20261205.json](file:///root/workspace/Code/DualTimesField/docs/research/route3_selection_frozen_20261205.json)。
- **Stage 2（`2021` 常态 + `2022H2` 危机漂移 3 种子 + 路线 2 `LS-ACI` + `R1+R3+R2` 集成）**：
  - `R3-G1..G3`：独立 `R3-Winner` 相对 `GlobalZ` 在 `2022H2` 显著净增益（7 天块自助法 95% CI 上界 `< 0`）、`2021` 退化 `<= 0.5%`、覆盖恶化 `<= 1.0%`；
  - `S3-G1..G3`：`R3-Winner + LS-ACI` 是否显著超越同底座 `GlobalZ + LS-ACI`；
  - `U-G1..G3`：三路线联合 `Unified (w_r1 * roll42_balanced + (1-w_r1) * R3-Winner) + LS-ACI` 相对当前最优 `roll42_balanced + LS-ACI`（`29.60` QS）是否产生进一步显著净增益。

---

## 3. 测试与自助运行指南（在 `server89` 执行）

进入代码目录：
```bash
cd /root/workspace/Code/DualTimesField
```

### 第 1 步：运行全部单元测试（仅需 ~1 分钟）
```bash
# 仅测路线 3 单元测试（含 DLinear / PatchTST / DualTimesField full 烟测）
PYTHONPATH=. .venv/bin/pytest tests/test_drift_route3_norm.py -v

# 运行全部抗漂移测试（路线 1 + 2 + 3）
PYTHONPATH=. .venv/bin/pytest tests/test_drift_*.py -v
```

### 第 2 步：启动前零开销配置与 GPU 干跑自检（~2 秒）
```bash
PYTHONPATH=. .venv/bin/python scripts/run_route3_dev_validation.py \
  --backbones dlinear patchtst full \
  --gpus 0 1 2 7 \
  --stage dry-run
```
确认输出 `"status": "DRY_RUN_OK"`，检查可见 GPU、任务数以及 `route1_stage1_preds_available` / `route1_stage2_preds_available` 状态。

### 第 3 步：启动开发期实验（支持后台防断连 + 断点续跑）

- **快速验证（推荐先跑 `dlinear` 与 `patchtst`，4 卡 L40 并行约 15–25 分钟）**：
  ```bash
  GPUS="0 1 2 7" ./scripts/run_route3_dev.sh dlinear patchtst
  ```
- **完整全量（含三类外部神经底座 `dlinear` / `patchtst` / `full`，并行约 40–70 分钟）**：
  ```bash
  GPUS="0 1 2 7" ./scripts/run_route3_dev.sh dlinear patchtst full
  ```
- **仅单卡或自定义输出目录**：
  ```bash
  GPUS="0" OUT_DIR="outputs/drift_adaptation/route3_dev_test" ./scripts/run_route3_dev.sh dlinear
  ```

### 第 4 步：监控进度与中断续跑
```bash
# 实时查看进度日志
tail -f outputs/drift_adaptation/route3_dev_20261205/run.log

# 查看 4 张 GPU 利用率
watch -n 5 nvidia-smi
```
脚本对每个 `(backbone, region, fold, arm, seed)` 均原子落盘至 `outputs/drift_adaptation/route3_dev_20261205/preds/`。若中途停止，重新执行完全相同的启动命令会自动跳过已完成的 `.npz` 作业继续跑。

### 第 5 步：查看结果与仅重渲染报告
跑完后主结果自动生成于：
- 中文总结报告：`docs/research/route3_robust_anchor_result_20261205.md`
- Stage 1 冻结配置：`docs/research/route3_selection_frozen_20261205.json`
- 机器可读全量指标与 Bootstrap 置信区间：`outputs/drift_adaptation/route3_dev_20261205/results.json`

若需重新生成 Markdown 报告而不再重训：
```bash
PYTHONPATH=. .venv/bin/python scripts/run_route3_dev_validation.py \
  --backbones dlinear patchtst full \
  --stage render-only
```
