# full (External Dual-Field Neural Backbone)

实现类型：**外部神经场架构适配**（Zhang et al., ICML 2026, `https://github.com/WisdomTogether/DualTimesField`）。

说明：将外部连续时间趋势场（CTF）+ 离散事件场（DGF）表示架构适配至统一 72h→24h 电价概率预测接口（底层算子位于 `src/dualfield/core.py`），与 `dlinear`、`patchtst` 共同作为异构神经预测底座，用于验证本文路线 3（`RobustAnchorNorm`）与三路线融合框架的跨架构通用性。

配置：[configs/full/aligned.yaml](../../configs/full/aligned.yaml)。实验模型 ID：`full`。
