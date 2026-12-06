# 对比基线与外部神经底座引用索引

本文件汇总仓库内 `fair-baselines-v1` 10 个对比基线模型及外部神经底座的原始文献与对应子目录 `CITATIONS.bib` / `source.json`：

| 模型标识 | 代码入口 | BibTeX | 文献说明 |
|---|---|---|---|
| `lightgbm` | [lightgbm/model.py](lightgbm/model.py) | [CITATIONS.bib](lightgbm/CITATIONS.bib) | Ke et al. (NeurIPS 2017) LightGBM 原论文 |
| `xgboost` | [xgboost/model.py](xgboost/model.py) | [CITATIONS.bib](xgboost/CITATIONS.bib) | Chen & Guestrin (KDD 2016) XGBoost 原论文 |
| `dlinear` | [dlinear/model.py](dlinear/model.py) | [CITATIONS.bib](dlinear/CITATIONS.bib) | Zeng et al. (AAAI 2023) DLinear 原论文 |
| `patchtst` | [patchtst/model.py](patchtst/model.py) | [CITATIONS.bib](patchtst/CITATIONS.bib) | Nie et al. (ICLR 2023) PatchTST 原论文；Kim et al. (ICLR 2022) RevIN |
| `timexer` | [timexer/model.py](timexer/model.py) | [CITATIONS.bib](timexer/CITATIONS.bib) | Wang et al. (NeurIPS 2024) TimeXer 原论文 |
| `gatets_adapter` | [gatets/model.py](gatets/model.py) | [CITATIONS.bib](gatets/CITATIONS.bib) | GateTS 原论文及官方核心模块适配 |
| `ddnn_jsu` | [ddnn_jsu/model.py](ddnn_jsu/model.py) | [CITATIONS.bib](ddnn_jsu/CITATIONS.bib) | Marcjasz et al. (2023) 分布神经网络 DDNN-JSU 电价概率预测论文 |
| `rolling_lear_cp` / `lasso` | [lear/rolling.py](lear/rolling.py) | [CITATIONS.bib](lear/CITATIONS.bib) | Lago et al. (Applied Energy 2021) LEAR 电价预测基准与滚动共形预测 |
| `linear` | [linear/model.py](linear/model.py) | [CITATIONS.bib](linear/CITATIONS.bib) | 线性分位回归对照基线 |
| `mlp` | [mlp/model.py](mlp/model.py) | [CITATIONS.bib](mlp/CITATIONS.bib) | 多层感知机分位回归对照基线 |
| `full` (`DualTimesField`) | [full/model.py](full/model.py) | — | Zhang et al. (ICML 2026) 外部连续时间趋势与事件神经场底座（用于路线 3 跨架构通用性验证） |
