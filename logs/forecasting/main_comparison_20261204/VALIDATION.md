# 公平基线主表验证（2026-12-04）

10 个输出、90 格，全部来自 fair-baselines-v1 一次性测试评估（代码 commit `ac3db99`），逐格从保存的预测重新评分，与运行时记录的分数完全一致，测试行与上一版主表的测试行逐元素一致。每个模型覆盖三个地区和三个 seed；确定性 seed 重复不代表独立重复实验。上一版主表的任何行都没有并入本表。

更新命令：`PYTHONPATH=. .venv/bin/python scripts/update_main_comparison_fair_baselines.py`。缺格、台账不完整、测试行不一致或评分不一致均拒绝发布。

详见 [机器可读核验](verification.json)、[主表](README.md)和[公平基线评估表](../fair_baselines_test_20261203/README.md)。
