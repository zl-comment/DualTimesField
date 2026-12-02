"""本地实现：所有共享输入展平后的两层 MLP。

论文链接与引用 / References
--------------------------
本地通用 MLP 对照，没有对应本结构的单一原论文。所列文献仅为反向传播的经典背景，不是该电价模型或其两层/GELU/分位头设计的出处。

BibTeX（可直接复制）: 本目录 CITATIONS.bib；逐项用途与核对来源: source.json。

[rumelhart1986learning] 前馈网络反向传播的经典背景文献
Rumelhart, David E.; Hinton, Geoffrey E.; Williams, Ronald J. (1986). Learning representations by
back-propagating errors. Nature, 323, 533–536.
https://doi.org/10.1038/323533a0
"""
import numpy as np
import torch
from torch import nn
from ..aligned_inputs import INPUT_KEYS
from ..aligned_scoring import QUANTILE_LEVELS


class PlainMLP(nn.Module):
    """Independent all-input control, with no dual-field implementation dependency."""
    def __init__(self, example, horizon, hidden=64, *, layers=1, dropout=0.0, use_layer_norm=False):
        super().__init__()
        if layers < 1:
            raise ValueError("PlainMLP requires at least 1 hidden layer")
        width = sum(int(np.prod(example[k].shape[1:])) for k in INPUT_KEYS)
        self.horizon = horizon
        blocks = []
        in_dim = width
        for _ in range(layers):
            blocks.append(nn.Linear(in_dim, hidden))
            if use_layer_norm:
                blocks.append(nn.LayerNorm(hidden))
            blocks.append(nn.GELU())
            if dropout > 0.0:
                blocks.append(nn.Dropout(dropout))
            in_dim = hidden
        blocks.append(nn.Linear(hidden, horizon * len(QUANTILE_LEVELS)))
        self.network = nn.Sequential(*blocks)

    def forward(self, batch):
        flat = torch.cat([batch[k].flatten(1) for k in INPUT_KEYS], dim=1)
        return self.network(flat).reshape(-1, self.horizon, len(QUANTILE_LEVELS))
