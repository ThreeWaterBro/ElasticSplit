#  ------------------------------------------------------------------------------------------
#  Copyright (c) 2024, FDU
#  ------------------------------------------------------------------------------------------
#  Copyright (c) 2026, ElasticSplit Project
#  All rights reserved.
"""ElasticLoRA: 支持运行时动态调整秩的 LoRA 层实现。

调整语义：
- 增大秩：新增维度用 Kaiming 初始化；旧部分 A/B 保持不变
- 减小秩：丢弃尾部维度（按奇异值排序的下发已在 aggregator_stacking 处理）
"""
import math

import torch
import torch.nn as nn


class ElasticLoRA(nn.Module):
    """LoRA 层，支持运行时动态调整秩。

    Attributes:
        in_dim: 输入维度
        out_dim: 输出维度
        rank: 当前秩
        alpha: 缩放因子
        scaling: alpha / rank，用于控制 LoRA 影响的缩放
    """

    def __init__(self, in_dim: int, out_dim: int, rank: int, alpha: float = 16.0):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank if rank > 0 else 0.0

        if rank > 0:
            self._A = nn.Parameter(torch.zeros(rank, in_dim))
            self._B = nn.Parameter(torch.zeros(out_dim, rank))
            nn.init.kaiming_uniform_(self._A, a=math.sqrt(5))
            nn.init.zeros_(self._B)
        else:
            self._A = None
            self._B = None

    @property
    def A(self) -> torch.Tensor:
        """返回 A 矩阵。"""
        if self._A is not None:
            return self._A
        return torch.zeros(0, self.in_dim)

    @property
    def B(self) -> torch.Tensor:
        """返回 B 矩阵。"""
        if self._B is not None:
            return self._B
        return torch.zeros(self.out_dim, 0)

    def resize_rank(self, new_rank: int) -> None:
        """动态调整秩。训练中途调用。

        Args:
            new_rank: 新的秩值

        Note:
            - 增大秩：新增维度用 Kaiming 初始化 A，B 保持 0（保证初始 ΔW=0）
            - 减小秩：丢弃尾部维度（假设已按奇异值排序）
        """
        if new_rank == self.rank:
            return

        device = self._A.device if self._A is not None else torch.device("cpu")

        if new_rank == 0:
            self._A = None
            self._B = None
            self.rank = 0
            self.scaling = 0.0
            return

        new_A = torch.zeros(new_rank, self.in_dim, device=device)
        new_B = torch.zeros(self.out_dim, new_rank, device=device)

        if self._A is not None:
            keep = min(self.rank, new_rank)
            new_A[:keep] = self._A.data[:keep]
            new_B[:, :keep] = self._B.data[:, :keep]

        if new_rank > (self.rank or 0):
            extra = new_rank - (self.rank or 0)
            nn.init.kaiming_uniform_(new_A[-extra:], a=math.sqrt(5))

        self._A = nn.Parameter(new_A)
        self._B = nn.Parameter(new_B)
        self.rank = new_rank
        self.scaling = self.alpha / new_rank

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播。

        Args:
            x: 输入张量，形状 [batch, seq, in_dim]

        Returns:
            LoRA 增量，形状 [batch, seq, out_dim]
        """
        if self.rank == 0 or self._A is None:
            return torch.zeros(
                *x.shape[:-1], self.out_dim, device=x.device, dtype=x.dtype
            )
        return (x @ self._A.T @ self._B.T) * self.scaling


if __name__ == "__main__":
    lora = ElasticLoRA(64, 64, rank=8)
    x = torch.randn(2, 10, 64)
    y = lora(x)
    assert y.shape == (2, 10, 64)
    lora.resize_rank(16)
    assert lora.A.shape == (16, 64)
    y2 = lora(x)
    assert y2.shape == (2, 10, 64)
    print("[PASS] ElasticLoRA resize")
