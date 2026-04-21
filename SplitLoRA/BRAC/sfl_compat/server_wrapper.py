#  ------------------------------------------------------------------------------------------
#  Copyright (c) 2026, ElasticSplit Project
#  All rights reserved.
"""ServerWrapper：适配 BRAC 的 ServerPart 为 HuggingFace 风格的接口。

SFLCompressor 期望：
  - forward(inputs_embeds=h, attention_mask=..., labels=...) -> output
  - 类似于 HuggingFace 模型

BRAC 的 ServerPart：
  - forward(activations, start_layer, labels=None) -> {"logits": ..., "loss": ...}
"""
import torch
import torch.nn as nn
from typing import Dict, Optional


class ServerWrapper(nn.Module):
    """包装 BRAC 的 ServerPart，支持 HuggingFace 风格的接口。"""

    def __init__(self, server_part: nn.Module, start_layer: int = None):
        """初始化 ServerWrapper。

        Args:
            server_part: BRAC ServerPart 实例
            start_layer: 起始层索引（默认为 ServerPart.split_point）
        """
        super().__init__()
        self.server_part = server_part
        self.start_layer = start_layer or getattr(server_part, 'split_point', 6)

    def forward(
        self,
        inputs_embeds: torch.Tensor = None,
        attention_mask: torch.Tensor = None,
        labels: torch.Tensor = None,
        **kwargs,
    ) -> Dict[str, torch.Tensor]:
        """HuggingFace 风格的前向传播。

        Args:
            inputs_embeds: 隐藏状态 [B, L, d]
            attention_mask: 注意力掩码（当前未使用）
            labels: 标签用于计算损失

        Returns:
            包含 loss 和 logits 的字典
        """
        result = self.server_part(
            activations=inputs_embeds,
            start_layer=self.start_layer,
            labels=labels,
        )
        return result

    @property
    def config(self):
        """兼容 HuggingFace 的 config 属性。"""
        return getattr(self.server_part, 'config', None)
