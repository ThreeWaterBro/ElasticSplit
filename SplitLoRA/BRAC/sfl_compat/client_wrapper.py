#  ------------------------------------------------------------------------------------------
#  Copyright (c) 2026, ElasticSplit Project
#  All rights reserved.
"""ClientWrapper：适配 BRAC 的 ClientPart 为 SFLCompressor 期望的接口。

SFLCompressor 期望：
  - forward(input_ids, attention_mask) -> (h, alpha)
  - h: cut_layer 处的隐藏状态 [B, L, d]
  - alpha: 注意力权重导出重要性分数 [B, L]

BRAC 的 ClientPart：
  - forward(input_ids, output_attentions=True) -> (h, all_attentions)
  - 已支持 output_attentions 参数，直接返回注意力权重
"""
import torch
import torch.nn as nn
from typing import Optional, Tuple


class ClientWrapper(nn.Module):
    """包装 BRAC 的 ClientPart，支持输出 (h, alpha)。"""

    def __init__(self, client_part: nn.Module, cut_layer: int):
        """初始化 ClientWrapper。

        Args:
            client_part: BRAC ClientPart 实例
            cut_layer: 切分层索引（客户端负责 layers[0:cut_layer]）
        """
        super().__init__()
        self.client_part = client_part
        self.cut_layer = cut_layer

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """前向传播。

        Args:
            input_ids: 输入 token IDs [batch, seq_len]
            attention_mask: 注意力掩码（当前未使用）

        Returns:
            (h, alpha) 元组
            - h: cut_layer 处的隐藏状态 [B, L, d]
            - alpha: 重要性分数 [B, L]
        """
        # 调用 BRAC ClientPart，支持 output_attentions
        output = self.client_part(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_attentions=True,
        )

        # 解析输出：h, all_attentions
        if isinstance(output, tuple):
            h, all_attentions = output
        else:
            h = output
            all_attentions = None

        # 从最后一层（cut_layer - 1）的注意力计算 alpha
        if all_attentions is not None and len(all_attentions) > 0:
            # attn_weights: [B, H, L, L]
            attn = all_attentions[-1]  # 最后一层的注意力
            # 按式 (4-7)：对头求均值，对 query 位置求和
            alpha = attn.mean(dim=1).sum(dim=1).detach()  # [B, L]
        else:
            # Fallback：如果没有注意力，使用均匀分布
            B, L, D = h.shape
            alpha = torch.ones(B, L, device=h.device, dtype=h.dtype)

        return h, alpha
