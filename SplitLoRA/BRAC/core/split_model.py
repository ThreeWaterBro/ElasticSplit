#  ------------------------------------------------------------------------------------------
#  Copyright (c) 2024, FDU
#  ------------------------------------------------------------------------------------------
#  Copyright (c) 2026, ElasticSplit Project
#  All rights reserved.
"""GPT-2 按层切分模型实现。

将完整的 GPT-2 模型切分为客户端部分（embedding + 前 N 层）
和服务器部分（后 L-N 层 + ln_f + lm_head）。
"""
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from transformers import GPT2Config, GPT2LMHeadModel

from core.lora_layer import ElasticLoRA

LORA_TARGETS: List[str] = ["q", "k", "v", "o"]


class LoRAInjectedBlock(nn.Module):
    """把原 GPT-2 TransformerBlock 包裹起来，为 attn 的 q/k/v/o 注入 ElasticLoRA。

    LoRA 增量直接加在 hidden_states 上（简化实现：把 LoRA 视作残差支路）。
    """

    def __init__(
        self,
        block: nn.Module,
        hidden: int,
        layer_idx: int,
        ranks: Dict[str, int],
        alpha: float = 16.0,
    ):
        super().__init__()
        self.block = block
        self.layer_idx = layer_idx
        self.hidden = hidden
        self.loras = nn.ModuleDict(
            {t: ElasticLoRA(hidden, hidden, rank=ranks.get(t, 0), alpha=alpha) for t in LORA_TARGETS}
        )
        for p in self.block.parameters():
            p.requires_grad = False
        for p in self.loras.parameters():
            p.requires_grad = True

    def set_ranks(self, ranks: Dict[str, int]) -> None:
        """设置各 LoRA 分支的秩。"""
        for t in LORA_TARGETS:
            self.loras[t].resize_rank(ranks.get(t, 0))

    def get_AB(self) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
        """获取所有 LoRA 分支的 A, B 矩阵对。"""
        return {t: (self.loras[t].A, self.loras[t].B) for t in LORA_TARGETS}

    def forward(self, hidden_states, output_attentions: bool = False, **kwargs):
        """前向传播。

        Args:
            hidden_states: 输入隐藏状态
            output_attentions: 是否返回注意力权重
            **kwargs: 其他参数

        Returns:
            如果 output_attentions=True，返回 (output, attention_weights)
            否则返回 output
        """
        # 原始 GPT-2 block 支持 output_attentions
        base = self.block(hidden_states, output_attentions=output_attentions, **kwargs)
        if isinstance(base, tuple):
            base_h = base[0]
            attentions = base[2] if len(base) >= 3 else None
            rest = base[1:]
        else:
            base_h = base
            attentions = None
            rest = ()
        delta = sum(self.loras[t](hidden_states) for t in LORA_TARGETS)
        out_h = base_h + delta
        if output_attentions and attentions is not None:
            return (out_h,) + rest + (attentions,)
        return (out_h,) + rest if rest else out_h


class ClientPart(nn.Module):
    """客户端部分：embed + layers[0:split_point]"""

    def __init__(
        self,
        base_model: GPT2LMHeadModel,
        split_point: int,
        ranks_per_layer: Dict[int, Dict[str, int]],
    ):
        super().__init__()
        self.wte = base_model.transformer.wte
        self.wpe = base_model.transformer.wpe
        self.drop = base_model.transformer.drop
        self.split_point = split_point
        hidden = base_model.config.hidden_size

        self.blocks = nn.ModuleList(
            [
                LoRAInjectedBlock(
                    base_model.transformer.h[i], hidden, i, ranks_per_layer.get(i, {})
                )
                for i in range(split_point)
            ]
        )
        for p in self.wte.parameters():
            p.requires_grad = False
        for p in self.wpe.parameters():
            p.requires_grad = False

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor = None,
        output_attentions: bool = False,
    ) -> torch.Tensor:
        """前向传播。

        Args:
            input_ids: [batch, seq_len]
            attention_mask: 注意力掩码（当前未使用）
            output_attentions: 是否返回注意力权重

        Returns:
            如果 output_attentions=True，返回 (h, attentions) 元组
            否则返回 h: 激活值 [batch, seq_len, hidden]
        """
        B, T = input_ids.shape
        pos = torch.arange(T, device=input_ids.device).unsqueeze(0)
        x = self.drop(self.wte(input_ids) + self.wpe(pos))

        all_attentions = [] if output_attentions else None
        for block in self.blocks:
            out = block(x, output_attentions=output_attentions)
            if output_attentions and isinstance(out, tuple) and len(out) > 1:
                # (hidden_states, ..., attention_weights)
                x = out[0]
                all_attentions.append(out[-1])  # 最后一个是当前层的 attention
            else:
                x = out[0] if isinstance(out, tuple) else out
        return (x, all_attentions) if output_attentions else x


class ServerPart(nn.Module):
    """服务器部分：layers[split_point:] + ln_f + lm_head，支持从任意深度 start_layer 接入。"""

    def __init__(
        self,
        base_model: GPT2LMHeadModel,
        split_point: int,
        ranks_per_layer: Dict[int, Dict[str, int]],
    ):
        super().__init__()
        self.split_point = split_point
        hidden = base_model.config.hidden_size
        total_L = base_model.config.n_layer

        self.blocks = nn.ModuleList(
            [
                LoRAInjectedBlock(
                    base_model.transformer.h[i], hidden, i, ranks_per_layer.get(i, {})
                )
                for i in range(split_point, total_L)
            ]
        )
        self.ln_f = base_model.transformer.ln_f
        self.lm_head = base_model.lm_head
        for p in self.ln_f.parameters():
            p.requires_grad = False
        for p in self.lm_head.parameters():
            p.requires_grad = False

    def forward(
        self, activations: torch.Tensor, start_layer: int, labels: torch.Tensor = None
    ) -> Dict[str, torch.Tensor]:
        """从 activations（对应 start_layer 层的输入）开始前向到输出。

        Args:
            activations: 客户端传来的激活值 [batch, seq_len, hidden]
            start_layer: 起始层索引（通常等于 split_point）
            labels: 可选，标签用于计算损失

        Returns:
            包含 logits 和 loss 的字典
        """
        x = activations
        for block in self.blocks:
            out = block(x)
            x = out[0] if isinstance(out, tuple) else out
        x = self.ln_f(x)
        logits = self.lm_head(x)
        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
        return {"logits": logits, "loss": loss}


def split_gpt2(
    model: GPT2LMHeadModel,
    split_point: int,
    ranks_client: Dict[int, Dict[str, int]],
    ranks_server: Dict[int, Dict[str, int]],
) -> Tuple[ClientPart, ServerPart]:
    """将 GPT-2 模型切分为客户端和服务器部分。

    Args:
        model: 原始 GPT-2 模型
        split_point: 切分点（客户端负责的层数）
        ranks_client: 客户端每层的 LoRA 秩，格式 {layer_idx: {"q": 8, ...}}
        ranks_server: 服务器每层的 LoRA 秩，格式 {layer_idx: {"q": 8, ...}}

    Returns:
        (client, server) 元组
    """
    client = ClientPart(model, split_point, ranks_client)
    server = ServerPart(model, split_point, ranks_server)
    return client, server
