#  ------------------------------------------------------------------------------------------
#  Copyright (c) 2026, ElasticSplit Project
#  All rights reserved.
"""训练指标计算：PPL、梯度偏差、秩保真度等。"""
import math
from typing import List

import torch


def compute_ppl(loss: float) -> float:
    """从 loss 计算 PPL。

    Args:
        loss: 交叉熵损失

    Returns:
        PPL = exp(loss)
    """
    if not math.isfinite(loss):
        return float("inf")
    return math.exp(loss)


def gradient_norm_deviation(W_agg: torch.Tensor, W_true: torch.Tensor) -> float:
    """计算聚合梯度与真值的范数偏差。

    Args:
        W_agg: 聚合后的权重矩阵
        W_true: 真值权重矩阵

    Returns:
        相对偏差
    """
    norm_agg = torch.norm(W_agg).item()
    norm_true = torch.norm(W_true).item()
    if norm_true < 1e-8:
        return 0.0
    return abs(norm_agg - norm_true) / norm_true


def rank_fidelity(W_agg: torch.Tensor, rank_sum: int) -> float:
    """计算秩保真度。

    Args:
        W_agg: 聚合后的权重矩阵
        rank_sum: 秩的总和

    Returns:
        秩保真度 (0-1)
    """
    S = torch.linalg.svd(W_agg, full_matrices=False)[1]
    effective_rank = (S > 1e-6).sum().item()
    return min(1.0, effective_rank / max(rank_sum, 1))


def oscillation_score(ppl_history: List[float], window: int = 10) -> float:
    """计算 PPL 振荡程度。

    Args:
        ppl_history: PPL 历史
        window: 滑动窗口大小

    Returns:
        振荡分数
    """
    if len(ppl_history) < window:
        return 0.0

    recent = ppl_history[-window:]
    diffs = [abs(recent[i] - recent[i - 1]) for i in range(1, len(recent))]
    return sum(diffs) / len(diffs) if diffs else 0.0
