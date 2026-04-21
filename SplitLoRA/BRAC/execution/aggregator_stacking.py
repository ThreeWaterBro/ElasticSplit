#  ------------------------------------------------------------------------------------------
#  Copyright (c) 2026, ElasticSplit Project
#  All rights reserved.
"""聚合器：拼接式 LoRA 聚合实现（SVD 截断）。"""
from typing import List, Tuple

import torch


def stack_aggregate(A_list: List[torch.Tensor], B_list: List[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
    """拼接聚合：将多个 A, B 矩阵拼接后做 SVD。

    Args:
        A_list: A 矩阵列表，每个 [rank_i, in_dim]
        B_list: B 矩阵列表，每个 [out_dim, rank_i]

    Returns:
        (A_global, B_global) 拼接后的全局矩阵
    """
    A_cat = torch.cat(A_list, dim=0)
    B_cat = torch.cat(B_list, dim=1)
    return A_cat, B_cat


def svd_truncate_and_dispatch(
    A_global: torch.Tensor,
    B_global: torch.Tensor,
    target_ranks: List[int],
) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    """SVD 截断并分发到各客户端。

    Args:
        A_global: 拼接后的全局 A [sum(r_i), in_dim]
        B_global: 拼接后的全局 B [out_dim, sum(r_i)]
        target_ranks: 每个客户端目标秩

    Returns:
        [(A_new_i, B_new_i), ...] 截断后的矩阵对列表
    """
    d_in = A_global.shape[1]
    d_out = B_global.shape[0]

    W = B_global @ A_global
    U, S, Vh = torch.linalg.svd(W, full_matrices=False)

    results = []
    cum_rank = 0
    for r in target_ranks:
        if r >= len(S):
            r = len(S)
        A_new = Vh[:r, :].clone()
        B_new = (U[:, :r] * S[:r]).clone()
        results.append((A_new, B_new))
        cum_rank += r

    return results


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
