"""零填充 FedAvg 聚合 (G1)。"""
import torch
from typing import List, Tuple


def zeropad_fedavg(A_list: List[torch.Tensor],
                   B_list: List[torch.Tensor],
                   max_rank: int,
                   weights: List[float]) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    将各客户端 LoRA 矩阵零填充到统一维度后做加权平均。
    """
    if not A_list or not B_list:
        raise ValueError("Empty list")
    device = A_list[0].device
    in_dim = A_list[0].shape[1]
    out_dim = B_list[0].shape[0]

    A_sum = torch.zeros(max_rank, in_dim, device=device)
    B_sum = torch.zeros(out_dim, max_rank, device=device)

    for A_n, B_n, w in zip(A_list, B_list, weights):
        A_pad = torch.zeros(max_rank, in_dim, device=device)
        B_pad = torch.zeros(out_dim, max_rank, device=device)
        r = A_n.shape[0]
        A_pad[:r, :] = A_n
        B_pad[:, :r] = B_n
        A_sum += w * A_pad
        B_sum += w * B_pad

    return A_sum, B_sum
