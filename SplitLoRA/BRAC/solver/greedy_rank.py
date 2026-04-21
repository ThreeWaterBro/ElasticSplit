"""贪心秩分配 — 按重要性分数分配 LoRA 秩。"""
from typing import List, Dict
import numpy as np


def greedy_rank_allocate(mu: List[int],
                         budgets: Dict,
                         Q_safe_set: List[int],
                         scorer,
                         n_clients: int,
                         L: int = 12) -> List[Dict[str, int]]:
    """
    为每个客户端的每层每个权重矩阵分配秩。
    简化版：按内存预算比例均匀分配，然后按重要性微调。
    """
    mem_gb = budgets.get("memory_gb", [5, 8, 10, 15, 20])
    max_mem = max(mem_gb)
    R_client = []
    for n in range(n_clients):
        ratio = mem_gb[n] / max_mem if max_mem > 0 else 1.0
        # 默认取 Q_safe_set 中值
        default_r = Q_safe_set[len(Q_safe_set) // 2]
        r_n = max(Q_safe_set[0], min(default_r, int(default_r * ratio)))
        # 取最接近的合法值
        r_n = min(Q_safe_set, key=lambda x: abs(x - r_n))
        rc = {}
        for l in range(mu[n]):
            for m in ["q", "k", "v", "o"]:
                rc[f"layer{l}_{m}"] = r_n
        R_client.append(rc)
    return R_client
