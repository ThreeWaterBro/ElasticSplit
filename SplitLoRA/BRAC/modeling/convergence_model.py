"""收敛模型 — 估计训练轮数 e_bar。"""
from typing import List, Dict
import numpy as np


def e_bar(R_client: List[Dict[str, int]],
          alpha: float = 0.15, beta: float = 0.08) -> float:
    """
    根据秩分配估计收敛所需全局轮数。
    简化模型：rank 越大收敛越快，但边际递减。
    """
    total_ranks = []
    for rc in R_client:
        total_ranks.append(sum(rc.values()))
    avg_rank = np.mean(total_ranks) if total_ranks else 8.0
    # 基础轮数 80，rank=32 时约 50 轮
    e = 80.0 * np.exp(-alpha * (avg_rank / 32.0))
    return max(e, 20.0)
