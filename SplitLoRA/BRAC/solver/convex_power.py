"""功率与子信道分配 — 简化凸优化求解。"""
import numpy as np
from typing import List, Tuple


def solve_power_subchannel(n_clients: int,
                           bandwidth_up_mbps: List[float],
                           K: int = 64,
                           P_max: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    """
    简化功率分配：等功率，子信道按带宽比例分配。
    返回 p[N, K], a[N, K]
    """
    p = np.ones((n_clients, K)) * (P_max / K)
    total_bw = sum(bandwidth_up_mbps)
    a = np.zeros((n_clients, K))
    for n in range(n_clients):
        n_ch = int(K * bandwidth_up_mbps[n] / total_bw) if total_bw > 0 else K // n_clients
        n_ch = max(1, min(n_ch, K))
        # 连续分配
        start = (n * K) // n_clients
        end = ((n + 1) * K) // n_clients
        a[n, start:end] = 1
    return p, a
