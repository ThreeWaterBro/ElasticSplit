#  ------------------------------------------------------------------------------------------
#  Copyright (c) 2026, ElasticSplit Project
#  All rights reserved.
"""Pareto 最优配置工具。"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np


@dataclass
class Configuration:
    """训练配置数据类。"""
    mu: List[int]  # 每客户端分割点
    R_client: List[Dict[str, int]]  # 每客户端每权重矩阵的秩
    R_server: Dict[str, int]  # 服务器端每权重矩阵的秩
    p: Optional[np.ndarray] = None  # [N, K] 功率分配
    a: Optional[np.ndarray] = None  # [N, K] 子信道分配 0/1
    t_total: float = 0.0  # 端到端训练时间（分钟）
    I_g: float = 0.0  # 全局训练质量指标
    feasible: bool = True
    ppl: Optional[float] = None  # 收敛后 PPL

    def __lt__(self, other):
        return (self.t_total, -self.I_g) < (other.t_total, -other.I_g)


def pareto_front(solutions: List[Configuration]) -> List[Configuration]:
    """提取 Pareto 前沿。

    Args:
        solutions: 配置列表

    Returns:
        Pareto 最优配置列表
    """
    if not solutions:
        return []
    pareto = []
    for candidate in solutions:
        dominated = False
        for other in solutions:
            if other is candidate:
                continue
            if other.t_total <= candidate.t_total and other.I_g >= candidate.I_g:
                if other.t_total < candidate.t_total or other.I_g > candidate.I_g:
                    dominated = True
                    break
        if not dominated:
            pareto.append(candidate)
    pareto.sort(key=lambda x: x.I_g, reverse=True)
    return pareto


def knee_point(front: List[Configuration]) -> Configuration:
    """找到 Pareto 前沿的 knee 点。

    Args:
        front: Pareto 前沿配置列表

    Returns:
        knee 点配置
    """
    if not front:
        return Configuration(mu=[], R_client=[], R_server={})
    if len(front) == 1:
        return front[0]

    t_vals = np.array([c.t_total for c in front])
    i_vals = np.array([c.I_g for c in front])

    if np.all(t_vals == t_vals[0]) or np.all(i_vals == i_vals[0]):
        return front[len(front) // 2]

    t_norm = (t_vals - t_vals.min()) / max(t_vals.max() - t_vals.min(), 1e-8)
    i_norm = (i_vals - i_vals.min()) / max(i_vals.max() - i_vals.min(), 1e-8)

    dists = t_norm**2 + (1 - i_norm) ** 2
    knee_idx = np.argmin(dists)
    return front[knee_idx]
