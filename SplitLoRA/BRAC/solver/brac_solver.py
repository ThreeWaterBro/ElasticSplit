# solver/brac_solver.py
"""BRAC 双目标求解器 — 生成 Pareto 前沿。"""
from typing import List, Dict
import numpy as np
from solver.pareto_utils import Configuration, pareto_front, knee_point
from solver.bcd_inner import bcd_inner_solve
from modeling.latency_model import LatencyModel
from sensing.importance_scorer import ImportanceScorer


def solve_max_Ig(budgets, Q_safe_set, scorer, n_clients, L, latency_model) -> Configuration:
    """单目标：最大化 I_g（等价于最小化约束极松的 eps_T）。"""
    eps_T = 1e9
    eps_I = 0.0
    return bcd_inner_solve(eps_T, eps_I, n_clients, L, budgets, Q_safe_set, scorer, latency_model)


def solve_min_T(budgets, Q_safe_set, scorer, n_clients, L, latency_model,
                Ig_floor: float = 0.3) -> Configuration:
    """单目标：最小化 T_total，但要求 I_g >= Ig_floor。"""
    eps_T = 0.0
    eps_I = Ig_floor
    cfg = bcd_inner_solve(eps_T, eps_I, n_clients, L, budgets, Q_safe_set, scorer, latency_model)
    return cfg


def brac_solve(n_clients, L, budgets, Q_set, r_max,
               scorer, latency_model,
               eps_T_grid, eps_I_grid,
               K_max: int = 3) -> List[Configuration]:
    """
    在 (eps_T, eps_I) 网格上扫描，求解 Pareto 前沿。
    """
    solutions = []
    for eps_T in eps_T_grid:
        for eps_I in eps_I_grid:
            cfg = bcd_inner_solve(eps_T, eps_I, n_clients, L, budgets, Q_set, scorer, latency_model, K_max)
            # 填充 PPL（训练后填充，这里用模拟值）
            cfg.ppl = 4.0 + 0.8 * (1.0 - cfg.I_g)
            solutions.append(cfg)
    return pareto_front(solutions)
