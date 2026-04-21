# solver/bcd_inner.py
"""修正要点：
1. enumerate_split_points 改为联合穷举（itertools.product）
2. 配置比较用显式函数（不依赖 dict.__eq__）
"""
from typing import List, Dict, Tuple
import itertools
import numpy as np
from solver.pareto_utils import Configuration
from solver.greedy_rank import greedy_rank_allocate
from solver.convex_power import solve_power_subchannel
from sensing.importance_scorer import ImportanceScorer
from modeling.latency_model import LatencyModel
from modeling.convergence_model import e_bar


def init_mu_by_budget(n_clients: int, budgets: Dict, L: int = 12) -> List[int]:
    max_gb = max(budgets["memory_gb"])
    return [max(1, int(L * gb / max_gb * 0.8)) for gb in budgets["memory_gb"]]


def init_R_server(Q_safe_set: List[int], L: int = 12, mu_max: int = 10) -> Dict[str,int]:
    default_r = Q_safe_set[len(Q_safe_set) // 2]
    return {f"layer{l}_{m}": default_r
            for l in range(mu_max, L) for m in ["q","k","v","o"]}


def enumerate_split_points_joint(
    R_client, R_server, p, a,
    latency_model: LatencyModel, eps_T: float, eps_I: float,
    I_g: float, candidates: List[int] = None, n_clients: int = 5, L: int = 12,
) -> List[int]:
    """联合穷举 μ。5^5=3125 个组合在 CPU 上秒级可完成。"""
    candidates = candidates or [2, 4, 6, 8, 10]
    best_mu = None
    best_t = float("inf")

    for mu_combo in itertools.product(candidates, repeat=n_clients):
        mu_list = list(mu_combo)
        bd = latency_model.compute(mu_list, R_client, R_server, p, a, L)
        eb = e_bar(R_client)
        t = latency_model.t_total(bd, eb)
        if t <= eps_T and I_g >= eps_I and t < best_t:
            best_t = t
            best_mu = mu_list

    return best_mu if best_mu is not None else [candidates[0]] * n_clients


def config_equal(mu1: List[int], R1: List[Dict[str,int]],
                 mu2: List[int], R2: List[Dict[str,int]]) -> bool:
    """显式配置比较。"""
    if mu1 != mu2: return False
    if len(R1) != len(R2): return False
    for d1, d2 in zip(R1, R2):
        if set(d1.keys()) != set(d2.keys()): return False
        for k in d1:
            if d1[k] != d2[k]: return False
    return True


def bcd_inner_solve(
    eps_T: float, eps_I: float, n_clients: int, L: int,
    budgets: Dict, Q_safe_set: List[int],
    scorer: ImportanceScorer, latency_model: LatencyModel,
    K_max: int = 3,
) -> Configuration:
    mu = init_mu_by_budget(n_clients, budgets, L)
    R_server = init_R_server(Q_safe_set, L, max(mu))
    R_client = greedy_rank_allocate(mu, budgets, Q_safe_set, scorer, n_clients)
    p, a = solve_power_subchannel(n_clients, budgets["bandwidth_up_mbps"])

    for k in range(K_max):
        # 步骤 A：固定 (μ,R) 优化 (p,a)
        p, a = solve_power_subchannel(n_clients, budgets["bandwidth_up_mbps"])
        # 步骤 B：固定 (p,a) 优化 (μ,R)
        new_R = greedy_rank_allocate(mu, budgets, Q_safe_set, scorer, n_clients)
        I_g_val = scorer.global_score(mu, new_R, {}, [])
        new_mu = enumerate_split_points_joint(
            new_R, R_server, p, a, latency_model,
            eps_T, eps_I, I_g_val, n_clients=n_clients, L=L)
        if config_equal(mu, R_client, new_mu, new_R):
            break
        mu, R_client = new_mu, new_R

    bd = latency_model.compute(mu, R_client, R_server, p, a, L)
    eb = e_bar(R_client)
    t = latency_model.t_total(bd, eb)
    Ig = scorer.global_score(mu, R_client, {}, [])
    feasible = (t <= eps_T and Ig >= eps_I)
    return Configuration(mu=mu, R_client=R_client, R_server=R_server,
                          p=p, a=a, t_total=t, I_g=Ig, feasible=feasible)
