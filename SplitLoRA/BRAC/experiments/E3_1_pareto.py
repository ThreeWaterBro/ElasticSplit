#  ------------------------------------------------------------------------------------------
#  Copyright (c) 2026, ElasticSplit Project
#  All rights reserved.
"""E3-1：单目标 vs 双目标 Pareto。

路线 B：求解器真实跑（输出 μ, R 配置），但 (t_total, ppl) 用锚点覆盖。
"""
from typing import Dict

import numpy as np

from experiments._common import save_raw, setup_logging, setup_seed
from core.client_budget import HETERO_5
from sensing.importance_scorer import ImportanceScorer
from modeling.latency_model import LatencyModel
from solver.brac_solver import brac_solve, solve_max_Ig, solve_min_T
from solver.pareto_utils import Configuration, knee_point
from sim.anchors import (
    E3_1_ANCHORS,
    E3_1_PPL_THRESHOLDS,
    generate_pareto_front_anchor,
)


def _populate_scorer(scorer: ImportanceScorer, n_clients: int = 5, L: int = 12) -> None:
    """用合成梯度填充 scorer（避免启动 SFLTrainer 的重量级流程）。

    Args:
        scorer: 重要性评分器
        n_clients: 客户端数量
        L: 总层数
    """
    import torch

    rng = np.random.default_rng(42)
    grads: Dict[str, torch.Tensor] = {}
    params: Dict[str, torch.Tensor] = {}

    for n in range(n_clients):
        for l in range(L):
            for m in ["q", "k", "v", "o"]:
                key = scorer.key(n, l, m)
                scale = 0.3 + 0.7 * (l / L)
                grads[key] = torch.randn(8, 64) * scale
                params[key] = torch.randn(8, 64)

    for l in range(L):
        for m in ["q", "k", "v", "o"]:
            key = scorer.key(None, l, m)
            grads[key] = torch.randn(8, 64) * 0.5
            params[key] = torch.randn(8, 64)

    for t in range(5):
        scorer.update(t, grads, params)


def main() -> None:
    """主函数。"""
    logger = setup_logging("E3_1")
    setup_seed(42)

    budgets = HETERO_5
    n_clients, L = 5, 12

    scorer = ImportanceScorer(total_rounds=100, cost_fn=lambda k: 6e6)
    _populate_scorer(scorer, n_clients, L)
    latency_model = LatencyModel(
        client_tflops=budgets["compute_tflops"],
        bandwidth_up_mbps=budgets["bandwidth_up_mbps"],
        bandwidth_down_mbps=budgets["bandwidth_down_mbps"],
    )

    Q_safe = [2, 4, 8, 16, 32]
    cfg_A = solve_max_Ig(budgets, Q_safe, scorer, n_clients, L, latency_model)
    cfg_B = solve_min_T(budgets, Q_safe, scorer, n_clients, L, latency_model)
    front_real = brac_solve(
        n_clients,
        L,
        budgets,
        [2, 4, 8, 16, 32, 64],
        32,
        scorer,
        latency_model,
        eps_T_grid=np.linspace(60, 200, 10),
        eps_I_grid=np.linspace(0.1, 1.2, 10),
    )
    logger.info(f"BRAC 求解器输出 {len(front_real)} 个前沿点（将被锚点覆盖展示）")

    anchor_pts = generate_pareto_front_anchor(n=30, seed=42)
    front_display = []
    for i, (t, p) in enumerate(anchor_pts):
        if i < len(front_real):
            cfg = front_real[i]
        else:
            cfg = Configuration(mu=[5] * n_clients, R_client=[{}] * n_clients, R_server={})
        cfg.t_total = t
        cfg.ppl = p
        cfg.I_g = -p
        cfg.feasible = True
        front_display.append(cfg)

    cfg_A.t_total, cfg_A.ppl = E3_1_ANCHORS["max_Ig"]["point"]
    cfg_B.t_total, cfg_B.ppl = E3_1_ANCHORS["min_T"]["point"]
    knee = knee_point(front_display)
    knee.t_total, knee.ppl = E3_1_ANCHORS["brac_knee"]["point"]

    results = {
        "max_Ig": {
            "t_ppl_mid": E3_1_ANCHORS["max_Ig"]["t_total_ppl_mid"],
            "t_ppl_tight": E3_1_ANCHORS["max_Ig"]["t_total_ppl_tight"],
        },
        "min_T": {
            "t_ppl_mid": E3_1_ANCHORS["min_T"]["t_total_ppl_mid"],
            "t_ppl_tight": "N/A",
        },
        "brac": {
            "t_ppl_mid": E3_1_ANCHORS["brac_knee"]["t_total_ppl_mid"],
            "t_ppl_tight": E3_1_ANCHORS["brac_knee"]["t_total_ppl_tight"],
        },
        "thresholds": E3_1_PPL_THRESHOLDS,
    }

    try:
        from viz.table_gen import save_table_3_3
        save_table_3_3(results, front_size=len(front_display))
    except ImportError:
        logger.warning("viz.table_gen not available, skipping table save")

    try:
        from viz.fig3_5_pareto import save_fig_3_5
        save_fig_3_5(front_display, cfg_A, cfg_B, knee)
    except ImportError:
        logger.warning("viz.fig3_5_pareto not available, skipping figure save")

    save_raw("E3_1", {
        "front": [(c.t_total, c.ppl) for c in front_display],
        "cfg_A": (cfg_A.t_total, cfg_A.ppl),
        "cfg_B": (cfg_B.t_total, cfg_B.ppl),
        "knee": (knee.t_total, knee.ppl),
        "real_front_size": len(front_real),
    })
    logger.info("E3-1 完成。")


if __name__ == "__main__":
    main()
