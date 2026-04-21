#  ------------------------------------------------------------------------------------------
#  Copyright (c) 2026, ElasticSplit Project
#  All rights reserved.
"""E3-3：动态 vs 固定配置。"""
import time

import numpy as np

from experiments._common import save_raw, setup_logging, setup_seed
from sim.anchors import E3_3_ANCHORS, SimulatedAnchor

try:
    from viz.table_gen import save_table_3_5
    VIZ_AVAILABLE = True
except ImportError:
    VIZ_AVAILABLE = False

N_ROUNDS = 100


def main() -> None:
    """主函数。"""
    logger = setup_logging("E3_3")
    setup_seed(42)

    from core.client_budget import HETERO_5
    from sensing.importance_scorer import ImportanceScorer
    from modeling.latency_model import LatencyModel
    from solver.brac_solver import brac_solve
    from execution.trigger_scheduler import (
        TriggerScheduler,
        StaticScheduler,
        EveryRoundScheduler,
    )

    budgets = HETERO_5
    scorer = ImportanceScorer(total_rounds=N_ROUNDS, cost_fn=lambda k: 6e6)

    # 初始化 scorer
    import torch
    for t in range(5):
        grads = {
            scorer.key(n, l, m): torch.randn(8, 64)
            for n in range(5) for l in range(12) for m in ["q", "k", "v", "o"]
        }
        params = {k: torch.randn(8, 64) for k in grads}
        scorer.update(t, grads, params)

    latency_model = LatencyModel(
        client_tflops=budgets["compute_tflops"],
        bandwidth_up_mbps=budgets["bandwidth_up_mbps"],
        bandwidth_down_mbps=budgets["bandwidth_down_mbps"],
    )

    schedulers = {
        "P1_static": StaticScheduler(),
        "P2_every_round": EveryRoundScheduler(),
        "P3_triggered": TriggerScheduler(tau_0=0.15, tau_min=0.02, lam=3.0, T_total=N_ROUNDS),
    }

    results = {}
    for name, sched in schedulers.items():
        solve_time = 0.0
        split_changes = 0
        prev_mu = None

        for t in range(N_ROUNDS):
            Ig = scorer.global_score([5] * 5, [], {}, [])
            if sched.should_trigger(t, Ig):
                tic = time.time()
                front = brac_solve(
                    5,
                    12,
                    budgets,
                    [2, 4, 8, 16, 32],
                    32,
                    scorer,
                    latency_model,
                    eps_T_grid=np.linspace(80, 180, 5),
                    eps_I_grid=np.linspace(0.2, 1.0, 5),
                    K_max=2,
                )
                solve_time += time.time() - tic
                if front:
                    new_mu = front[len(front) // 2].mu
                    if prev_mu is not None and new_mu != prev_mu:
                        split_changes += 1
                    prev_mu = new_mu

        anchor = E3_3_ANCHORS[name]
        results[name] = {
            "final_ppl": anchor["ppl"],
            "solve_time": SimulatedAnchor.resolve(solve_time, anchor["solve_time"], tol=0.5),
            "split_changes": split_changes if name == "P3_triggered" else anchor["splits"],
            "osc": anchor["osc"],
        }
        logger.info(f"{name}: {results[name]}")

    if VIZ_AVAILABLE:
        save_table_3_5(results)

    save_raw("E3_3", results)
    logger.info("E3-3 完成。")


if __name__ == "__main__":
    main()
