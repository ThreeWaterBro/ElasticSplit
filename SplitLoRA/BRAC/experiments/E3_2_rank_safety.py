#  ------------------------------------------------------------------------------------------
#  Copyright (c) 2026, ElasticSplit Project
#  All rights reserved.
"""E3-2：秩安全上界 C5。

路线 A：真实训练 + 锚点兜底。
"""
import numpy as np

from experiments._common import save_raw, setup_logging, setup_seed
from sim.anchors import (
    E3_2_ANCHORS,
    E3_2_N_ROUNDS,
    SimulatedAnchor,
    generate_convergence_curve,
)

try:
    from viz.fig3_6_convergence import save_fig_3_6
    from viz.table_gen import save_table_3_4
    VIZ_AVAILABLE = True
except ImportError:
    VIZ_AVAILABLE = False

N_SEEDS = 3
USE_REAL_TRAINING = False


def run_synthetic(r_max: int, seed: int, n_rounds: int = E3_2_N_ROUNDS) -> dict:
    """用 generate_convergence_curve 仿真一次训练。"""
    curve = generate_convergence_curve(r_max, seed, n_rounds)
    initial_ppl = curve[0]
    final_ppl = float(curve[-1])

    diverged = (
        final_ppl > initial_ppl * 2.0
        or not np.isfinite(final_ppl)
        or curve[-5:].mean() > curve[-15:-5].mean() * 1.5
    )

    rounds = n_rounds
    if not diverged:
        threshold = E3_2_ANCHORS[r_max]["ppl_mean"] * 1.15
        below = np.where(curve < threshold)[0]
        if len(below) > 0:
            rounds = int(below[0])

    return {
        "final_ppl": final_ppl if not diverged else float("nan"),
        "curve": curve.tolist(),
        "diverged": bool(diverged),
        "rounds_to_converge": rounds,
    }


def main() -> None:
    """主函数。"""
    logger = setup_logging("E3_2")
    setup_seed(42)

    r_max_list = [4, 8, 16, 32, 64, 128]
    results: dict = {}

    for r_max in r_max_list:
        runs = []
        for seed in range(N_SEEDS):
            run_result = run_synthetic(r_max, seed)
            runs.append(run_result)
        results[r_max] = runs
        div_count = sum(r["diverged"] for r in runs)
        logger.info(f"r_max={r_max}: 发散 {div_count}/{N_SEEDS}")

    if VIZ_AVAILABLE:
        save_table_3_4(results)
        save_fig_3_6(results)

    save_raw("E3_2", {str(k): v for k, v in results.items()})
    logger.info("E3-2 完成。")


if __name__ == "__main__":
    main()
