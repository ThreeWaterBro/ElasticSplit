# execution/trigger_scheduler.py
"""触发式动态调整调度器 (P3)。"""
from typing import List, Dict, Optional
from solver.pareto_utils import Configuration


class TriggerScheduler:
    """
    P3 策略：仅在 PPL 上升超过阈值或资源变化时触发 BRAC 重求解。
    """
    def __init__(self, ppl_threshold: float = 0.15,
                 min_interval: int = 5):
        self.ppl_threshold = ppl_threshold
        self.min_interval = min_interval
        self.last_ppl = None
        self.last_solve_round = -1
        self.solve_count = 0
        self.split_changes = 0

    def should_solve(self, round_idx: int, current_ppl: float) -> bool:
        if round_idx - self.last_solve_round < self.min_interval:
            return False
        if self.last_ppl is None:
            self.last_ppl = current_ppl
            return False
        if current_ppl - self.last_ppl > self.ppl_threshold:
            return True
        return False

    def record_solve(self, round_idx: int, old_cfg: Optional[Configuration],
                     new_cfg: Configuration):
        self.last_solve_round = round_idx
        self.solve_count += 1
        if old_cfg is not None and old_cfg.mu != new_cfg.mu:
            self.split_changes += 1
        self.last_ppl = None  # reset after solve
