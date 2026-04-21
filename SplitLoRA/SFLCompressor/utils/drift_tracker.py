# sfl_compressor/utils/drift_tracker.py
"""
激活值漂移追踪器。

用于 E4-5（影子更新必要性实验），追踪训练过程中激活值分布的漂移。

关键设计：
  - 保存 M1 阶段采集的激活值统计（mean/std）作为 baseline
  - 每 N 步计算当前激活值的 moment drift
  - 支持两种漂移度量：简单 moment 差异 和 Wasserstein-1 距离近似
"""
import torch
from typing import Dict, Optional


class DriftTracker:
    """
    激活值分布漂移追踪器。

    用于 E4-5 验证影子更新的必要性。
    如果漂移严重（末期 NMSE > 2× 初期），则影子更新有价值。

    Args:
        baseline_stats: 从 M1 采集阶段得到的 baseline 统计量
        method: 漂移度量方法，"moment" 或 "wasserstein"
    """

    def __init__(
        self,
        baseline_stats: Optional[Dict[str, float]] = None,
        method: str = "moment",
    ):
        self.method = method
        self.baseline_mean = baseline_stats.get("mean", 0.0) if baseline_stats else 0.0
        self.baseline_std = baseline_stats.get("std", 1.0) if baseline_stats else 1.0
        self.baseline_var = self.baseline_std ** 2

        # 记录漂移历史
        self.drift_history: list[Dict[str, float]] = []
        self.step_count = 0

    def update_baseline(self, h: torch.Tensor) -> None:
        """
        用新的激活值更新 baseline（用于在线更新场景）。

        Args:
            h: 激活值张量 [B, L, d] 或 [L, d]
        """
        if h.dim() == 3:
            h = h.reshape(-1, h.shape[-1])
        self.baseline_mean = h.mean().item()
        self.baseline_std = h.std().item()
        self.baseline_var = h.var().item()

    def compute_drift(self, h_current: torch.Tensor) -> Dict[str, float]:
        """
        计算当前激活值与 baseline 的漂移。

        Args:
            h_current: 当前激活值张量

        Returns:
            包含漂移度量的字典
        """
        if h_current.dim() == 3:
            h_current = h_current.reshape(-1, h_current.shape[-1])

        cur_mean = h_current.mean().item()
        cur_std = h_current.std().item()
        cur_var = h_current.var().item()

        if self.method == "moment":
            # 简单 moment 差异
            mean_drift = abs(cur_mean - self.baseline_mean) / (abs(self.baseline_std) + 1e-8)
            std_drift = abs(cur_std - self.baseline_std) / (abs(self.baseline_std) + 1e-8)
            drift = mean_drift + std_drift
        elif self.method == "wasserstein":
            # Wasserstein-1 距离近似（假设高斯分布）
            # W1(N(m1,s1), N(m2,s2)) ≈ |m1-m2| + |s1 - s2|
            drift = abs(cur_mean - self.baseline_mean) + abs(cur_std - self.baseline_std)
        else:
            raise ValueError(f"Unknown method: {self.method}")

        record = {
            "step": self.step_count,
            "drift": drift,
            "mean_drift": abs(cur_mean - self.baseline_mean),
            "std_drift": abs(cur_std - self.baseline_std),
            "cur_mean": cur_mean,
            "cur_std": cur_std,
            "baseline_mean": self.baseline_mean,
            "baseline_std": self.baseline_std,
        }

        self.drift_history.append(record)
        self.step_count += h_current.shape[0]  # 按样本数递增

        return record

    def compute_nmse_ratio(self, early_nmse: float, late_nmse: float) -> float:
        """
        计算 NMSE 末期/初期比值。

        Args:
            early_nmse: 训练初期（10%）的 NMSE 均值
            late_nmse: 训练末期（90%）的 NMSE 均值

        Returns:
            比值（>1 表示漂移严重）
        """
        if early_nmse <= 0:
            return float('inf')
        return late_nmse / early_nmse

    def get_drift_trend(self) -> Dict[str, float]:
        """
        获取漂移趋势摘要。

        Returns:
            漂移趋势统计
        """
        if not self.drift_history:
            return {}

        drifts = [r["drift"] for r in self.drift_history]
        return {
            "mean_drift": sum(drifts) / len(drifts),
            "max_drift": max(drifts),
            "min_drift": min(drifts),
            "final_drift": drifts[-1],
            "total_drift_growth": drifts[-1] - drifts[0] if len(drifts) > 1 else 0.0,
        }

    @staticmethod
    def from_activation_dataset(activation_path: str) -> "DriftTracker":
        """
        从 M1 采集的激活值数据集创建 baseline。

        Args:
            activation_path: M1 采集的 .pt 文件路径

        Returns:
            已初始化 baseline 的 DriftTracker
        """
        import os
        if not os.path.exists(activation_path):
            print(f"[Warning] Activation file not found: {activation_path}, creating empty tracker")
            return DriftTracker()

        data = torch.load(activation_path, map_location="cpu")
        if isinstance(data, dict) and "activations" in data:
            h = data["activations"]
        elif isinstance(data, torch.Tensor):
            h = data
        else:
            print(f"[Warning] Unknown activation format, creating empty tracker")
            return DriftTracker()

        if h.dim() == 3:
            h = h.reshape(-1, h.shape[-1])

        return DriftTracker(
            baseline_stats={
                "mean": h.mean().item(),
                "std": h.std().item(),
            }
        )
