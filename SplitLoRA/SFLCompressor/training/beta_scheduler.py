# sfl_compressor/training/beta_scheduler.py
"""
β-Adaptive 调度器。

按论文 §4.2.3 的设计：
  - 带宽感知的分档（低带宽 → 高 β → 高压缩；高带宽 → 低 β → 保真优先）
  - 训练阶段感知的衰减（后期 β 自动趋保守，避免压缩噪声干扰收敛）
"""
from dataclasses import dataclass
from typing import Optional


@dataclass
class BetaScheduleConfig:
    beta_low:  float = 0.01    # 高带宽/低压缩
    beta_mid:  float = 0.1     # 中等
    beta_high: float = 0.5     # 低带宽/高压缩
    
    bw_low_threshold:  float = 200.0  # Mbps, < 此值 → beta_high
    bw_high_threshold: float = 500.0  # Mbps, > 此值 → beta_low
    
    # 训练阶段衰减（可选）
    use_stage_decay: bool = True
    decay_start_ratio: float = 0.6    # 训练进度超过此比例开始衰减
    decay_factor: float = 0.5          # 衰减到 decay_factor × current_beta


class BetaAdaptive:
    """
    β-Adaptive 调度器。
    
    使用方法：
        scheduler = BetaAdaptive(cfg, total_steps=5000)
        beta = scheduler.get_beta(current_step, bandwidth_mbps)
    """
    def __init__(
        self,
        cfg: BetaScheduleConfig,
        total_steps: int,
    ):
        self.cfg = cfg
        self.total_steps = total_steps
    
    def get_beta(
        self, 
        current_step: int, 
        bandwidth_mbps: float,
    ) -> float:
        # Step 1: 基于带宽选基础 β
        if bandwidth_mbps < self.cfg.bw_low_threshold:
            beta_base = self.cfg.beta_high
        elif bandwidth_mbps >= self.cfg.bw_high_threshold:
            beta_base = self.cfg.beta_low
        else:
            beta_base = self.cfg.beta_mid
        
        # Step 2: 训练阶段衰减
        if self.cfg.use_stage_decay:
            progress = current_step / max(self.total_steps, 1)
            if progress > self.cfg.decay_start_ratio:
                # 线性衰减：progress = decay_start → factor=1, progress=1 → factor=decay_factor
                rel_progress = (progress - self.cfg.decay_start_ratio) / \
                               (1.0 - self.cfg.decay_start_ratio)
                rel_progress = min(rel_progress, 1.0)
                decay = 1.0 - rel_progress * (1.0 - self.cfg.decay_factor)
                beta_base = beta_base * decay
        
        return beta_base


class BandwidthSimulator:
    """
    带宽模拟器。

    真实部署中 bandwidth 来自网络测量；实验中用此模拟。
    支持三种模式：
      - constant: 恒定带宽
      - uniform: [low, high] 均匀随机波动（对齐 PHASE 1 的 300~600 Mbps 默认）
      - scripted: 按预定轨迹变化（用于 E4-4 的固定场景对比）
    """
    def __init__(
        self,
        mode: str = "uniform",
        low: float = 300.0,
        high: float = 600.0,
        constant: float = 500.0,
        seed: int = 42,
        # scripted 模式专用参数
        script: list = None,
        script_repeat: bool = True,
    ):
        import random
        self.rng = random.Random(seed)
        self.mode = mode
        self.low = low
        self.high = high
        self.constant = constant
        # scripted 模式
        self.script = script or [300.0]  # 默认单点
        self.script_repeat = script_repeat
        self._script_idx = 0

    def sample(self) -> float:
        if self.mode == "constant":
            return self.constant
        elif self.mode == "uniform":
            return self.rng.uniform(self.low, self.high)
        elif self.mode == "scripted":
            if self._script_idx >= len(self.script):
                if self.script_repeat:
                    self._script_idx = 0
                else:
                    return self.script[-1]  # 返回最后一个值
            value = self.script[self._script_idx]
            self._script_idx += 1
            return value
        else:
            raise NotImplementedError(f"mode={self.mode}")