"""Calibration constants for latency modeling."""
from dataclasses import dataclass


@dataclass
class CalibrationConstants:
    """重量档假设下的标定常量。"""
    # 计算
    per_layer_flops: float = 1.8e9          # 1.8 GFLOPs per GPT-2 layer
    lora_flops_per_rank: float = 6e6        # 6 MFLOPs per rank
    server_tflops: float = 40.0             # 40 TFLOPs server

    # 通信
    activation_bytes_per_layer: float = 8e6  # 8 MB (fp16, batch=8, seq=512)
    lora_adapter_bytes_per_rank: float = 4e3  # ~4 KB per rank (simplified)

    # 训练
    local_steps_per_round: int = 50
    rounds: int = 80


CALIBRATION = CalibrationConstants()
