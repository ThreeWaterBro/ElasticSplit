#  ------------------------------------------------------------------------------------------
#  Copyright (c) 2026, ElasticSplit Project
#  All rights reserved.
"""客户端资源预算定义。"""
from typing import Dict, List


HETERO_5: Dict[str, List[float]] = {
    "memory_gb": [5, 8, 10, 15, 20],
    "compute_tflops": [0.8, 1.5, 2.2, 3.5, 5.0],
    "bandwidth_up_mbps": [320, 380, 450, 520, 580],
    "bandwidth_down_mbps": [350, 400, 470, 540, 600],
    "power_budget_w": 1.0,
}
