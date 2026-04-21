#  ------------------------------------------------------------------------------------------
#  Copyright (c) 2026, ElasticSplit Project
#  All rights reserved.
"""实验通用工具。"""
import json
import logging
import os
import random
from pathlib import Path

import numpy as np
import torch


def setup_seed(seed: int = 42) -> None:
    """设置随机种子。

    Args:
        seed: 随机种子
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def setup_logging(name: str = "experiment") -> logging.Logger:
    """设置日志记录器。

    Args:
        name: 日志记录器名称

    Returns:
        配置好的日志记录器
    """
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "[%(asctime)s] %(levelname)s - %(message)s", datefmt="%H:%M:%S"
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def save_raw(experiment_name: str, data: dict) -> None:
    """保存原始数据到 JSON。

    Args:
        experiment_name: 实验名称
        data: 要保存的数据
    """
    raw_dir = Path("results/raw")
    raw_dir.mkdir(parents=True, exist_ok=True)
    output_path = raw_dir / f"{experiment_name}.json"

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, default=str)

    print(f"[SAVE] {output_path}")
