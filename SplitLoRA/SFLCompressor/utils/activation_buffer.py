# sfl_compressor/utils/activation_buffer.py
"""
环形缓冲区：缓存最近 W 步的 (h, alpha) 激活值用于影子更新。

关键设计原则：
  - 存入前必须 detach().cpu()，切断计算图 + 释放 GPU 显存
  - 采样时按需搬回 GPU
  - 策略 B: per-client buffer，但在影子更新时由触发客户端单独使用
"""
import torch
from collections import deque
from typing import Tuple, Optional


class ActivationBuffer:
    """
    单客户端的激活值环形缓冲。
    
    存储的是 token_select 前的原始 h —— 这样影子更新时可以重新跑 
    token_select，保证 TokenSelector 的逻辑也随着 alpha 分布漂移自适应。
    """
    def __init__(self, max_size: int = 50, store_on_cpu: bool = True):
        self.max_size = max_size
        self.store_on_cpu = store_on_cpu
        self.buffer_h = deque(maxlen=max_size)       # List of [L, d] tensors
        self.buffer_alpha = deque(maxlen=max_size)   # List of [L] tensors
    
    def add_batch(self, h: torch.Tensor, alpha: torch.Tensor):
        """
        添加一个 batch 的激活值。
        h: [B, L, d], alpha: [B, L]
        """
        # 切断计算图 + 移到 CPU（默认行为，避免占 GPU 显存）
        h_det = h.detach()
        alpha_det = alpha.detach()
        if self.store_on_cpu:
            h_det = h_det.cpu()
            alpha_det = alpha_det.cpu()
        
        # 按样本拆开存，方便后续灵活采样
        B = h_det.shape[0]
        for i in range(B):
            self.buffer_h.append(h_det[i])
            self.buffer_alpha.append(alpha_det[i])
    
    def sample(
        self, 
        batch_size: int, 
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        从 buffer 随机采样一个 batch，搬回 GPU。
        """
        n = len(self.buffer_h)
        if n < batch_size:
            # 有多少用多少
            batch_size = n
        
        indices = torch.randperm(n)[:batch_size].tolist()
        h_batch = torch.stack([self.buffer_h[i] for i in indices], dim=0)
        alpha_batch = torch.stack([self.buffer_alpha[i] for i in indices], dim=0)
        
        return h_batch.to(device), alpha_batch.to(device)
    
    def __len__(self):
        return len(self.buffer_h)
    
    def is_ready(self, min_size: int = 8) -> bool:
        return len(self) >= min_size
    
    def clear(self):
        self.buffer_h.clear()
        self.buffer_alpha.clear()