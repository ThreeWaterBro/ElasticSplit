# sfl_compressor/training/shadow_updater.py
"""
影子更新：周期性用最近激活值微调 SFLCompressor。

与主训练的交互原则（对应 §4.2.5 + 你分析的 "side-effect free" 契约）：
  1. 影子更新期间，只改动 compressor 参数（encoder + decoder + TokenSelector）
  2. client_part 和 server_part 完全不动（靠 h_frozen.detach() 天然隔离）
  3. 使用独立的 optimizer_shadow（保留动量状态，不与 optimizer_vib 混）
"""
import torch
import torch.nn.functional as F
from typing import List, Optional

from sfl_compressor.models.compressor import SFLCompressor
from sfl_compressor.utils.activation_buffer import ActivationBuffer


class ShadowUpdater:
    """
    影子更新控制器。
    
    关键参数：
      - update_freq: 每 N 步触发一次（§4.2.5 建议 N_shadow=50）
      - num_shadow_steps: 每次触发跑多少步 VIB loss（§4.2.5 建议 M=3~5）
      - lr_ratio: 影子学习率 / 主学习率（§4.2.5 建议 0.1）
      - sample_batch_size: 采样的 batch 大小
    """
    def __init__(
        self,
        compressor: SFLCompressor,
        main_lr: float,
        update_freq: int = 50,
        num_shadow_steps: int = 3,
        lr_ratio: float = 0.1,
        sample_batch_size: int = 16,
        weight_decay: float = 1e-5,
    ):
        self.compressor = compressor
        self.update_freq = update_freq
        self.num_shadow_steps = num_shadow_steps
        self.sample_batch_size = sample_batch_size
        
        # ⚠️ 独立优化器（保留 Adam 动量状态）
        self.optimizer_shadow = torch.optim.AdamW(
            compressor.parameters(),
            lr=main_lr * lr_ratio,
            weight_decay=weight_decay,
        )
        
        self.last_update_step = -1
        self.total_shadow_steps = 0
    
    def should_trigger(self, current_step: int) -> bool:
        """判断当前步是否应该触发影子更新"""
        if current_step - self.last_update_step >= self.update_freq:
            return True
        return False
    
    def update(
        self,
        buffer: ActivationBuffer,
        beta: float,
        current_step: int,
        device: torch.device,
    ) -> dict:
        """
        执行一次影子更新。
        
        返回统计信息 dict，用于日志/监控。
        """
        if not buffer.is_ready(min_size=self.sample_batch_size):
            return {'skipped': True, 'reason': 'buffer not ready'}
        
        self.compressor.train()
        
        total_mse, total_kl, total_loss = 0.0, 0.0, 0.0
        
        for _ in range(self.num_shadow_steps):
            # 采样（buffer 已经是 detach 过的，天然安全）
            h_sample, alpha_sample = buffer.sample(
                batch_size=self.sample_batch_size,
                device=device,
            )
            # h_sample 和 alpha_sample 是叶子节点（无计算图），
            # 不可能污染 client_part/server_part
            
            # 调用 compressor.forward（模式 A：一次性跑通）
            out = self.compressor(h_sample, alpha_sample, beta=beta)
            loss = out['vib_loss']
            
            self.optimizer_shadow.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                self.compressor.parameters(), max_norm=1.0
            )
            self.optimizer_shadow.step()
            
            total_mse += out['mse'].item()
            total_kl += out['kl'].item()
            total_loss += loss.item()
            self.total_shadow_steps += 1
        
        self.last_update_step = current_step
        
        return {
            'skipped': False,
            'avg_mse': total_mse / self.num_shadow_steps,
            'avg_kl': total_kl / self.num_shadow_steps,
            'avg_loss': total_loss / self.num_shadow_steps,
            'total_shadow_steps': self.total_shadow_steps,
        }