# sfl_compressor/training/sfl_integration.py
import torch
import torch.nn as nn
from typing import List

from sfl_compressor.models.compressor import SFLCompressor
from sfl_compressor.training.beta_scheduler import BetaAdaptive, BandwidthSimulator
from sfl_compressor.training.shadow_updater import ShadowUpdater
from sfl_compressor.utils.activation_buffer import ActivationBuffer


def apply_ste(h: torch.Tensor, h_tilde: torch.Tensor) -> torch.Tensor:
    """Straight-Through Estimator"""
    return h + (h_tilde - h).detach()


class SFLTrainerWithCompressionV2:
    """
    M4 版本：集成 β-Adaptive + Shadow Update。
    
    相比 M3 新增：
      - beta_scheduler: 动态决定每步的 β 值
      - shadow_updater: 周期性微调 compressor
      - activation_buffers: per-client buffer（策略 B 的实现）
    """
    def __init__(
        self,
        client_parts: List[nn.Module],
        server_part: nn.Module,
        compressor: SFLCompressor,
        num_clients: int,
        total_steps: int,
        main_lr: float = 5e-5,
        vib_lr: float = 1e-4,
        # Beta 配置
        beta_schedule_cfg=None,
        fixed_beta: float = 0.1,
        bandwidth_sim = None,
        # Shadow update 配置
        shadow_update_freq: int = 50,
        shadow_num_steps: int = 3,
        shadow_lr_ratio: float = 0.1,
        # Buffer 配置
        buffer_size: int = 50,
    ):
        self.client_parts = client_parts
        self.server_part = server_part
        self.compressor = compressor
        self.num_clients = num_clients
        
        # 两个主优化器（不变）
        main_params = []
        for cp in client_parts:
            main_params += [p for p in cp.parameters() if p.requires_grad]
        main_params += [p for p in server_part.parameters() if p.requires_grad]
        self.optimizer_main = torch.optim.AdamW(main_params, lr=main_lr)
        self.optimizer_vib = torch.optim.AdamW(
            compressor.parameters(), lr=vib_lr
        )

        # M3 vs M4 beta handling
        self.use_fixed_beta = (beta_schedule_cfg is None)
        self.fixed_beta = fixed_beta if self.use_fixed_beta else None

        # M4 新增: β 调度
        if beta_schedule_cfg is None:
            from sfl_compressor.training.beta_scheduler import BetaScheduleConfig, BetaAdaptive
            beta_schedule_cfg = BetaScheduleConfig()
        self.beta_scheduler = BetaAdaptive(beta_schedule_cfg, total_steps=total_steps)
        
        if bandwidth_sim is None:
            bandwidth_sim = BandwidthSimulator(mode="uniform", low=300, high=600)
        self.bandwidth_sim = bandwidth_sim
        
        # M4 新增: Shadow updater
        self.shadow_updater = ShadowUpdater(
            compressor=compressor,
            main_lr=main_lr,
            update_freq=shadow_update_freq,
            num_shadow_steps=shadow_num_steps,
            lr_ratio=shadow_lr_ratio,
        )
        
        # M4 新增: per-client activation buffers
        self.activation_buffers = [
            ActivationBuffer(max_size=buffer_size, store_on_cpu=True)
            for _ in range(num_clients)
        ]
        
        self.global_step = 0
    
    def train_step(
        self,
        client_id: int,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor,
    ) -> dict:
        cp = self.client_parts[client_id]
        device = input_ids.device
        
        # ----------- 1. 决定当前步的 β -----------
        if self.use_fixed_beta:
            beta_current = self.fixed_beta
            bandwidth = 0.0
        else:
            bandwidth = self.bandwidth_sim.sample()
            beta_current = self.beta_scheduler.get_beta(self.global_step, bandwidth)
        
        # ----------- 2. 客户端前向 -----------
        h, alpha = cp(input_ids, attention_mask)
        h_frozen = h.detach().clone()
        alpha_frozen = alpha.detach().clone()
        
        # ----------- 3. 压缩 + 解压 + STE + 任务 loss -----------
        packet = self.compressor.client_compress(h, alpha)
        h_tilde = self.compressor.server_decompress(packet)
        h_for_server = apply_ste(h, h_tilde)
        
        task_loss = self.server_part(
            inputs_embeds=h_for_server,
            attention_mask=attention_mask,
            labels=labels,
        ).loss
        
        self.optimizer_main.zero_grad()
        task_loss.backward()
        self.optimizer_main.step()
        
        # ----------- 4. VIB 独立 loss -----------
        vib_out = self.compressor(h_frozen, alpha_frozen, beta=beta_current)
        vib_loss = vib_out['vib_loss']
        
        self.optimizer_vib.zero_grad()
        vib_loss.backward()
        self.optimizer_vib.step()
        
        # ----------- 5. M4 新增: 激活值缓存 -----------
        self.activation_buffers[client_id].add_batch(h_frozen, alpha_frozen)
        
        # ----------- 6. M4 新增: 影子更新 -----------
        shadow_stats = None
        if self.shadow_updater.should_trigger(self.global_step):
            shadow_stats = self.shadow_updater.update(
                buffer=self.activation_buffers[client_id],
                beta=beta_current,
                current_step=self.global_step,
                device=device,
            )
        
        self.global_step += 1
        
        metrics = {
            'task_loss': task_loss.item(),
            'vib_mse': vib_out['mse'].item(),
            'vib_kl': vib_out['kl'].item(),
            'beta': beta_current,
            'bandwidth_mbps': bandwidth,
            'buffer_size': len(self.activation_buffers[client_id]),
        }
        if shadow_stats is not None and not shadow_stats['skipped']:
            metrics['shadow_avg_mse'] = shadow_stats['avg_mse']
            metrics['shadow_avg_loss'] = shadow_stats['avg_loss']
            metrics['shadow_triggered'] = True
        else:
            metrics['shadow_triggered'] = False
        
        return metrics