# sfl_compressor/models/compressor.py
import torch
import torch.nn as nn
from dataclasses import dataclass

from .vib_module import VIBCompressor
from .token_selector import TokenSelector


@dataclass
class CompressedPacket:
    """客户端 → 服务器 的传输数据结构"""
    z:        torch.Tensor    # [B, k+1, dz] 或 [B, L, d] (ablation modes)
    h_agg:    torch.Tensor    # [B, 1, d]  聚合代表（token_select 产出）
    keep_idx: torch.Tensor    # [B, k]     保留位置索引

    def total_elements(self) -> int:
        """估算传输元素数"""
        n = self.z.numel()
        if self.h_agg is not None:
            n += self.h_agg.numel()
        if self.keep_idx is not None:
            n += self.keep_idx.numel()
        return n


class SFLCompressor(nn.Module):
    """
    统一的双阶段压缩模块：Token Selection + VIB。

    三种调用模式：
      - forward(h, alpha, beta)         : M1 风格，同设备一次性跑通
                                           用于影子更新（M4）和离线预训练
      - client_compress(h, alpha, beta) : 客户端侧，返回 CompressedPacket
      - server_decompress(packet)       : 服务器侧，返回重建的 h̃

    支持消融模式（用于 E4-6）：
      - "full": 双阶段压缩（标准）
      - "token_only": 仅 token 选择，不过 VIB
      - "vib_only": 仅 VIB，不过 token 选择
      - "none": 无压缩
    """
    def __init__(
        self,
        seq_len: int,
        keep_ratio: float,
        vib_cfg,
        ablation_mode: str = "full",
    ):
        super().__init__()
        self.token_selector = TokenSelector(seq_len=seq_len, keep_ratio=keep_ratio)
        self.vib = VIBCompressor(vib_cfg)
        self.seq_len = seq_len
        self.keep_ratio = keep_ratio
        self.ablation_mode = ablation_mode

        # 验证 ablation_mode
        valid_modes = {"full", "token_only", "vib_only", "none"}
        if ablation_mode not in valid_modes:
            raise ValueError(f"ablation_mode must be one of {valid_modes}, got {ablation_mode}")

    # ------- 模式 A: 一次性 forward（M1 风格 + 影子更新用） -------
    
    def forward(
        self,
        h: torch.Tensor,
        alpha: torch.Tensor,
        beta: float = 0.1,
    ):
        """
        同设备完整流程：h → selector → VIB → unshuffle → h̃
        返回 dict 含 h_tilde, mse, kl, vib_loss，供训练用。

        消融模式处理：
          - "full": 标准双阶段
          - "token_only": 仅 token 选择，h_selected 不过 VIB（直接返回）
          - "vib_only": 仅 VIB，不过 token 选择
          - "none": 无压缩，直接返回原 h
        """
        if self.ablation_mode == "none":
            return {
                'h_tilde': h,
                'h_selected': h,
                'mse': torch.tensor(0.0, device=h.device),
                'kl': torch.tensor(0.0, device=h.device),
                'vib_loss': torch.tensor(0.0, device=h.device),
                'keep_idx': None,
                'drop_idx': None,
            }

        if self.ablation_mode == "vib_only":
            # Stage 2 only: VIB compression without token selection
            vib_out = self.vib(h)
            h_tilde = vib_out['h_tilde']
            mse = torch.nn.functional.mse_loss(h_tilde, h.detach())
            kl = VIBCompressor.kl_divergence(vib_out['mu'], vib_out['logvar'])
            vib_loss = mse + beta * kl
            return {
                'h_tilde': h_tilde,
                'h_selected': h,
                'mu': vib_out['mu'],
                'logvar': vib_out['logvar'],
                'mse': mse,
                'kl': kl,
                'vib_loss': vib_loss,
                'keep_idx': None,
                'drop_idx': None,
            }

        # Stage 1: Token 选择
        select_out = self.token_selector(h, alpha)
        h_selected = select_out.h_selected  # [B, k+1, d]

        if self.ablation_mode == "token_only":
            # 仅 token 选择，不过 VIB
            h_tilde_selected = h_selected  # 重建 = 原始
            h_tilde = self.token_selector.unshuffle(
                h_tilde_selected, select_out.keep_idx, select_out.drop_idx
            )
            return {
                'h_tilde': h_tilde,
                'h_tilde_selected': h_tilde_selected,
                'h_selected': h_selected,
                'mse': torch.tensor(0.0, device=h.device),
                'kl': torch.tensor(0.0, device=h.device),
                'vib_loss': torch.tensor(0.0, device=h.device),
                'keep_idx': select_out.keep_idx,
                'drop_idx': select_out.drop_idx,
            }

        # "full": Stage 1 + Stage 2
        # Stage 2: VIB 压缩
        vib_out = self.vib(h_selected)
        h_tilde_selected = vib_out['h_tilde']  # [B, k+1, d]

        # Unshuffle 回填
        h_tilde = self.token_selector.unshuffle(
            h_tilde_selected,
            select_out.keep_idx,
            select_out.drop_idx,
        )

        # 损失计算（供 VIB 优化器使用）
        mse = torch.nn.functional.mse_loss(h_tilde_selected, h_selected.detach())
        kl = VIBCompressor.kl_divergence(vib_out['mu'], vib_out['logvar'])
        vib_loss = mse + beta * kl

        return {
            'h_tilde': h_tilde,
            'h_tilde_selected': h_tilde_selected,
            'h_selected': h_selected,
            'mu': vib_out['mu'],
            'logvar': vib_out['logvar'],
            'mse': mse,
            'kl': kl,
            'vib_loss': vib_loss,
            'keep_idx': select_out.keep_idx,
            'drop_idx': select_out.drop_idx,
        }

    # ------- 模式 B: 客户端/服务器分离调用 -------
    
    def client_compress(
        self,
        h: torch.Tensor,
        alpha: torch.Tensor,
    ) -> CompressedPacket:
        """
        客户端侧：h → selector → encoder → reparameterize → 传输包

        ⚠️ 关键：
          - encoder 的输入必须 detach（方案 B + STE 契约）
          - 但我们返回的 packet 里 z 仍需要梯度——因为服务器端会用它做 forward，
            若 z 没梯度则 STE 无法建立"假装 z 梯度通路存在"的占位
          - 所以 detach 点在 encoder 输入，而非 encoder 输出

        消融模式处理：
          - "full": 标准双阶段压缩
          - "token_only": 仅 token 选择，返回 h_selected 作为 z（不过 VIB）
          - "vib_only": 仅 VIB，不过 token 选择
          - "none": 无压缩，直接返回原 h
        """
        if self.ablation_mode == "none":
            return CompressedPacket(
                z=h,
                h_agg=None,
                keep_idx=None,
            )

        if self.ablation_mode == "vib_only":
            # Stage 2 only: VIB compression without token selection
            mu, logvar = self.vib.encoder(h.detach())
            if self.training:
                z = self.vib.reparameterize(mu, logvar)
            else:
                z = mu
            return CompressedPacket(
                z=z,
                h_agg=None,
                keep_idx=None,
            )

        # Stage 1: Token 选择（不 detach——h 本身还要参与 STE）
        select_out = self.token_selector(h, alpha)

        if self.ablation_mode == "token_only":
            # 仅 token 选择，不过 VIB
            return CompressedPacket(
                z=select_out.h_selected,  # 原始值作为 z
                h_agg=select_out.h_selected[:, -1:, :],
                keep_idx=select_out.keep_idx,
            )

        # "full": Stage 1 + Stage 2
        # Stage 2: encoder 输入 detach（方案 B 隔离）
        mu, logvar = self.vib.encoder(select_out.h_selected.detach())

        # 采样（推理时可选择确定性）
        if self.training:
            z = self.vib.reparameterize(mu, logvar)
        else:
            z = mu

        return CompressedPacket(
            z=z,
            h_agg=select_out.h_selected[:, -1:, :],  # 最后一个是 agg
            keep_idx=select_out.keep_idx,
        )

    def server_decompress(
        self,
        packet: CompressedPacket,
    ) -> torch.Tensor:
        """
        服务器侧：z → decoder → unshuffle → h̃

        消融模式处理：
          - "none": 无压缩，原样返回
          - "vib_only": 仅 VIB 解码
          - "token_only": 仅 unshuffle（z 已经是 h_selected）
          - "full": 标准解码 + unshuffle
        """
        if self.ablation_mode == "none":
            return packet.z

        if packet.keep_idx is None:
            # vib_only 模式：直接解码
            return self.vib.decompress(packet.z)

        # 推导 drop_idx
        B, k = packet.keep_idx.shape
        L = self.seq_len
        device = packet.z.device

        keep_mask = torch.zeros(B, L, dtype=torch.bool, device=device)
        keep_mask.scatter_(1, packet.keep_idx, True)
        drop_mask = ~keep_mask
        drop_idx = torch.zeros(B, L - k, dtype=torch.long, device=device)
        for b in range(B):
            drop_idx[b] = torch.nonzero(drop_mask[b], as_tuple=False).squeeze(-1)

        if self.ablation_mode == "token_only":
            # 仅 unshuffle，z 已经是 h_selected
            return self.token_selector.unshuffle(packet.z, packet.keep_idx, drop_idx)

        # "full": VIB 解码 + unshuffle
        h_tilde_selected = self.vib.decompress(packet.z)
        return self.token_selector.unshuffle(h_tilde_selected, packet.keep_idx, drop_idx)