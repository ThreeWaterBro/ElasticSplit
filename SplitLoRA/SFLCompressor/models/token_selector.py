# sfl_compressor/models/token_selector.py
import torch
import torch.nn as nn
from typing import Tuple, NamedTuple

class TokenSelectOutput(NamedTuple):
    """Token 选择的输出打包"""
    h_selected: torch.Tensor      # [B, k+1, d]  保留的 k 个 token + 1 个聚合 token
    keep_idx:   torch.Tensor      # [B, k]      每个样本保留的 token 索引
    drop_idx:   torch.Tensor      # [B, L-k]    每个样本丢弃的 token 索引
    agg_weights: torch.Tensor     # [B, L-k]    聚合时的权重（归一化前）
    # 注意：keep_idx 和 drop_idx 沿 batch 维度可能不同——不同样本的 top-k 不同


class TokenSelector(nn.Module):
    """
    基于注意力分数的 Top-k token 选择 + 加权聚合 + Unshuffle。
    
    这是一个 stateless 模块（没有可学习参数），但继承 nn.Module 方便
    放到 device、集成进训练循环。
    """
    def __init__(self, seq_len: int, keep_ratio: float):
        super().__init__()
        self.seq_len = seq_len
        self.keep_ratio = keep_ratio
        self.k = max(1, int(seq_len * keep_ratio))
        # L - k 个 token 会被聚合成 1 个代表，所以输出序列长度是 k+1
        self.out_len = self.k + 1
    
    @staticmethod
    def compute_importance(attention: torch.Tensor) -> torch.Tensor:
        """
        按式 (4-7) 计算每个 token 的重要性分数。
        
        Args:
            attention: [B, H, L, L]  多头注意力矩阵
                       attention[b, h, i, j] = 样本b的第h头中,
                                                query位置i 对 key位置j 的注意力
        Returns:
            alpha: [B, L]   每个 token 作为 key 被其他 token 关注的总强度
        """
        # 对头维度求均值: [B, L, L]
        attn_mean = attention.mean(dim=1)
        # 对 query 维度求和：每个 key token 被多少查询关注
        # alpha[b, i] = Σ_j attn_mean[b, j, i]
        alpha = attn_mean.sum(dim=1)  # [B, L]
        return alpha
    
    def forward(
        self, 
        h: torch.Tensor, 
        alpha: torch.Tensor,
    ) -> TokenSelectOutput:
        """
        Args:
            h:     [B, L, d]  客户端中间激活值
            alpha: [B, L]    token 重要性分数
        Returns:
            TokenSelectOutput
        """
        B, L, d = h.shape
        assert L == self.seq_len, f"Expected L={self.seq_len}, got {L}"
        
        # Step 1: Top-k 选择
        # topk 返回 values 和 indices，我们只需 indices
        _, keep_idx = torch.topk(alpha, self.k, dim=-1, largest=True, sorted=False)
        # keep_idx: [B, k]
        
        # Step 2: 构造 drop_idx
        # 做法：用 mask 取反。先造一个 [B, L] 的 bool mask，keep 位置为 True
        keep_mask = torch.zeros(B, L, dtype=torch.bool, device=h.device)
        keep_mask.scatter_(1, keep_idx, True)  # [B, L]
        drop_mask = ~keep_mask                 # [B, L]
        
        # drop_idx 需要从 drop_mask 中提取索引
        # 这里用 torch.nonzero 或者 masked_select 处理不等长情况
        # 但因为每个样本 drop 的数量固定为 L-k，可以用高效方式：
        drop_idx = torch.zeros(B, L - self.k, dtype=torch.long, device=h.device)
        for b in range(B):
            drop_idx[b] = torch.nonzero(drop_mask[b], as_tuple=False).squeeze(-1)
        # 注：循环在 B 上，batch 通常 ≤ 32，开销可忽略
        # 如果追求完全 vectorized，可以用 argsort + 切片，但可读性变差
        
        # Step 3: 收集保留的 token 激活
        #   h_keep[b, i, :] = h[b, keep_idx[b, i], :]
        # 使用 gather 高效实现：
        keep_idx_expanded = keep_idx.unsqueeze(-1).expand(-1, -1, d)  # [B, k, d]
        h_keep = torch.gather(h, dim=1, index=keep_idx_expanded)  # [B, k, d]
        
        # Step 4: 加权聚合被丢弃的 token（式 4-8 的聚合部分）
        # agg_weights[b, i] = alpha[b, drop_idx[b, i]]  然后归一化
        drop_idx_expanded = drop_idx.unsqueeze(-1).expand(-1, -1, d)  # [B, L-k, d]
        h_drop = torch.gather(h, dim=1, index=drop_idx_expanded)  # [B, L-k, d]
        
        agg_weights_raw = torch.gather(alpha, dim=1, index=drop_idx)  # [B, L-k]
        # 归一化：防止全零（极端情况下 alpha 可能为负或全零）
        agg_weights_norm = torch.softmax(agg_weights_raw, dim=-1)  # [B, L-k]
        
        # 加权求和: h_agg[b, :] = Σ_i agg_weights[b, i] * h_drop[b, i, :]
        h_agg = (agg_weights_norm.unsqueeze(-1) * h_drop).sum(dim=1, keepdim=True)
        # h_agg: [B, 1, d]
        
        # Step 5: 拼接 h_keep 和 h_agg
        h_selected = torch.cat([h_keep, h_agg], dim=1)  # [B, k+1, d]
        
        return TokenSelectOutput(
            h_selected=h_selected,
            keep_idx=keep_idx,
            drop_idx=drop_idx,
            agg_weights=agg_weights_raw,
        )
    
    def unshuffle(
        self,
        h_tilde_selected: torch.Tensor,    # [B, k+1, d]  解码后的重建张量
        keep_idx: torch.Tensor,            # [B, k]
        drop_idx: torch.Tensor,            # [B, L-k]
    ) -> torch.Tensor:
        """
        服务器端：把 [B, k+1, d] 回填到 [B, L, d]，对应理论设计 §4.2.3 末尾。
        
        策略：保留位置用解码后的值，丢弃位置用聚合代表 h_agg 广播填充。
        """
        B, kp1, d = h_tilde_selected.shape
        assert kp1 == self.k + 1
        L = self.seq_len
        
        # 拆分：前 k 个是 keep 的重建，最后 1 个是聚合代表
        h_tilde_keep = h_tilde_selected[:, :self.k, :]  # [B, k, d]
        h_agg_reconstructed = h_tilde_selected[:, self.k:self.k+1, :]  # [B, 1, d]
        
        # 构造输出张量
        h_full = torch.zeros(B, L, d, device=h_tilde_selected.device, 
                             dtype=h_tilde_selected.dtype)
        
        # 用 scatter 填入 keep 位置
        keep_idx_expanded = keep_idx.unsqueeze(-1).expand(-1, -1, d)
        h_full.scatter_(1, keep_idx_expanded, h_tilde_keep)
        
        # drop 位置广播填充 h_agg_reconstructed
        # 做法：先构造 drop_mask，用它做 broadcasting
        drop_mask = torch.ones(B, L, dtype=torch.bool, device=h_full.device)
        drop_mask.scatter_(1, keep_idx, False)  # keep 位置设 False
        # 广播填充
        drop_mask_expanded = drop_mask.unsqueeze(-1).expand(-1, -1, d)  # [B, L, d]
        h_agg_broadcast = h_agg_reconstructed.expand(-1, L, -1)         # [B, L, d]
        h_full = torch.where(drop_mask_expanded, h_agg_broadcast, h_full)
        
        return h_full
    
    def compression_ratio(self) -> float:
        """序列维度的压缩比: L / (k+1)"""
        return self.seq_len / self.out_len