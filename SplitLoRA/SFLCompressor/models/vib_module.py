# sfl_compressor/models/vib_module.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple

class VIBEncoder(nn.Module):
    """
    客户端侧编码器：h → (μ, logσ²)
    
    遵循式 (4-9)：
        hidden = GELU(W1 · h + b1)
        μ_e    = W_μ · hidden + b_μ
        logσ²_e = W_σ · hidden + b_σ
    
    参数量估算 (d=768, d_h=192, d_z=96):
        LayerNorm:  2 * 768        = 1,536
        W1 (d→d_h): 768 * 192      = 147,456
        W_μ (d_h→d_z): 192 * 96    = 18,432
        W_σ (d_h→d_z): 192 * 96    = 18,432
        总计 ≈ 186K 参数 (~0.74MB FP32)
    """
    def __init__(self, d_input: int, d_hidden: int, d_bottleneck: int):
        super().__init__()
        self.ln = nn.LayerNorm(d_input)
        self.fc1 = nn.Linear(d_input, d_hidden)
        self.fc_mu = nn.Linear(d_hidden, d_bottleneck)
        self.fc_logvar = nn.Linear(d_hidden, d_bottleneck)
        self.d_bottleneck = d_bottleneck

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            h: [B, L, d] 或 [B*L, d]
        Returns:
            mu, logvar: 均为 [..., d_z]
        """
        x = self.ln(h)
        x = F.gelu(self.fc1(x))
        mu = self.fc_mu(x)
        logvar = self.fc_logvar(x)
        # 裁剪 logvar 防数值爆炸
        logvar = torch.clamp(logvar, min=-10.0, max=10.0)
        return mu, logvar


class VIBDecoder(nn.Module):
    """
    服务器侧解码器：z → h̃
    
    结构：
        Linear(d_z → d_h_dec) → GELU → Linear(d_h_dec → d)
        → (可选) 残差精细化 TransformerBlock
    
    服务器端不受资源限制，d_h_dec 可 > d_h（编码器中间维度）
    """
    def __init__(
        self,
        d_bottleneck: int,
        d_hidden_dec: int,
        d_output: int,
        use_residual_refine: bool = True,
    ):
        super().__init__()
        self.fc1 = nn.Linear(d_bottleneck, d_hidden_dec)
        self.fc2 = nn.Linear(d_hidden_dec, d_output)
        self.use_refine = use_residual_refine
        
        if use_residual_refine:
            # 轻量 Transformer block 做上下文精细化
            self.refine_ln1 = nn.LayerNorm(d_output)
            self.refine_attn = nn.MultiheadAttention(
                embed_dim=d_output, num_heads=8, batch_first=True
            )
            self.refine_ln2 = nn.LayerNorm(d_output)
            self.refine_ffn = nn.Sequential(
                nn.Linear(d_output, d_output * 2),
                nn.GELU(),
                nn.Linear(d_output * 2, d_output),
            )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z: [B, L, d_z]
        Returns:
            h_tilde: [B, L, d]
        """
        x = F.gelu(self.fc1(z))
        h_tilde = self.fc2(x)
        
        if self.use_refine:
            # Pre-LN 结构
            attn_out, _ = self.refine_attn(
                self.refine_ln1(h_tilde),
                self.refine_ln1(h_tilde),
                self.refine_ln1(h_tilde),
            )
            h_tilde = h_tilde + attn_out
            h_tilde = h_tilde + self.refine_ffn(self.refine_ln2(h_tilde))
        
        return h_tilde


class VIBCompressor(nn.Module):
    """
    完整的 VIB 压缩模块：封装 encoder + reparameterize + decoder
    
    提供三个关键方法：
        - forward(h)         : 完整前向，返回 (h_tilde, mu, logvar, z)
        - compress(h)        : 仅 encoder，返回 z（供客户端使用）
        - decompress(z)      : 仅 decoder，返回 h_tilde（供服务器使用）
        - kl_divergence()    : 闭式 KL 计算（式 4-11）
    """
    def __init__(self, cfg):
        super().__init__()
        self.encoder = VIBEncoder(
            d_input=cfg.d_input,
            d_hidden=cfg.d_hidden,
            d_bottleneck=cfg.d_bottleneck,
        )
        self.decoder = VIBDecoder(
            d_bottleneck=cfg.d_bottleneck,
            d_hidden_dec=cfg.d_hidden_dec,
            d_output=cfg.d_input,
            use_residual_refine=cfg.use_residual_refine,
        )

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """重参数化采样: z = μ + σ ⊙ ε, ε ~ N(0, I)"""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + std * eps

    @staticmethod
    def kl_divergence(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """
        式 (4-11): KL(q(z|h) || N(0,I))
            = 0.5 * Σ (μ² + σ² - log σ² - 1)
        Returns:
            标量 tensor（对所有 token、batch 平均）
        """
        kl = 0.5 * (mu.pow(2) + logvar.exp() - logvar - 1.0)
        return kl.sum(dim=-1).mean()

    def forward(self, h: torch.Tensor):
        """
        Args:
            h: [B, L, d]
        Returns:
            dict with keys:
                'h_tilde': [B, L, d]  重建激活
                'mu':      [B, L, d_z]
                'logvar':  [B, L, d_z]
                'z':       [B, L, d_z]  采样后的压缩表示
        """
        mu, logvar = self.encoder(h)
        # 训练时采样，推理时可以用 mu 确定性输出
        if self.training:
            z = self.reparameterize(mu, logvar)
        else:
            z = mu
        h_tilde = self.decoder(z)
        return {
            'h_tilde': h_tilde,
            'mu': mu,
            'logvar': logvar,
            'z': z,
        }

    def compress(self, h: torch.Tensor, deterministic: bool = False):
        """客户端侧调用：只跑 encoder"""
        mu, logvar = self.encoder(h)
        if deterministic:
            return mu, mu, logvar
        z = self.reparameterize(mu, logvar)
        return z, mu, logvar

    def decompress(self, z: torch.Tensor):
        """服务器侧调用：只跑 decoder"""
        return self.decoder(z)

    def num_encoder_params(self) -> int:
        return sum(p.numel() for p in self.encoder.parameters())

    def num_decoder_params(self) -> int:
        return sum(p.numel() for p in self.decoder.parameters())