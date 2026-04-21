# scripts/m3_pretrain_vib.py
"""
M3 预训练：用 M1 采集的激活值 + Token Selection 预训练 SFLCompressor。

为什么不直接复用 M1 checkpoint？
  M1 训的是 VIBCompressor，输入形状 [B, L, d]。
  M3 的 VIB encoder 接收的是 token_select 后的 [B, k+1, d]。
  激活值的统计分布（尤其是聚合 token h_agg 的位置）完全不同，
  必须用 token_select 后的数据重新训一次。

但 M1 训练得到的 encoder/decoder 权重可作为 warm start 初始化，
  能显著加速 M3 预训练收敛（~50% 时间）。
"""
import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from sfl_compressor.config import ModelConfig, VIBConfig, TrainingConfig
from sfl_compressor.models.compressor import SFLCompressor
from sfl_compressor.data.activation_collector import ActivationDataset


def pretrain_compressor(
    activation_path: str,
    seq_len: int,
    keep_ratio: float,
    vib_cfg: VIBConfig,
    train_cfg: TrainingConfig,
    vib_checkpoint_m1: str = None,   # 可选：M1 的 VIB checkpoint 做 warm start
    save_path: str = "./checkpoints/m3_compressor.pt",
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(train_cfg.seed)

    # 数据
    dataset = ActivationDataset(activation_path)
    loader = DataLoader(
        dataset, batch_size=train_cfg.batch_size,
        shuffle=True, num_workers=2, drop_last=True,
    )

    # 模型
    compressor = SFLCompressor(
        seq_len=seq_len,
        keep_ratio=keep_ratio,
        vib_cfg=vib_cfg,
    ).to(device)

    # Warm start from M1 checkpoint
    if vib_checkpoint_m1 and os.path.exists(vib_checkpoint_m1):
        m1_ckpt = torch.load(vib_checkpoint_m1, map_location=device)
        state_dict = m1_ckpt.get('model_state_dict', m1_ckpt.get('compressor_state_dict', {}))

        # 尝试直接加载（key 应该匹配）
        try:
            compressor.vib.load_state_dict(state_dict)
            print(f"[M3-Pretrain] Warm start from {vib_checkpoint_m1} (direct load)")
        except RuntimeError as e:
            # 如果 key 不匹配，过滤只加载匹配的参数
            vib_state = compressor.vib.state_dict()
            matched = {}
            skipped = []
            for k, v in state_dict.items():
                if k in vib_state and vib_state[k].shape == v.shape:
                    matched[k] = v
                else:
                    skipped.append(k)

            if matched:
                compressor.vib.load_state_dict(matched, strict=False)
                print(f"[M3-Pretrain] Warm start from {vib_checkpoint_m1}")
                print(f"  Loaded {len(matched)}/{len(state_dict)} keys, skipped {len(skipped)}")
            else:
                print(f"[M3-Pretrain] WARNING: No matching keys, starting from scratch")

    optimizer = torch.optim.AdamW(
        compressor.parameters(),
        lr=train_cfg.lr,
        weight_decay=train_cfg.weight_decay,
    )

    # 激活值方差基线（用于 NMSE 归一化）
    h_var = dataset.activations.var().item()

    history = {'mse': [], 'kl': [], 'nmse': []}
    global_step = 0

    # 简化版 KL warmup
    def beta_eff(step):
        if step >= train_cfg.kl_warmup_steps:
            return train_cfg.beta
        return train_cfg.beta * (step / train_cfg.kl_warmup_steps)

    for epoch in range(train_cfg.num_epochs):
        compressor.train()
        pbar = tqdm(loader, desc=f"M3-Pretrain Epoch {epoch+1}")

        for batch in pbar:
            h = batch['h'].to(device)          # [B, L, d]
            alpha = batch['alpha'].to(device)  # [B, L]

            # 用 forward 模式一次性跑通（不分客户端/服务器）
            out = compressor(h, alpha, beta=beta_eff(global_step))

            # VIB loss：注意这里 MSE 是针对 h_selected（只评估保留位置的重建）
            loss = out['vib_loss']

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(compressor.parameters(), max_norm=1.0)
            optimizer.step()

            nmse = out['mse'].item() / h_var
            history['mse'].append(out['mse'].item())
            history['kl'].append(out['kl'].item())
            history['nmse'].append(nmse)

            if global_step % train_cfg.log_interval == 0:
                pbar.set_postfix({
                    'mse': f"{out['mse'].item():.4f}",
                    'nmse': f"{nmse:.4f}",
                    'kl': f"{out['kl'].item():.4f}",
                    'β': f"{beta_eff(global_step):.3f}",
                })

            global_step += 1

    # 保存
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save({
        'compressor_state_dict': compressor.state_dict(),
        'vib_cfg': vib_cfg.__dict__,
        'train_cfg': train_cfg.__dict__,
        'seq_len': seq_len,
        'keep_ratio': keep_ratio,
        'history': history,
        'final_nmse': history['nmse'][-1],
    }, save_path)
    print(f"[M3-Pretrain] Saved to {save_path}")
    print(f"[M3-Pretrain] Final NMSE: {history['nmse'][-1]:.4f}")


if __name__ == "__main__":
    model_cfg = ModelConfig(cut_layer=3)
    vib_cfg = VIBConfig(
        d_input=768, d_hidden=192, d_bottleneck=96,
        d_hidden_dec=256, use_residual_refine=True,
    )
    train_cfg = TrainingConfig(
        beta=0.1, lr=1e-4, num_epochs=30,
        batch_size=64, kl_warmup_steps=500,
    )
    pretrain_compressor(
        activation_path="./cache/activations/activations.pt",
        seq_len=128,
        keep_ratio=0.25,
        vib_cfg=vib_cfg,
        train_cfg=train_cfg,
        vib_checkpoint_m1="./checkpoints/m1_vib/vib_offline.pt",
        save_path="./checkpoints/m3_compressor.pt",
    )