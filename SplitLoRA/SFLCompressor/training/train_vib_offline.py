# sfl_compressor/training/train_vib_offline.py
import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from typing import Dict

from sfl_compressor.models.vib_module import VIBCompressor
from sfl_compressor.data.activation_collector import ActivationDataset

def kl_warmup_schedule(step: int, warmup_steps: int, target_beta: float) -> float:
    """KL 项线性 warmup，从 0 线性增长到 target_beta"""
    if step >= warmup_steps:
        return target_beta
    return target_beta * (step / warmup_steps)


def train_vib_offline(
    vib_cfg, 
    train_cfg,
    activation_path: str,
) -> Dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(train_cfg.seed)

    # 数据
    dataset = ActivationDataset(activation_path)
    loader = DataLoader(
        dataset, 
        batch_size=train_cfg.batch_size, 
        shuffle=True, 
        num_workers=2,
        drop_last=True,
    )

    # 模型
    model = VIBCompressor(vib_cfg).to(device)
    print(f"[VIB] Encoder params: {model.num_encoder_params():,}")
    print(f"[VIB] Decoder params: {model.num_decoder_params():,}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg.lr,
        weight_decay=train_cfg.weight_decay,
    )

    # 计算原始激活方差，作为 MSE 的归一化基准
    h_var_baseline = dataset.activations.var().item()
    print(f"[VIB] Activation variance baseline: {h_var_baseline:.4f}")

    os.makedirs(train_cfg.save_dir, exist_ok=True)

    global_step = 0
    history = {'mse': [], 'kl': [], 'beta_eff': [], 'nmse': []}

    for epoch in range(train_cfg.num_epochs):
        model.train()
        pbar = tqdm(loader, desc=f"Epoch {epoch+1}/{train_cfg.num_epochs}")
        epoch_mse, epoch_kl, n_batch = 0.0, 0.0, 0

        for batch in pbar:
            h = batch['h'].to(device)  # [B, L, d]

            # 前向
            out = model(h)
            h_tilde = out['h_tilde']
            mu = out['mu']
            logvar = out['logvar']

            # 损失
            mse = F.mse_loss(h_tilde, h)
            kl = VIBCompressor.kl_divergence(mu, logvar)

            # β warmup
            beta_eff = kl_warmup_schedule(
                global_step, train_cfg.kl_warmup_steps, train_cfg.beta
            )
            loss = mse + beta_eff * kl

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            # 归一化 MSE（让不同激活幅度可比）
            nmse = mse.item() / h_var_baseline

            epoch_mse += mse.item()
            epoch_kl += kl.item()
            n_batch += 1
            global_step += 1

            if global_step % train_cfg.log_interval == 0:
                pbar.set_postfix({
                    'mse': f"{mse.item():.4f}",
                    'nmse': f"{nmse:.4f}",
                    'kl': f"{kl.item():.4f}",
                    'β': f"{beta_eff:.3f}",
                })

            history['mse'].append(mse.item())
            history['kl'].append(kl.item())
            history['beta_eff'].append(beta_eff)
            history['nmse'].append(nmse)

        avg_mse = epoch_mse / n_batch
        avg_kl = epoch_kl / n_batch
        print(f"[Epoch {epoch+1}] mse={avg_mse:.4f} kl={avg_kl:.4f}")

    # 保存
    ckpt_path = os.path.join(train_cfg.save_dir, "vib_offline.pt")
    torch.save({
        'model_state_dict': model.state_dict(),
        'vib_cfg': vib_cfg.__dict__,
        'train_cfg': train_cfg.__dict__,
        'history': history,
        'final_nmse': history['nmse'][-1],
    }, ckpt_path)
    print(f"[VIB] Saved to {ckpt_path}")
    print(f"[VIB] Final NMSE: {history['nmse'][-1]:.4f} (target < 0.01)")

    return history