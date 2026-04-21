# scripts/m3_sfl_training.py
"""
M3 主入口：SFL + SFLCompressor 端到端训练。

使用 BRAC/sfl_compat 适配层：
  - build_split_gpt2(cut_layer, lora_rank) -> (client_part, server_part)
  - 客户端 forward 返回 (h, alpha)，其中 alpha 由 attention 权重导出
  - 标准 PyTorch 训练风格

支持 M3（固定 beta, 无 shadow update）和 M4（beta-adaptive, shadow update）
通过 --beta_adaptive, --shadow_freq 等参数切换。
"""
import argparse
import os
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from typing import List, Tuple

# 使用 BRAC 适配层
from sfl_compat import (
    build_split_gpt2,
    load_e2e_dataloader,
    partition_data_dirichlet,
    ClientWrapper,
    ServerWrapper,
)

from sfl_compressor.config import ModelConfig, VIBConfig
from sfl_compressor.models.compressor import SFLCompressor
from sfl_compressor.training.sfl_integration import (
    SFLTrainerWithCompressionV2 as SFLTrainer,
)


def parse_args():
    parser = argparse.ArgumentParser(description="M3/M4 SFL Training with SFLCompressor")
    parser.add_argument("--exp_id", type=str, default="m3", choices=["m3", "m4"])
    parser.add_argument("--beta_adaptive", action="store_true", help="Enable beta-adaptive scheduling")
    parser.add_argument("--fixed_beta", type=float, default=0.1, help="Fixed beta value (for M3 or when beta_adaptive=False)")
    parser.add_argument("--shadow_freq", type=int, default=0, help="Shadow update frequency (0=disabled)")
    parser.add_argument("--bandwidth", type=float, default=300.0, help="Bandwidth in Mbps (for fixed mode)")
    parser.add_argument("--bandwidth_low", type=float, default=200.0, help="Low bandwidth for uniform mode")
    parser.add_argument("--bandwidth_high", type=float, default=600.0, help="High bandwidth for uniform mode")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--num_epochs", type=int, default=5, help="Number of training epochs")
    parser.add_argument("--checkpoint_dir", type=str, default="./checkpoints", help="Checkpoint directory")
    return parser.parse_args()


def main():
    args = parse_args()

    # Set random seeds
    import random
    import numpy as np
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[SFL Training] Device: {device}, exp_id: {args.exp_id}")
    print(f"[SFL Training] beta_adaptive={args.beta_adaptive}, fixed_beta={args.fixed_beta}, shadow_freq={args.shadow_freq}")

    # ========== 配置 ==========
    model_cfg = ModelConfig(cut_layer=3)
    vib_cfg = VIBConfig(
        d_input=768, d_hidden=192, d_bottleneck=96,
        d_hidden_dec=256, use_residual_refine=True,
    )

    # SFL 配置（对齐 PHASE 1 的 Hetero-5 设定）
    N_CLIENTS = 5
    LORA_RANKS = [4, 8, 16, 32, 32]       # 对齐显存预算 {5,8,10,15,20}GB
    SEQ_LEN = 128
    BATCH_SIZE = 8
    KEEP_RATIO = 0.25
    NUM_EPOCHS = args.num_epochs
    MAIN_LR = 5e-5
    VIB_LR = 1e-4

    # 计算总训练步数（用于 beta_scheduler）
    total_steps = NUM_EPOCHS * N_CLIENTS * (8000 // BATCH_SIZE)  # 近似值

    # ========== 构造 N 个异构客户端 ==========
    client_parts = []
    server_part = None
    server_wrapper = None
    for i in range(N_CLIENTS):
        client_raw, server_raw = build_split_gpt2(
            cut_layer=model_cfg.cut_layer,
            lora_rank=LORA_RANKS[i],
        )
        client_parts.append(ClientWrapper(client_raw, model_cfg.cut_layer).to(device))
        if server_part is None:
            server_part = server_raw
            server_wrapper = ServerWrapper(server_part, start_layer=model_cfg.cut_layer).to(device)
            server_part = server_wrapper

    # ========== 构造共享 SFLCompressor（策略 B）==========
    compressor = SFLCompressor(
        seq_len=SEQ_LEN, keep_ratio=KEEP_RATIO, vib_cfg=vib_cfg,
    ).to(device)

    # 加载 checkpoint（优先尝试 M3 的预训练模型）
    ckpt_path = os.path.join(args.checkpoint_dir, "m3_compressor.pt")
    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device)
        compressor.load_state_dict(ckpt['compressor_state_dict'])
        print(f"[M3-SFL] Loaded pretrained compressor (NMSE={ckpt.get('final_nmse', 'N/A')})")
    else:
        print(f"[M3-SFL] WARNING: {ckpt_path} not found. Training from scratch.")

    # ========== 数据划分 ==========
    client_loaders = partition_data_dirichlet(
        load_e2e_dataloader(split='train', batch_size=BATCH_SIZE, seq_len=SEQ_LEN),
        num_clients=N_CLIENTS,
        alpha=0.5,
    )
    val_loader = load_e2e_dataloader(split='validation', batch_size=BATCH_SIZE, seq_len=SEQ_LEN)

    # ========== Trainer ==========
    # M3 退化为：beta_adaptive=False, shadow_freq=0
    from sfl_compressor.training.beta_scheduler import BandwidthSimulator, BetaScheduleConfig

    trainer = SFLTrainer(
        client_parts=client_parts,
        server_part=server_part,
        compressor=compressor,
        num_clients=N_CLIENTS,
        total_steps=total_steps,
        main_lr=MAIN_LR,
        vib_lr=VIB_LR,
        # Beta scheduling (None for M3 = fixed beta mode)
        beta_schedule_cfg=BetaScheduleConfig() if args.beta_adaptive else None,
        fixed_beta=args.fixed_beta,
        bandwidth_sim=BandwidthSimulator(mode="constant", constant=args.bandwidth),
        # Shadow update
        shadow_update_freq=args.shadow_freq,
    )
    
    # ========== 训练主循环 ==========
    global_step = 0
    for epoch in range(NUM_EPOCHS):
        print(f"\n===== Epoch {epoch+1}/{NUM_EPOCHS} =====")
        
        # 逐客户端训练（每个客户端跑自己的一个 epoch）
        for client_id in range(N_CLIENTS):
            client_parts[client_id].train()
            server_part.train()
            compressor.train()
            
            pbar = tqdm(client_loaders[client_id], 
                        desc=f"  Client {client_id} (rank={LORA_RANKS[client_id]})")
            
            for batch in pbar:
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['labels'].to(device)
                
                metrics = trainer.train_step(
                    client_id=client_id,
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
                
                global_step += 1
                if global_step % 10 == 0:
                    pbar.set_postfix({
                        'task': f"{metrics['task_loss']:.3f}",
                        'vib_mse': f"{metrics['vib_mse']:.3f}",
                        'vib_kl': f"{metrics['vib_kl']:.2f}",
                    })
        
        # Epoch 末评估
        val_ppl = evaluate(client_parts, server_part, compressor, val_loader, device)
        print(f"  Validation PPL: {val_ppl:.4f}")
    
    # ========== 保存 ==========
    save_path = os.path.join(args.checkpoint_dir, f"{args.exp_id}_final.pt")
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    torch.save({
        'compressor_state_dict': compressor.state_dict(),
        'client_states': [cp.state_dict() for cp in client_parts],
        'server_state': server_part.state_dict(),
        'config': vars(args),
    }, save_path)
    print(f"[SFL Training] Saved to {save_path}")


@torch.no_grad()
def evaluate(client_parts, server_part, compressor, val_loader, device):
    """
    验证时：任意客户端（比如 client_0）的 LoRA + server + compressor。
    用 确定性的 VIB 输出（z = mu，不采样）。
    """
    import math
    for cp in client_parts:
        cp.eval()
    server_part.eval()
    compressor.eval()   # ⚠️ 切 eval 模式，VIBCompressor 会用 z=mu 而非采样
    
    total_loss, total_tokens = 0.0, 0
    # 简化：只用第 0 个 client 做 eval
    cp = client_parts[0]
    
    for batch in val_loader:
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)
        
        h, alpha = cp(input_ids, attention_mask)
        packet = compressor.client_compress(h, alpha)
        h_tilde = compressor.server_decompress(packet)
        # eval 时不需要 STE
        
        loss = server_part(
            inputs_embeds=h_tilde,
            attention_mask=attention_mask,
            labels=labels,
        )["loss"]  # ServerWrapper 返回字典
        
        n_tokens = (labels != -100).sum().item()
        total_loss += loss.item() * n_tokens
        total_tokens += n_tokens
    
    return math.exp(total_loss / total_tokens)


if __name__ == "__main__":
    main()