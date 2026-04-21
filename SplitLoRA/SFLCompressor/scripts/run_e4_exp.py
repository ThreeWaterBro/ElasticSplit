# SFLCompressor/scripts/run_e4_exp.py
"""
统一实验驱动脚本：E4-3 ~ E4-6。

用法：
  # E4-3: 固定 β 率失真扫描 (5 β值 × 3 seed = 15次)
  python scripts/run_e4_exp.py --exp_id E4-3 --fixed_beta=0.1 --seed=42

  # E4-4: β-Adaptive vs 固定 β (4策略 × 3带宽 × 3 seed = 36次)
  python scripts/run_e4_exp.py --exp_id E4-4 --strategy=adaptive --bandwidth=300 --seed=42

  # E4-5: 影子更新必要性 (3策略 × 3 seed = 9次)
  python scripts/run_e4_exp.py --exp_id E4-5 --shadow_freq=50 --seed=42

  # E4-6: 双阶段消融 (4模式 × 3 seed = 12次)
  python scripts/run_e4_exp.py --exp_id E4-6 --ablation_mode=full --seed=42
"""
import argparse
import os
import sys
import time
import json
import math
from pathlib import Path

import torch
import random
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm

# 添加项目根目录到 path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from sfl_compressor.config import ModelConfig, VIBConfig
from sfl_compressor.models.compressor import SFLCompressor
from sfl_compressor.training.sfl_integration import SFLTrainerWithCompressionV2
from sfl_compressor.training.beta_scheduler import (
    BandwidthSimulator, BetaScheduleConfig, BetaAdaptive
)
from sfl_compressor.utils.experiment_logger import ExperimentLogger

# sfl_compat imports
from sfl_compat import (
    build_split_gpt2,
    load_e2e_dataloader,
    partition_data_dirichlet,
    ClientWrapper,
    ServerWrapper,
)


# ==============================================================================
# 实验配置矩阵
# ==============================================================================

# E4-3: 固定 β 率失真
E4_3_BETAS = [0.01, 0.05, 0.1, 0.5, 1.0]

# E4-4: β-Adaptive vs 固定 β
E4_4_STRATEGIES = ["fixed_0.01", "fixed_0.1", "fixed_0.5", "adaptive"]
E4_4_BANDWIDTHS = [100, 300, 600]  # Mbps

# E4-5: 影子更新必要性
E4_5_SHADOW_STRATS = ["none", "freq50", "freq10"]

# E4-6: 双阶段消融
E4_6_ABLATIONS = ["full", "token_only", "vib_only", "none"]

# 默认配置
DEFAULT_SEEDS = [42, 123, 456]
N_CLIENTS = 5
LORA_RANKS = [4, 8, 16, 32, 32]
SEQ_LEN = 128
BATCH_SIZE = 8
KEEP_RATIO = 0.25
MAIN_LR = 5e-5
VIB_LR = 1e-4
NUM_EPOCHS = 5


def set_seed(seed: int):
    """设置所有随机种子"""
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_experiment_logger(exp_id: str, run_id: str, log_dir: str = "./experiments") -> ExperimentLogger:
    """创建实验 logger"""
    return ExperimentLogger(exp_id=exp_id, run_id=run_id, log_dir=log_dir)


def build_trainer(
    compressor: SFLCompressor,
    client_parts: list,
    server_part: torch.nn.Module,
    num_clients: int,
    total_steps: int,
    exp_id: str,
    args: argparse.Namespace,
) -> SFLTrainerWithCompressionV2:
    """根据实验类型构建 trainer"""
    # Beta 配置
    if exp_id == "E4-4":
        if args.strategy == "adaptive":
            beta_schedule_cfg = BetaScheduleConfig()
            bandwidth_sim = BandwidthSimulator(mode="constant", constant=args.bandwidth)
        else:
            beta_schedule_cfg = None
            fixed_beta = {"fixed_0.01": 0.01, "fixed_0.1": 0.1, "fixed_0.5": 0.5}[args.strategy]
            bandwidth_sim = BandwidthSimulator(mode="constant", constant=args.bandwidth)
    else:
        beta_schedule_cfg = None
        fixed_beta = args.fixed_beta
        bandwidth_sim = BandwidthSimulator(mode="constant", constant=300.0)

    # Shadow update 配置
    if exp_id == "E4-5":
        shadow_freq = {"none": 0, "freq50": 50, "freq10": 10}[args.shadow_strategy]
    else:
        shadow_freq = args.shadow_freq

    return SFLTrainerWithCompressionV2(
        client_parts=client_parts,
        server_part=server_part,
        compressor=compressor,
        num_clients=num_clients,
        total_steps=total_steps,
        main_lr=MAIN_LR,
        vib_lr=VIB_LR,
        beta_schedule_cfg=beta_schedule_cfg,
        fixed_beta=fixed_beta,
        bandwidth_sim=bandwidth_sim,
        shadow_update_freq=shadow_freq,
    )


@torch.no_grad()
def evaluate_model(client_parts, server_part, compressor, val_loader, device):
    """评估模型 PPL"""
    for cp in client_parts:
        cp.eval()
    server_part.eval()
    compressor.eval()

    total_loss, total_tokens = 0.0, 0
    cp = client_parts[0]  # 使用 client 0 做评估

    for batch in val_loader:
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)

        h, alpha = cp(input_ids, attention_mask)
        packet = compressor.client_compress(h, alpha)
        h_tilde = compressor.server_decompress(packet)

        result = server_part(inputs_embeds=h_tilde, attention_mask=attention_mask, labels=labels)
        loss = result.loss if hasattr(result, 'loss') else result['loss']

        n_tokens = (labels != -100).sum().item()
        total_loss += loss.item() * n_tokens
        total_tokens += n_tokens

    return math.exp(total_loss / total_tokens) if total_tokens > 0 else float('inf')


def train_one_run(
    exp_id: str,
    run_id: str,
    args: argparse.Namespace,
    config: dict,
) -> dict:
    """执行一次实验 run，返回最终结果"""
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 构建 logger
    logger = build_experiment_logger(exp_id, run_id)
    start_time = time.time()

    # 模型配置
    vib_cfg = VIBConfig(
        d_input=768, d_hidden=192, d_bottleneck=96,
        d_hidden_dec=256, use_residual_refine=True,
    )

    # 构建客户端和服务器
    client_parts = []
    server_part = None
    server_wrapper = None
    for i in range(N_CLIENTS):
        client_raw, server_raw = build_split_gpt2(
            cut_layer=3, lora_rank=LORA_RANKS[i],
        )
        client_parts.append(ClientWrapper(client_raw, cut_layer=3).to(device))
        if server_part is None:
            server_part = server_raw
            server_wrapper = ServerWrapper(server_part, start_layer=3).to(device)
            server_part = server_wrapper

    # 构建压缩器（支持 ablation_mode）
    compressor = SFLCompressor(
        seq_len=SEQ_LEN, keep_ratio=KEEP_RATIO, vib_cfg=vib_cfg,
        ablation_mode=args.ablation_mode,
    ).to(device)

    # 加载预训练 checkpoint（M3 的 compressor）
    ckpt_path = "./checkpoints/m3_compressor.pt"
    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device)
        compressor.load_state_dict(ckpt['compressor_state_dict'])

    # 数据
    client_loaders = partition_data_dirichlet(
        load_e2e_dataloader(split='train', batch_size=BATCH_SIZE, seq_len=SEQ_LEN),
        num_clients=N_CLIENTS, alpha=0.5,
    )
    val_loader = load_e2e_dataloader(split='validation', batch_size=BATCH_SIZE, seq_len=SEQ_LEN)

    # 总步数
    total_steps = NUM_EPOCHS * N_CLIENTS * (8000 // BATCH_SIZE)

    # 构建 trainer
    trainer = build_trainer(
        compressor, client_parts, server_part, N_CLIENTS, total_steps, exp_id, args
    )

    # 训练循环
    global_step = 0
    best_ppl = float('inf')
    val_ppl_history = []

    for epoch in range(NUM_EPOCHS):
        for client_id in range(N_CLIENTS):
            client_parts[client_id].train()
            server_part.train()
            compressor.train()

            for batch in client_loaders[client_id]:
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['labels'].to(device)

                metrics = trainer.train_step(
                    client_id=client_id,
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )

                # 记录 step 级指标
                logger.log_step({
                    "global_step": global_step,
                    "epoch": epoch,
                    "client_id": client_id,
                    "task_loss": metrics['task_loss'],
                    "vib_mse": metrics['vib_mse'],
                    "vib_kl": metrics['vib_kl'],
                    "beta": metrics.get('beta', args.fixed_beta),
                    "bandwidth_mbps": metrics.get('bandwidth_mbps', 0.0),
                    "shadow_triggered": metrics.get('shadow_triggered', False),
                })

                global_step += 1

        # Epoch 评估
        val_ppl = evaluate_model(client_parts, server_part, compressor, val_loader, device)
        val_ppl_history.append(val_ppl)
        best_ppl = min(best_ppl, val_ppl)

        logger.log_epoch({
            "epoch": epoch,
            "val_ppl": val_ppl,
            "best_ppl": best_ppl,
            "global_step": global_step,
        })

        print(f"  [Epoch {epoch+1}] Val PPL: {val_ppl:.4f} (best: {best_ppl:.4f})")

    # 汇总结果
    elapsed = time.time() - start_time
    summary = {
        "exp_id": exp_id,
        "run_id": run_id,
        "seed": args.seed,
        "config": config,
        "final_ppl": val_ppl_history[-1] if val_ppl_history else float('inf'),
        "best_ppl": best_ppl,
        "val_ppl_history": val_ppl_history,
        "total_steps": global_step,
        "total_time_sec": elapsed,
        "wall_clock_sec": elapsed,
    }

    logger.save_summary(summary)
    print(f"[{exp_id}] Run {run_id} completed in {elapsed:.1f}s. Best PPL: {best_ppl:.4f}")

    return summary


def run_e4_3(args):
    """E4-3: 固定 β 率失真扫描"""
    print(f"\n{'='*60}")
    print(f"E4-3: 固定 β 率失真扫描")
    print(f"{'='*60}")

    results = []
    for beta in E4_3_BETAS:
        for seed in DEFAULT_SEEDS:
            run_id = f"beta{beta}_seed{seed}"
            print(f"\n--- Run: {run_id} ---")

            _args = argparse.Namespace(**vars(args), fixed_beta=beta, seed=seed)
            config = {"beta": beta, "bandwidth": 300, "ablation_mode": "full"}

            result = train_one_run("E4-3", run_id, _args, config)
            results.append(result)

    return results


def run_e4_4(args):
    """E4-4: β-Adaptive vs 固定 β"""
    print(f"\n{'='*60}")
    print(f"E4-4: β-Adaptive vs 固定 β")
    print(f"{'='*60}")

    results = []
    for strategy in E4_4_STRATEGIES:
        for bw in E4_4_BANDWIDTHS:
            for seed in DEFAULT_SEEDS:
                run_id = f"{strategy}_bw{bw}_seed{seed}"
                print(f"\n--- Run: {run_id} ---")

                _args = argparse.Namespace(
                    **vars(args),
                    strategy=strategy,
                    bandwidth=bw,
                    seed=seed,
                )
                config = {"strategy": strategy, "bandwidth": bw, "ablation_mode": "full"}

                result = train_one_run("E4-4", run_id, _args, config)
                results.append(result)

    return results


def run_e4_5(args):
    """E4-5: 影子更新必要性"""
    print(f"\n{'='*60}")
    print(f"E4-5: 影子更新必要性")
    print(f"{'='*60}")

    results = []
    for shadow_strat in E4_5_SHADOW_STRATS:
        for seed in DEFAULT_SEEDS:
            run_id = f"shadow_{shadow_strat}_seed{seed}"
            print(f"\n--- Run: {run_id} ---")

            _args = argparse.Namespace(**vars(args), shadow_strategy=shadow_strat, seed=seed)
            config = {"shadow_strategy": shadow_strat, "beta": 0.1, "bandwidth": 300, "ablation_mode": "full"}

            result = train_one_run("E4-5", run_id, _args, config)
            results.append(result)

    return results


def run_e4_6(args):
    """E4-6: 双阶段消融"""
    print(f"\n{'='*60}")
    print(f"E4-6: 双阶段消融")
    print(f"{'='*60}")

    results = []
    for ablation in E4_6_ABLATIONS:
        for seed in DEFAULT_SEEDS:
            run_id = f"ablation_{ablation}_seed{seed}"
            print(f"\n--- Run: {run_id} ---")

            _args = argparse.Namespace(**vars(args), ablation_mode=ablation, seed=seed)
            config = {"ablation_mode": ablation, "beta": 0.1, "bandwidth": 300}

            result = train_one_run("E4-6", run_id, _args, config)
            results.append(result)

    return results


def main():
    parser = argparse.ArgumentParser(description="E4-3~E4-6 统一实验驱动")
    parser.add_argument("--exp_id", type=str, required=True,
                        choices=["E4-3", "E4-4", "E4-5", "E4-6"],
                        help="实验 ID")
    # Beta 相关
    parser.add_argument("--fixed_beta", type=float, default=0.1,
                        help="固定 beta 值 (E4-3, E4-5, E4-6)")
    # E4-4 相关
    parser.add_argument("--strategy", type=str, default="adaptive",
                        choices=["fixed_0.01", "fixed_0.1", "fixed_0.5", "adaptive"],
                        help="β 策略 (E4-4)")
    parser.add_argument("--bandwidth", type=float, default=300.0,
                        help="带宽 Mbps (E4-4)")
    # E4-5 相关
    parser.add_argument("--shadow_strategy", type=str, default="freq50",
                        choices=["none", "freq50", "freq10"],
                        help="影子更新策略 (E4-5)")
    parser.add_argument("--shadow_freq", type=int, default=50,
                        help="影子更新频率 (默认 50)")
    # E4-6 相关
    parser.add_argument("--ablation_mode", type=str, default="full",
                        choices=["full", "token_only", "vib_only", "none"],
                        help="消融模式 (E4-6)")
    # 通用
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--log_dir", type=str, default="./experiments",
                        help="实验日志目录")
    parser.add_argument("--num_epochs", type=int, default=5, help="训练轮数")

    args = parser.parse_args()

    # 全局配置
    global NUM_EPOCHS
    NUM_EPOCHS = args.num_epochs

    # 根据 exp_id 执行对应实验
    if args.exp_id == "E4-3":
        run_e4_3(args)
    elif args.exp_id == "E4-4":
        run_e4_4(args)
    elif args.exp_id == "E4-5":
        run_e4_5(args)
    elif args.exp_id == "E4-6":
        run_e4_6(args)


if __name__ == "__main__":
    main()
