# ElasticSplit 训练入口
#
# 使用方法:
#   python main.py --config config.yaml
#   python main.py --model_name gpt2 --num_clients 5 --num_rounds 100
#   python main.py --mode single_node --num_clients 3 --frozen_ratio 0.5

import argparse
import logging
import multiprocessing as mp
import os
import sys
import time
from typing import List, Dict, Any, Optional

import torch

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from elastic_split import (
    CentralServer,
    AggregationServer,
    ElasticClient,
    ElasticSplitServer,
    DeviceClassifier
)
from elastic_split.logger import ExperimentLogger

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def parse_args():
    """命令行参数解析"""
    parser = argparse.ArgumentParser(
        description='ElasticSplit 异构设备联邦学习训练',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # ============= 模型配置 =============
    model_group = parser.add_argument_group('模型配置')
    model_group.add_argument('--model_name', type=str, default='gpt2',
                             help='模型名称 (gpt2, gpt2-medium, etc.)')
    model_group.add_argument('--cut_layer', type=int, default=3,
                             help='客户端切割层数 (Client层数)')
    model_group.add_argument('--lora_rank', type=int, default=8,
                             help='LoRA秩')
    model_group.add_argument('--lora_alpha', type=int, default=128,
                             help='LoRA alpha参数')
    model_group.add_argument('--lora_dropout', type=float, default=0.0,
                             help='LoRA dropout率')

    # ============= 服务器配置 =============
    server_group = parser.add_argument_group('服务器配置')
    server_group.add_argument('--aggregation_interval', type=int, default=5,
                              help='聚合间隔 (每多少轮聚合一次)')
    server_group.add_argument('--enable_heterogeneous', action='store_true', default=True,
                              help='启用异构LoRA聚合 (HSplitLoRA)')
    server_group.add_argument('--frozen_buffer_size', type=int, default=4,
                              help='Frozen客户端缓冲区大小')

    # ============= 客户端配置 =============
    client_group = parser.add_argument_group('客户端配置')
    client_group.add_argument('--num_clients', type=int, default=5,
                              help='客户端数量')
    client_group.add_argument('--frozen_ratio', type=float, default=0.4,
                              help='Frozen客户端比例 (0.0-1.0)')
    client_group.add_argument('--local_steps', type=int, default=5,
                              help='每轮本地训练步数')
    client_group.add_argument('--heterogeneous_ranks', type=str, default='4,8,12',
                              help='异构客户端的LoRA秩列表 (逗号分隔)')

    # ============= 训练配置 =============
    train_group = parser.add_argument_group('训练配置')
    train_group.add_argument('--num_rounds', type=int, default=100,
                             help='训练轮数')
    train_group.add_argument('--batch_size', type=int, default=4,
                             help='批次大小')
    train_group.add_argument('--seq_len', type=int, default=128,
                             help='序列长度')
    train_group.add_argument('--learning_rate', type=float, default=5e-5,
                             help='学习率')
    train_group.add_argument('--weight_decay', type=float, default=0.01,
                             help='权重衰减')
    train_group.add_argument('--grad_clip', type=float, default=1.0,
                             help='梯度裁剪阈值')

    # ============= 运行配置 =============
    run_group = parser.add_argument_group('运行配置')
    run_group.add_argument('--mode', type=str, default='single_node_test',
                          choices=['single_node_test', 'distributed'],
                          help='运行模式')
    run_group.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                          help='计算设备')
    run_group.add_argument('--experiment_name', type=str, default='elastic_split_exp',
                          help='实验名称')
    run_group.add_argument('--log_interval', type=int, default=1,
                           help='日志打印间隔')
    run_group.add_argument('--save_interval', type=int, default=10,
                           help='模型保存间隔')
    run_group.add_argument('--seed', type=int, default=42,
                           help='随机种子')

    # ============= 配置文件 =============
    run_group.add_argument('--config', type=str, default=None,
                          help='配置文件路径 (YAML格式)')

    return parser.parse_args()


def load_config_from_file(config_path: str) -> Dict[str, Any]:
    """从YAML文件加载配置"""
    try:
        import yaml
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        logger.info(f"Loaded config from {config_path}")
        return config
    except ImportError:
        logger.warning("PyYAML not installed, ignoring config file")
        return {}
    except FileNotFoundError:
        logger.warning(f"Config file not found: {config_path}")
        return {}


def merge_args_with_config(args, config: Dict) -> argparse.Namespace:
    """将配置文件参数合并到命令行参数"""
    if not config:
        return args

    # 转换配置为argparse格式
    for key, value in config.items():
        key = key.replace('-', '_')
        if not hasattr(args, key):
            setattr(args, key, value)

    return args


def set_seed(seed: int):
    """设置随机种子"""
    import random
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def create_clients(
    num_clients: int,
    frozen_ratio: float,
    model_name: str,
    cut_layer: int,
    heterogeneous_ranks: List[int],
    central_server: Any,
    aggregator: Any,
    device: str
) -> List[ElasticClient]:
    """
    创建客户端列表

    Args:
        num_clients: 客户端数量
        frozen_ratio: Frozen客户端比例
        model_name: 模型名称
        cut_layer: 切割层数
        heterogeneous_ranks: 异构客户端LoRA秩列表
        central_server: CentralServer实例
        aggregator: AggregationServer实例
        device: 设备

    Returns:
        客户端列表
    """
    clients = []
    num_frozen = int(num_clients * frozen_ratio)

    for i in range(num_clients):
        # 确定客户端模式
        is_frozen = i < num_frozen

        # 确定LoRA秩 (异构场景)
        if len(heterogeneous_ranks) > 0 and not is_frozen:
            lora_rank = heterogeneous_ranks[i % len(heterogeneous_ranks)]
        else:
            lora_rank = heterogeneous_ranks[0] if heterogeneous_ranks else 8

        # 创建客户端
        client = ElasticClient(
            client_id=i,
            model_name=model_name,
            device=device,
            split_point=cut_layer,
            lora_rank=lora_rank,
            auto_classify=False,  # 手动指定模式
            central_server=central_server,
            aggregator_server=aggregator
        )

        # 设置模式
        client.mode = 'FROZEN' if is_frozen else 'ACTIVE'

        # 设置本地数据大小 (用于加权聚合)
        # 模拟：每个客户端有 1000-5000 个样本
        import random
        client.set_local_data_size(random.randint(1000, 5000))

        clients.append(client)

    logger.info(f"Created {num_clients} clients: "
                f"{num_frozen} FROZEN, {num_clients - num_frozen} ACTIVE")

    return clients


def generate_dummy_batch(batch_size: int, seq_len: int, vocab_size: int = 50257) -> Dict:
    """生成模拟批次数据"""
    return {
        'input_ids': torch.randint(0, vocab_size, (batch_size, seq_len)),
        'labels': torch.randint(0, vocab_size, (batch_size, seq_len)),
        'attention_mask': torch.ones(batch_size, seq_len)
    }


def run_single_node_test(args):
    """
    单机多进程测试模式

    使用多进程模拟多客户端训练
    """
    logger.info("=" * 60)
    logger.info("Starting Single-Node Test Mode")
    logger.info("=" * 60)

    # 设置随机种子
    set_seed(args.seed)

    # 解析异构ranks
    heterogeneous_ranks = [int(x) for x in args.heterogeneous_ranks.split(',')]

    # 1. 启动Central Server (主进程)
    logger.info("Initializing Central Server...")
    central_server = CentralServer(
        model_name=args.model_name,
        cut_layer=args.cut_layer,
        lora_rank=args.lora_rank,
        device=args.device
    )
    logger.info(f"Central Server: {central_server}")

    # 2. 启动Aggregation Server (主进程)
    logger.info("Initializing Aggregation Server...")
    aggregator = AggregationServer(
        lora_rank=args.lora_rank,
        aggregation_interval=args.aggregation_interval,
        enable_heterogeneous=args.enable_heterogeneous,
        device=args.device
    )
    logger.info(f"Aggregation Server: {aggregator}")

    # 3. 创建ElasticSplitServer封装
    elastic_server = ElasticSplitServer(
        central_server=central_server,
        aggregator_server=aggregator,
        frozen_buffer_size=args.frozen_buffer_size
    )

    # 4. 创建客户端列表
    clients = create_clients(
        num_clients=args.num_clients,
        frozen_ratio=args.frozen_ratio,
        model_name=args.model_name,
        cut_layer=args.cut_layer,
        heterogeneous_ranks=heterogeneous_ranks,
        central_server=central_server,
        aggregator=aggregator,
        device=args.device
    )

    # 5. 初始化客户端模型 (CPU上运行，避免OOM)
    logger.info("Initializing client models...")
    cpu_device = 'cpu'  # 强制使用CPU避免OOM

    for client in clients:
        client.device = cpu_device
        try:
            client.init_model()
            logger.info(f"Client {client.client_id} ({client.mode}) initialized")
        except Exception as e:
            logger.error(f"Client {client.client_id} init failed: {e}")

    # 6. 训练循环
    logger.info("=" * 60)
    logger.info(f"Starting Training: {args.num_rounds} rounds")
    logger.info("=" * 60)

    for round_idx in range(args.num_rounds):
        round_start = time.time()

        # 收集本轮更新
        round_updates = []

        # 所有客户端执行本地训练
        for client in clients:
            # 生成模拟数据
            batch_data = generate_dummy_batch(
                batch_size=args.batch_size,
                seq_len=args.seq_len
            )

            # 本地训练步骤
            try:
                update = client.local_step(batch_data)
                round_updates.append(update)
            except Exception as e:
                logger.error(f"Client {client.client_id} local_step failed: {e}")

        # 7. 发送更新到服务器
        for update in round_updates:
            elastic_server.receive_update(update)

        # 8. 定期聚合
        if (round_idx + 1) % args.aggregation_interval == 0:
            elastic_server.aggregate()

            # Active客户端同步最新LoRA
            for client in clients:
                if client.mode == 'ACTIVE':
                    try:
                        client.sync_global_lora()
                    except Exception as e:
                        logger.error(f"Client {client.client_id} sync failed: {e}")

        # 9. 强制刷新Frozen缓冲区
        elastic_server.flush_frozen_buffer()

        # 打印日志
        round_time = time.time() - round_start
        if (round_idx + 1) % args.log_interval == 0:
            stats = elastic_server.get_statistics()
            logger.info(
                f"Round {round_idx + 1}/{args.num_rounds} | "
                f"Time: {round_time:.2f}s | "
                f"Version: {stats.get('aggregator', {}).get('current_version', 0)} | "
                f"Central Loss: {stats.get('central_server', {}).get('average_loss', 0):.4f}"
            )

    # 10. 结束：确保所有Frozen更新处理完毕
    logger.info("Training completed, flushing remaining updates...")
    elastic_server.flush_frozen_buffer()

    # 11. 打印最终统计
    logger.info("=" * 60)
    logger.info("Final Statistics")
    logger.info("=" * 60)
    stats = elastic_server.get_statistics()
    logger.info(f"Central Server: {stats.get('central_server', {})}")
    logger.info(f"Aggregation Server: {stats.get('aggregator', {})}")

    return elastic_server, clients


def run_distributed(args):
    """
    分布式模式 (预留接口)

    实际分布式训练需要在多台机器上运行
    """
    logger.info("Distributed mode not yet implemented")
    logger.info("Please use single_node_test mode for now")
    return None, None


def main():
    """主函数"""
    args = parse_args()

    # 加载配置文件
    if args.config:
        config = load_config_from_file(args.config)
        args = merge_args_with_config(args, config)

    # 打印配置
    logger.info("ElasticSplit Training Configuration:")
    for arg in vars(args):
        logger.info(f"  {arg}: {getattr(args, arg)}")

    # 根据模式运行
    if args.mode == 'single_node_test':
        run_single_node_test(args)
    elif args.mode == 'distributed':
        run_distributed(args)
    else:
        logger.error(f"Unknown mode: {args.mode}")
        sys.exit(1)

    logger.info("ElasticSplit Training Finished Successfully!")


if __name__ == '__main__':
    # Windows下多进程支持
    mp.set_start_method('spawn', force=True)
    main()
