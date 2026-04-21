#  ------------------------------------------------------------------------------------------
#  Copyright (c) 2026, ElasticSplit Project
#  All rights reserved.
"""适配器：将 BRAC/PHASE1 接口适配为 SFLCompressor 期望的格式。"""
from typing import List, Tuple

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import GPT2LMHeadModel, GPT2Tokenizer

from core.split_model import ClientPart, ServerPart, split_gpt2
from core.data_partition import load_e2e_dataset, dirichlet_partition


class E2EDatasetWithLabels(Dataset):
    """E2E 数据集包装，自动生成 labels（shifted input_ids）。"""

    def __init__(self, base_dataset: Dataset, tokenizer: GPT2Tokenizer):
        self.base_dataset = base_dataset
        self.tokenizer = tokenizer

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, idx: int) -> dict:
        """获取单个样本。

        Note: idx 可能是 Subset 传入的原始索引。
        """
        item = self.base_dataset[idx]
        input_ids = item["input_ids"]
        attention_mask = item["attention_mask"]

        # labels = input_ids shifted by 1 (next token prediction)
        labels = input_ids.clone()
        # PAD/EOS 之后的部分设为 -100（忽略）
        labels[labels == self.tokenizer.pad_token_id] = -100
        labels[labels == self.tokenizer.eos_token_id] = -100

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


def build_split_gpt2(
    cut_layer: int,
    lora_rank: int,
    model_name: str = "gpt2",
) -> Tuple[ClientPart, ServerPart]:
    """构建切分的 GPT-2 模型。

    这是 m3_sfl_training.py 期望的接口，与我们的 split_gpt2 对齐。

    Args:
        cut_layer: 切分点（客户端负责的层数）
        lora_rank: 所有层的统一 LoRA 秩

    Returns:
        (client_part, server_part) 元组
    """
    model = GPT2LMHeadModel.from_pretrained(model_name)
    hidden = model.config.hidden_size
    L = model.config.n_layer

    # 客户端秩配置：所有层都用相同秩
    ranks_client = {
        i: {"q": lora_rank, "k": lora_rank, "v": lora_rank, "o": lora_rank}
        for i in range(cut_layer)
    }
    # 服务器秩配置
    ranks_server = {
        i: {"q": lora_rank, "k": lora_rank, "v": lora_rank, "o": lora_rank}
        for i in range(cut_layer, L)
    }

    client, server = split_gpt2(model, cut_layer, ranks_client, ranks_server)
    return client, server


def load_e2e_dataloader(
    split: str = "train",
    batch_size: int = 8,
    seq_len: int = 512,
) -> DataLoader:
    """加载 E2E DataLoader。

    Args:
        split: 数据集划分 ('train' 或 'validation')
        batch_size: 批大小
        seq_len: 序列长度

    Returns:
        DataLoader 对象（包含 input_ids, attention_mask, labels）
    """
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token

    train_ds, val_ds = load_e2e_dataset(tokenizer, seq_len)
    base_dataset = train_ds if split == "train" else val_ds

    # 包装为带 labels 的版本
    labeled_ds = E2EDatasetWithLabels(base_dataset, tokenizer)

    return DataLoader(
        labeled_ds,
        batch_size=batch_size,
        shuffle=(split == "train"),
        drop_last=(split == "train"),
    )


def partition_data_dirichlet(
    dataloader: DataLoader,
    num_clients: int,
    alpha: float = 0.5,
) -> List[DataLoader]:
    """按 Dirichlet 分布划分数据集到多个客户端。

    Args:
        dataloader: 原始 DataLoader（包含 E2EDatasetWithLabels）
        num_clients: 客户端数量
        alpha: Dirichlet alpha 参数（越小越 non-IID）

    Returns:
        每个客户端对应的 DataLoader 列表
    """
    dataset = dataloader.dataset  # 这是 E2EDatasetWithLabels
    subsets = dirichlet_partition(dataset.base_dataset, num_clients, alpha)

    # 为每个 subset 创建新的带 labels 的数据集
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token

    client_loaders = []
    for subset in subsets:
        labeled_subset = E2EDatasetWithLabels(subset, tokenizer)
        client_loaders.append(
            DataLoader(
                labeled_subset,
                batch_size=dataloader.batch_size,
                shuffle=True,
            )
        )

    return client_loaders
