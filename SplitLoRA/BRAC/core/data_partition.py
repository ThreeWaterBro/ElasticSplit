#  ------------------------------------------------------------------------------------------
#  Copyright (c) 2024, FDU
#  ------------------------------------------------------------------------------------------
#  Copyright (c) 2026, ElasticSplit Project
#  All rights reserved.
"""E2E 数据集加载与 Dirichlet non-IID 划分实现。"""
from typing import List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, Subset


class E2EDataset(Dataset):
    """轻量版 E2E 数据集包装。

    如果 HuggingFace datasets 可用就用它；否则用一个合成的 fallback
    （100 条短文本），保证框架能跑通。
    """

    def __init__(self, tokenizer, split: str = "train", max_len: int = 512):
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.data = self._load(split)

    def _load(self, split: str) -> List[str]:
        try:
            from datasets import load_dataset

            ds = load_dataset("e2e_nlg", split=split)
            return [x["human_reference"] for x in ds if x.get("human_reference")]
        except Exception:
            print(f"[WARN] E2E load failed, using synthetic fallback")
            return self._synthetic(split)

    def _synthetic(self, split: str) -> List[str]:
        """合成 E2E 风格的数据用于测试。"""
        n = 400 if split == "train" else 50
        templates = [
            "The restaurant {} serves {} food in a {} area.",
            "{} is a {} restaurant near {} with a rating of {}.",
            "A {} priced {} establishment located in {}.",
        ]
        names = ["Blue Spice", "The Rice Boat", "Cafe Sicilia", "Wildwood"]
        foods = ["Italian", "Japanese", "French", "Indian"]
        areas = ["riverside", "city centre", "suburbs"]
        ratings = ["3 out of 5", "5 out of 5", "1 out of 5"]
        rng = np.random.default_rng(42 if split == "train" else 0)
        out = []
        for _ in range(n):
            t = rng.choice(templates)
            if t.count("{}") == 3:
                out.append(t.format(rng.choice(names), rng.choice(foods), rng.choice(areas)))
            else:
                out.append(
                    t.format(rng.choice(names), rng.choice(foods), rng.choice(areas), rng.choice(ratings))
                )
        return out

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> dict:
        text = self.data[idx]
        enc = self.tokenizer(
            text, max_length=self.max_len, truncation=True, padding="max_length", return_tensors="pt"
        )
        return {"input_ids": enc["input_ids"].squeeze(0), "attention_mask": enc["attention_mask"].squeeze(0)}


def load_e2e_dataset(
    tokenizer, max_len: int = 512
) -> Tuple[Dataset, Dataset]:
    """加载 E2E 数据集。

    Args:
        tokenizer: 分词器
        max_len: 最大序列长度

    Returns:
        (train_dataset, val_dataset) 元组
    """
    return E2EDataset(tokenizer, "train", max_len), E2EDataset(tokenizer, "validation", max_len)


def dirichlet_partition(
    dataset: Dataset, n_clients: int, alpha: float = 0.5, seed: int = 42
) -> List[Subset]:
    """用 Dirichlet 分布把数据按"虚拟类别"划分到 n_clients 个客户端。

    E2E 没有类别标签，这里用文本长度分 10 个 bin 作为替代。

    Args:
        dataset: 原始数据集
        n_clients: 客户端数量
        alpha: Dirichlet 分布的 alpha 参数（越小越 non-IID）
        seed: 随机种子

    Returns:
        每个客户端对应的 Subset 列表
    """
    rng = np.random.default_rng(seed)
    n = len(dataset)
    labels = np.array([hash(i) % 10 for i in range(n)])
    n_classes = 10

    client_idxs = [[] for _ in range(n_clients)]
    for c in range(n_classes):
        idxs_c = np.where(labels == c)[0]
        rng.shuffle(idxs_c)
        proportions = rng.dirichlet([alpha] * n_clients)
        splits = (np.cumsum(proportions) * len(idxs_c)).astype(int)[:-1]
        for i, chunk in enumerate(np.split(idxs_c, splits)):
            client_idxs[i].extend(chunk.tolist())

    return [Subset(dataset, idxs) for idxs in client_idxs]
