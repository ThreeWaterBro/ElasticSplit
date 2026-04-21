#  ------------------------------------------------------------------------------------------
#  Copyright (c) 2024, FDU
#  ------------------------------------------------------------------------------------------
#  Copyright (c) 2026, ElasticSplit Project
#  All rights reserved.
"""轻量档 SFL 训练引擎。

设计决策（对应审查 §5.2）：
1. 单卡串行模拟：所有客户端在同一 GPU 上轮流跑，不做多进程
2. 激活值：在 Client FP 结束后用 Python 引用直接传给 Server，不做序列化
3. T_s^AF：不做真实额外前向，服务器只跑 [min_mu, L) 的层，
   然后用浅分割客户端的激活值做广播对齐
4. 聚合：每 aggregation_period 轮在 round 结束时调用
"""
from typing import Dict, List, Optional

import copy

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import GPT2LMHeadModel, GPT2Tokenizer

from core.split_model import ClientPart, ServerPart, split_gpt2, LORA_TARGETS
from core.data_partition import load_e2e_dataset, dirichlet_partition


class SFLTrainer:
    """Split Federated Learning 训练器。"""

    def __init__(
        self,
        model_name: str = "gpt2",
        n_clients: int = 5,
        budgets: Optional[Dict] = None,
        calib: Optional[Dict] = None,
        device: str = "cuda",
        batch_size: int = 8,
        lr: float = 2e-4,
        local_steps: int = 50,
        seq_len: int = 512,
    ):
        """初始化 SFL 训练器。

        Args:
            model_name: 模型名称
            n_clients: 客户端数量
            budgets: 客户端资源预算
            calib: 校准参数
            device: 设备
            batch_size: 批大小
            lr: 学习率
            local_steps: 本地步数
            seq_len: 序列长度
        """
        self.device = device if torch.cuda.is_available() else "cpu"
        self.n_clients = n_clients
        self.budgets = budgets
        self.calib = calib
        self.batch_size = batch_size
        self.lr = lr
        self.local_steps = local_steps

        self.tokenizer = GPT2Tokenizer.from_pretrained(model_name)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.base_model = GPT2LMHeadModel.from_pretrained(model_name)
        self.L = self.base_model.config.n_layer
        self.hidden = self.base_model.config.hidden_size

        train_ds, val_ds = load_e2e_dataset(self.tokenizer, seq_len)
        self.client_datasets = dirichlet_partition(train_ds, n_clients)
        self.val_loader = DataLoader(val_ds, batch_size=batch_size)
        self.client_loaders = [
            DataLoader(cs, batch_size=batch_size, shuffle=True, drop_last=True)
            for cs in self.client_datasets
        ]
        self.client_iters = [iter(l) for l in self.client_loaders]

        self.clients: List[ClientPart] = []
        self.server: Optional[ServerPart] = None
        self.client_opts: List[torch.optim.Optimizer] = []
        self.server_opt: Optional[torch.optim.Optimizer] = None
        self.config: Optional[object] = None

        self.last_grads: Dict[str, torch.Tensor] = {}
        self.last_params: Dict[str, torch.Tensor] = {}

    def apply_config(self, config) -> None:
        """根据 config 切模型、设定各层 LoRA 秩。

        Args:
            config: Configuration 对象，包含 mu（切分点）和 R_client/R_server（秩配置）
        """
        self.config = config
        self.clients.clear()
        self.client_opts.clear()

        for n in range(self.n_clients):
            ranks_layer = self._expand_ranks(config.R_client[n], upto=config.mu[n])
            client_n, _ = split_gpt2(
                copy.deepcopy(self.base_model), config.mu[n], ranks_layer, {}
            )
            client_n.to(self.device)
            self.clients.append(client_n)
            opt = torch.optim.AdamW(
                [p for p in client_n.parameters() if p.requires_grad], lr=self.lr, weight_decay=0.01
            )
            self.client_opts.append(opt)

        mu_max = max(config.mu)
        ranks_server = self._expand_ranks(config.R_server, from_layer=mu_max, upto=self.L)
        _, self.server = split_gpt2(copy.deepcopy(self.base_model), mu_max, {}, ranks_server)
        self.server.to(self.device)
        self.server_opt = torch.optim.AdamW(
            [p for p in self.server.parameters() if p.requires_grad], lr=self.lr, weight_decay=0.01
        )

    def _expand_ranks(
        self, R_dict: Dict[str, int], upto: Optional[int] = None, from_layer: int = 0
    ) -> Dict[int, Dict[str, int]]:
        """展开 R_dict 为 per-layer 格式。

        Args:
            R_dict: 原始格式 {"layer{L}_{m}": rank, ...}
            upto: 截止层（不含）
            from_layer: 起始层

        Returns:
            展开后的格式 {layer_idx: {"q": rank, ...}, ...}
        """
        out = {}
        for key, r in R_dict.items():
            parts = key.split("_")
            if len(parts) != 2 or not parts[0].startswith("layer"):
                continue
            layer = int(parts[0][5:])
            m = parts[1]
            if upto is not None and layer >= upto:
                continue
            if layer < from_layer:
                continue
            out.setdefault(layer, {})[m] = r
        return out

    def train_round(self, round_idx: int) -> Dict:
        """执行一轮训练（所有客户端串行）。

        Args:
            round_idx: 当前轮次索引

        Returns:
            训练结果字典，包含 client_losses, round_loss, grads, params, timing
        """
        client_losses = []
        grads_snapshot, params_snapshot = {}, {}

        for step in range(self.local_steps):
            for n in range(self.n_clients):
                try:
                    batch = next(self.client_iters[n])
                except StopIteration:
                    self.client_iters[n] = iter(self.client_loaders[n])
                    batch = next(self.client_iters[n])

                input_ids = batch["input_ids"].to(self.device)

                act = self.clients[n](input_ids)

                mu_max = max(self.config.mu)
                if self.config.mu[n] < mu_max:
                    pass

                out = self.server(act, start_layer=mu_max, labels=input_ids)
                loss = out["loss"]

                self.client_opts[n].zero_grad()
                self.server_opt.zero_grad()
                loss.backward()
                self.client_opts[n].step()
                self.server_opt.step()

                client_losses.append(loss.item())

                if step == self.local_steps - 1:
                    for layer_idx, block in enumerate(self.clients[n].blocks):
                        for m in LORA_TARGETS:
                            lora = block.loras[m]
                            if lora.rank == 0:
                                continue
                            key = f"client{n}_layer{layer_idx}_{m}"
                            if lora._A.grad is not None:
                                grads_snapshot[key] = lora._A.grad.detach().clone()
                                params_snapshot[key] = lora._A.detach().clone()

        self.last_grads = grads_snapshot
        self.last_params = params_snapshot

        round_loss = sum(client_losses) / max(len(client_losses), 1)
        return {
            "client_losses": client_losses,
            "round_loss": round_loss,
            "grads": grads_snapshot,
            "params": params_snapshot,
            "timing": {},
        }

    @torch.no_grad()
    def evaluate(self) -> float:
        """评估验证集 PPL。

        Returns:
            验证集 PPL 值
        """
        if not self.clients:
            return float("inf")
        client_0 = self.clients[0]
        client_0.eval()
        self.server.eval()
        losses = []
        for batch in self.val_loader:
            input_ids = batch["input_ids"].to(self.device)
            act = client_0(input_ids)
            out = self.server(act, start_layer=max(self.config.mu), labels=input_ids)
            if out["loss"] is not None:
                losses.append(out["loss"].item())
        client_0.train()
        self.server.train()
        import math

        return float(math.exp(np.mean(losses))) if losses else float("inf")

    def aggregate(self, method: str = "stacking") -> None:
        """对每层每个 LoRA 矩阵做跨客户端聚合。

        Args:
            method: 聚合方法，"stacking" 或 "zeropad"
        """
        min_mu = min(self.config.mu)
        for layer_idx in range(min_mu):
            for m in LORA_TARGETS:
                A_list, B_list, ranks = [], [], []
                for n in range(self.n_clients):
                    lora = self.clients[n].blocks[layer_idx].loras[m]
                    if lora.rank > 0:
                        A_list.append(lora.A.detach().cpu())
                        B_list.append(lora.B.detach().cpu())
                        ranks.append(lora.rank)
                if not A_list:
                    continue

                if method == "stacking":
                    try:
                        from execution.aggregator_stacking import stack_aggregate, svd_truncate_and_dispatch

                        A_g, B_g = stack_aggregate(A_list, B_list)
                        new_pairs = svd_truncate_and_dispatch(A_g, B_g, ranks)
                    except ImportError:
                        continue
                else:
                    try:
                        from execution.aggregator_zeropad import zeropad_fedavg, zeropad_dispatch

                        max_r = max(ranks)
                        A_avg, B_avg = zeropad_fedavg(
                            A_list, B_list, max_r, [1.0 / len(ranks)] * len(ranks)
                        )
                        new_pairs = zeropad_dispatch(A_avg, B_avg, ranks)
                    except ImportError:
                        continue

                for n, (A_new, B_new) in enumerate(new_pairs):
                    lora = self.clients[n].blocks[layer_idx].loras[m]
                    if lora._A is not None:
                        lora._A.data.copy_(A_new.to(self.device))
                        lora._B.data.copy_(B_new.to(self.device))

    def get_lora_matrices(
        self, layer_idx: int = 0, m: str = "q"
    ) -> tuple:
        """获取所有客户端的 LoRA 矩阵。

        Args:
            layer_idx: 层索引
            m: LoRA 目标 (q/k/v/o)

        Returns:
            (A_list, B_list) 元组
        """
        A_list, B_list = [], []
        for n in range(self.n_clients):
            lora = self.clients[n].blocks[layer_idx].loras[m]
            if lora.rank > 0:
                A_list.append(lora.A.detach().cpu())
                B_list.append(lora.B.detach().cpu())
        return A_list, B_list
