#  ------------------------------------------------------------------------------------------
#  Copyright (c) 2026, ElasticSplit Project
#  All rights reserved.
"""重要性评分器：基于梯度的通道重要性估计。"""
from typing import Callable, Dict, Optional

import torch


class ImportanceScorer:
    """梯度基重要性评分器。

    维护每个 (client, layer, module) 的重要性分数，
    基于 Θ ∝ |grad ⊙ param| 的和。
    """

    def __init__(
        self,
        total_rounds: int = 100,
        cost_fn: Optional[Callable] = None,
        use_momentum: bool = True,
        momentum: float = 0.9,
    ):
        """初始化重要性评分器。

        Args:
            total_rounds: 总训练轮数
            cost_fn: 成本函数，默认使用常数 6e6
            use_momentum: 是否使用动量平滑
            momentum: 动量因子
        """
        self.total_rounds = total_rounds
        self.cost_fn = cost_fn if cost_fn else lambda k: 6e6
        self.use_momentum = use_momentum
        self.momentum = momentum
        self.scores: Dict[str, float] = {}
        self._initialized = False

    def key(self, client_id: Optional[int], layer: int, module: str) -> str:
        """生成唯一键。

        Args:
            client_id: 客户端 ID，None 表示服务器
            layer: 层索引
            module: 模块名 (q/k/v/o)

        Returns:
            唯一键字符串
        """
        if client_id is None:
            return f"server_layer{layer}_{module}"
        return f"client{client_id}_layer{layer}_{module}"

    def update(self, round_idx: int, grads: Dict[str, torch.Tensor], params: Dict[str, torch.Tensor]) -> None:
        """更新重要性分数。

        Args:
            round_idx: 当前轮次
            grads: 梯度字典
            params: 参数字典
        """
        new_scores = {}
        for key in grads:
            g = grads[key]
            p = params.get(key, torch.zeros_like(g))
            score = torch.abs(g * p).sum().item()
            new_scores[key] = score

        if self.use_momentum and self._initialized:
            for key in new_scores:
                if key in self.scores:
                    new_scores[key] = self.momentum * self.scores[key] + (1 - self.momentum) * new_scores[key]

        self.scores.update(new_scores)
        self._initialized = True

    def get_score(self, key: str) -> float:
        """获取指定键的重要性分数。

        Args:
            key: 键字符串

        Returns:
            重要性分数，默认为 0.0
        """
        return self.scores.get(key, 0.0)

    def get_layer_scores(self, layer: int, module: str) -> Dict[int, float]:
        """获取某层所有客户端的分数。

        Args:
            layer: 层索引
            module: 模块名

        Returns:
            {client_id: score} 字典
        """
        result = {}
        for client_id in range(10):
            key = self.key(client_id, layer, module)
            if key in self.scores:
                result[client_id] = self.scores[key]
        return result

    def global_score(
        self,
        mu_list: list,
        R_client: list,
        R_server: dict,
        budgets: list,
    ) -> float:
        """计算全局重要性分数（用于判断收敛）。

        Args:
            mu_list: 每客户端分割点列表
            R_client: 每客户端秩配置
            R_server: 服务器秩配置
            budgets: 客户端预算列表

        Returns:
            全局重要性分数
        """
        total_score = 0.0
        n_clients = len(mu_list)
        for n in range(n_clients):
            for layer in range(mu_list[n]):
                for m in ["q", "k", "v", "o"]:
                    key = self.key(n, layer, m)
                    total_score += self.get_score(key)
        return total_score / max(n_clients, 1)
