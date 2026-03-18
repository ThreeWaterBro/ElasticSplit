#  ------------------------------------------------------------------------------------------
#  ElasticSplit Central Server 模块
#  功能: 负责Additional Forward、损失计算、反向传播
#  ------------------------------------------------------------------------------------------

"""
Central Server 模块

职责:
1. 部署服务器端子模型 (后9层 + LM Head)
2. 接收Client Server的激活值，执行Additional Forward
3. 计算损失并反向传播，更新服务器端LoRA适配器
4. 将梯度回传给Client Server

注意: Central Server不参与聚合，仅负责训练计算

Reference:
    SplitLoRA论文第III节"Split Learning with LoRA"
    gpt2_ft_sfl.py:468-472
"""

import os
import sys
import time
import copy
from typing import Dict, List, Optional, Any, Tuple
import logging

import torch
import torch.nn as nn
import torch.nn.functional as F

# 添加examples/src到路径
src_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'examples', 'src')
if src_path not in sys.path:
    sys.path.insert(0, src_path)


class CentralServer:
    """
    ElasticSplit Central Server

    职责:
    1. 部署服务器端子模型 (后9层 + LM Head)
    2. 接收Client Server的激活值，执行Additional Forward
    3. 计算损失并反向传播，更新服务器端LoRA适配器
    4. 将梯度回传给Client Server

    注意: Central Server不参与聚合，仅负责训练计算

    Attributes:
        cut_layer: 切割层索引 (Client层数)
        device: 设备
        model: 服务器端模型 (GPT2LMModel_Server)
    """

    def __init__(
        self,
        model_name: str = "gpt2",
        cut_layer: int = 3,
        lora_rank: int = 8,
        device: Optional[str] = None
    ):
        """
        初始化Central Server

        Args:
            model_name: 模型名称
            cut_layer: 切割层索引 (Client层数)
            lora_rank: LoRA秩
            device: 设备 (默认自动选择)
        """
        self.cut_layer = cut_layer
        self.lora_rank = lora_rank
        self.model_name = model_name
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')

        # 日志
        self.logger = logging.getLogger(__name__)

        # 初始化模型
        self.model: Optional[nn.Module] = None
        self.transformer_server: Optional[nn.Module] = None
        self._init_model()

        # 优化器
        self.optimizer: Optional[torch.optim.Optimizer] = None
        self._init_optimizer()

        # 统计信息
        self.total_requests = 0
        self.total_loss = 0.0

    def _init_model(self):
        """初始化服务器端模型 (复用GPT2LMModel_Server)"""
        try:
            from splitmodel import GPT2LMModel_Server, GPT2Config

            config = GPT2Config(
                vocab_size_or_config_json_file=50257,
                n_positions=1024,
                n_ctx=1024,
                n_embd=768,
                n_layer=12,
                n_head=12,
                lora_attn_dim=self.lora_rank,
                lora_attn_alpha=128,
                lora_dropout=0.0
            )

            # 使用GPT2LMModel_Server
            self.model = GPT2LMModel_Server(config, cut_layer=self.cut_layer)
            self.model.to(self.device)

            # 提取transformer_Server
            if hasattr(self.model, 'transformer_Server'):
                self.transformer_server = self.model.transformer_Server

            # 冻结非LoRA参数，只训练LoRA
            try:
                import loralib as lora
                lora.mark_only_lora_as_trainable(self.model)
            except ImportError:
                self.logger.warning("loralib not installed, skipping LoRA setup")

            self.logger.info(f"Central Server model initialized on {self.device}")

        except ImportError as e:
            self.logger.error(f"Failed to import splitmodel: {e}")
            # 回退到简化实现
            self._init_fallback_model()

    def _init_fallback_model(self):
        """初始化简化模型 (当splitmodel不可用时)"""
        self.model = nn.Sequential(
            nn.Linear(768, 768),
            nn.ReLU(),
            nn.Linear(768, 50257)
        ).to(self.device)
        self.transformer_server = self.model

    def _init_optimizer(self):
        """初始化优化器"""
        if self.model is not None:
            self.optimizer = torch.optim.AdamW(
                filter(lambda p: p.requires_grad, self.model.parameters()),
                lr=5e-5,
                weight_decay=0.01
            )

    def process_client_request(
        self,
        hidden_states: torch.Tensor,
        presents: Optional[List] = None,
        input_shape: Tuple[int, ...] = None,
        labels: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        client_layer_count: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        处理Client Server的请求

        Args:
            hidden_states: Client传回的hidden states
            presents: past key values (可选)
            input_shape: 输入形状
            labels: 标签 (可选)
            attention_mask: 注意力掩码 (可选)
            client_layer_count: 客户端层数 (用于Additional Forward)

        Returns:
            response: {
                'grad_to_client': Tensor,  # 给Client的梯度
                'loss': float,             # 损失值
                'status': str
            }

        Reference:
            gpt2_ft_sfl.py:468-472
        """
        self.total_requests += 1
        start_time = time.time()

        # 移动到设备
        hidden_states = hidden_states.to(self.device)
        if labels is not None:
            labels = labels.to(self.device)

        try:
            # 确保hidden_states需要梯度（用于提取回传给Client的梯度）
            hidden_states.requires_grad_(True)

            # 1. Additional Forward
            hidden_states_server, presents_server = self.additional_forward(
                hidden_states,
                presents or [],
                input_shape or hidden_states.shape[:2],
                client_layer_count
            )

            # 2. 计算损失
            loss = self._compute_loss(hidden_states_server, labels, attention_mask)

            # 3. 反向传播
            self.optimizer.zero_grad()
            loss.backward(retain_graph=True)

            # 4. 提取给Client的梯度 (hidden_states的梯度)
            grad_to_client = None
            if hidden_states.grad is not None:
                grad_to_client = hidden_states.grad.clone().detach().cpu()
            else:
                # 如果grad为None，可能是计算图断开，需要报错或处理
                self.logger.warning(
                    "hidden_states.grad is None, check computation graph. "
                    "This may indicate the forward pass did not properly enable gradients."
                )

            # 5. 更新服务器端LoRA
            self.optimizer.step()

            # 统计
            self.total_loss += loss.item()

            return {
                'grad_to_client': grad_to_client,
                'loss': loss.item(),
                'status': 'success',
                'processing_time_ms': (time.time() - start_time) * 1000
            }

        except Exception as e:
            self.logger.error(f"Error processing client request: {e}")
            return {
                'grad_to_client': None,
                'loss': 0.0,
                'status': f'error: {str(e)}',
                'processing_time_ms': (time.time() - start_time) * 1000
            }

    def additional_forward(
        self,
        hidden_states: torch.Tensor,
        presents: List,
        input_shape: Tuple[int, ...],
        client_layer_count: Optional[int] = None
    ) -> Tuple[torch.Tensor, List]:
        """
        Additional Forward: 从Client的切割点继续前向传播

        复用GPT2LMModel_Server的forward方法

        Args:
            hidden_states: Client传回的hidden states
            presents: past key values
            input_shape: 输入形状
            client_layer_count: 客户端层数

        Returns:
            (hidden_states_server, presents_server)

        Reference:
            splitmodel.py:345-350
            gpt2_ft_sfl.py:470-472
        """
        if self.transformer_server is not None:
            hidden_states_server, presents_server = self.transformer_server(
                hidden_states,
                presents,
                input_shape,
                client_layer_count=client_layer_count or self.cut_layer
            )
        else:
            # Fallback实现
            hidden_states_server = self.model(hidden_states)
            presents_server = []

        return hidden_states_server, presents_server

    def _compute_loss(
        self,
        hidden_states: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        计算损失

        Args:
            hidden_states: 服务器端hidden states
            labels: 标签
            attention_mask: 注意力掩码

        Returns:
            loss: 损失值
        """
        # 使用lm_head计算logits
        if hasattr(self.model, 'lm_head'):
            lm_logits = self.model.lm_head(hidden_states)
        else:
            # Fallback: 简单的线性层
            lm_logits = hidden_states @ hidden_states.mean(dim=-1, keepdim=True).t()

        if labels is not None:
            # 计算next-token预测损失
            shift_logits = lm_logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()

            loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
            loss = loss_fct(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1)
            )
        else:
            # 简化损失 (仅用于FROZEN模式)
            loss = hidden_states.mean()

        return loss

    def set_base_model(self, model: nn.Module):
        """
        设置基础模型

        Args:
            model: 基础模型
        """
        self.model = model
        if hasattr(model, 'transformer_Server'):
            self.transformer_server = model.transformer_Server
        self._init_optimizer()

    def get_lora_state(self) -> Dict:
        """获取LoRA状态字典 (供调试使用)"""
        if self.model is None:
            return {}

        try:
            import loralib as lora
            return lora.lora_state_dict(self.model)
        except ImportError:
            return {}

    def load_lora_state(self, lora_state: Dict[str, torch.Tensor]):
        """
        从Aggregation Server加载聚合后的LoRA状态
        用于同步全局LoRA到Central Server的基础模型

        Args:
            lora_state: LoRA状态字典
        """
        if self.model is None:
            self.logger.warning("Cannot load LoRA state: model is None")
            return

        if not lora_state:
            self.logger.warning("Empty LoRA state provided")
            return

        try:
            # 仅加载LoRA参数，保持其他参数不变
            current_state = self.model.state_dict()

            # 键名适配（处理可能的命名差异）
            adapted_state = {}
            unmatched_keys = []

            for key, value in lora_state.items():
                matched = False

                # 1. 直接匹配
                if key in current_state:
                    if current_state[key].shape == value.shape:
                        adapted_state[key] = value
                        matched = True
                    else:
                        self.logger.warning(
                            f"Shape mismatch for {key}: "
                            f"expected {current_state[key].shape}, got {value.shape}"
                        )
                        continue

                if matched:
                    continue

                # 2. 尝试添加/移除前缀的多种组合
                possible_keys = [
                    key.replace('transformer.', 'transformer_Server.'),
                    key.replace('transformer_Server.', 'transformer.'),
                    f'transformer_Server.{key}',
                    f'transformer.{key}'
                ]

                # 3. 处理 layer_X 格式的多种可能
                if key.startswith('layer_'):
                    parts = key.split('.')
                    if len(parts) >= 2:
                        layer_num = parts[0].replace('layer_', '')
                        rest = '.'.join(parts[1:])
                        # 尝试多种格式
                        possible_keys.extend([
                            f'transformer.h.{layer_num}.{rest}',
                            f'transformer_Server.h.{layer_num}.{rest}',
                            f'h.{layer_num}.{rest}',
                            f'transformer.h.{layer_num}.attn.c_attn.{rest}',
                            f'transformer_Server.h.{layer_num}.attn.c_attn.{rest}'
                        ])

                # 尝试所有可能的键
                for pk in possible_keys:
                    if pk in current_state:
                        if current_state[pk].shape == value.shape:
                            adapted_state[pk] = value
                            matched = True
                            break
                        else:
                            self.logger.debug(
                                f"Shape mismatch for {pk}: "
                                f"expected {current_state[pk].shape}, got {value.shape}"
                            )

                if not matched:
                    unmatched_keys.append(key)

            # 加载适配后的状态
            if adapted_state:
                self.model.load_state_dict(adapted_state, strict=False)
                self.logger.info(
                    f"Loaded {len(adapted_state)} LoRA parameters from aggregator "
                    f"(unmatched: {len(unmatched_keys)})"
                )
                if unmatched_keys:
                    self.logger.debug(f"Unmatched keys: {unmatched_keys[:5]}...")
            else:
                self.logger.warning(
                    f"No matching LoRA parameters found to load. "
                    f"Unmatched keys: {unmatched_keys[:5]}..."
                )

        except Exception as e:
            self.logger.error(f"Failed to load LoRA state: {e}")

    def get_statistics(self) -> Dict[str, Any]:
        """获取统计信息"""
        avg_loss = self.total_loss / self.total_requests if self.total_requests > 0 else 0.0
        return {
            'total_requests': self.total_requests,
            'average_loss': avg_loss,
            'device': str(self.device),
            'cut_layer': self.cut_layer,
            'lora_rank': self.lora_rank
        }

    def __repr__(self) -> str:
        return f"CentralServer(cut_layer={self.cut_layer}, lora_rank={self.lora_rank}, device={self.device})"
