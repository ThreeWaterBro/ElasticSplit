#  ------------------------------------------------------------------------------------------
#  ElasticSplit 双模客户端模块
#  功能: ElasticClient支持FROZEN/ACTIVE模式切换，实现异构设备联邦学习
#  ------------------------------------------------------------------------------------------

"""
双模客户端模块

ElasticClient支持两种模式:
- FROZEN模式: 设备端模型冻结，仅执行前向传播，输出激活值
- ACTIVE模式: 设备端模型参与训练，执行LoRA微调

功能:
- 静态分级：启动时判定FROZEN/ACTIVE模式
- 量化加载：根据模式选择8bit/4bit量化
- LoRA同步：Active模式训练前同步最新版本
- 激活值量化：Frozen模式上传前量化激活值
"""

import torch
import torch.nn as nn
from typing import Dict, Any, Optional, Tuple
import time

from .quantization import (
    get_quantization_config,
    quantize_activations,
    dequantize_activations,
    ActivationQuantizer
)
from .device_classifier import DeviceClassifier
from .model_adapter import ModelAdapter
from .logger import ClientUpdateLog


class ElasticClient:
    """
    ElasticSplit双模客户端

    Attributes:
        client_id: 客户端唯一标识
        mode: 设备模式 ('FROZEN' 或 'ACTIVE')
        device: 计算设备
        split_point: 模型分割点（Frozen层数）
    """

    def __init__(
        self,
        client_id: int,
        model_name: str,
        device: Optional[str] = None,
        split_point: int = 3,
        lora_rank: int = 8,
        auto_classify: bool = True,
        central_server=None,
        aggregator_server=None
    ):
        """
        初始化ElasticClient

        Args:
            client_id: 客户端唯一标识
            model_name: HuggingFace模型名称
            device: 计算设备，默认为cuda或cpu
            split_point: 模型分割点（Frozen层数）
            lora_rank: LoRA秩（用于异构场景）
            auto_classify: 是否自动分级设备
            central_server: CentralServer实例 (负责Additional Forward)
            aggregator_server: AggregationServer实例 (负责LoRA聚合)

        Example:
            >>> client = ElasticClient(0, 'gpt2', split_point=3, lora_rank=8)
            >>> print(client.mode)  # 'FROZEN' or 'ACTIVE'
        """
        self.client_id = client_id
        self.model_name = model_name
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.split_point = split_point
        self.lora_rank = lora_rank  # 存储LoRA秩，用于异构场景

        # 服务器引用 (三服务器架构)
        self.central_server = central_server  # Central Server
        self.aggregator_server = aggregator_server  # Aggregation Server

        # 设备分级
        if auto_classify:
            classifier = DeviceClassifier()
            self.mode, self.device_capacity = classifier.classify_device(self.device)
        else:
            # 手动指定模式
            self.mode = 'ACTIVE'
            self.device_capacity = {}

        # 版本追踪
        self.current_version = 0
        self.local_step_count = 0
        self.local_data_size = 0  # 本地数据集大小 (用于加权聚合)

        # 日志记录器
        import logging
        self.logger = logging.getLogger(f"ElasticClient_{client_id}")

        # 性能统计
        self.forward_time_ms = 0.0
        self.transmission_time_ms = 0.0

        # 模型适配器
        self.adapter = ModelAdapter(model_name)

        # 模型和量化器（延迟初始化）
        self.model = None
        self.client_layers = None
        self.quantizer = None

        # Active模式需要optimizer（延迟初始化）
        self.optimizer = None

    def init_model(self, base_model: Optional[nn.Module] = None):
        """
        初始化模型

        Args:
            base_model: 基础模型，如果为None则从model_name加载

        Example:
            >>> client.init_model()
        """
        # 根据模式选择量化配置
        quant_config = get_quantization_config(self.mode)

        if self.mode == 'FROZEN':
            # Frozen模式：加载前split_point层
            self._init_frozen_model(base_model)
            # 初始化8bit量化器
            self.quantizer = ActivationQuantizer(bits=8)
        else:
            # Active模式：加载完整模型
            self._init_active_model(base_model)
            # 初始化4bit量化器
            self.quantizer = ActivationQuantizer(bits=4)
            # Active模式需要本地optimizer来更新LoRA参数
            self._init_optimizer()

    def _init_frozen_model(self, base_model: Optional[nn.Module] = None):
        """
        初始化Frozen模式模型

        复用splitmodel.py中的GPT2LMModel_Client类，支持动态层数

        Args:
            base_model: 基础模型
        """
        if base_model is not None:
            # 从基础模型提取客户端层
            self.client_layers = self.adapter.get_layers(base_model)[:self.split_point]
            # 冻结所有参数
            for param in self.client_layers.parameters():
                param.requires_grad = False
            self.client_layers.eval()
        else:
            # 复用splitmodel.py中的GPT2Model_Client
            self._init_model_from_splitmodel()

    def _init_active_model(self, base_model: Optional[nn.Module] = None):
        """
        初始化Active模式模型

        复用splitmodel.py中的GPT2LMModel_Client类，支持动态层数

        Args:
            base_model: 基础模型
        """
        if base_model is not None:
            self.model = base_model
        else:
            # 复用splitmodel.py中的GPT2Model_Client
            self._init_model_from_splitmodel()

    def _init_model_from_splitmodel(self):
        """
        从splitmodel模块加载模型

        复用examples/src/splitmodel.py中的GPT2LMModel_Client类
        参考gpt2_ft_sfl.py:540-548的模型初始化逻辑

        Raises:
            ImportError: 如果splitmodel模块不可用
        """
        try:
            import sys
            import os

            # 添加examples/src到路径
            src_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'examples', 'src')
            if src_path not in sys.path:
                sys.path.insert(0, src_path)

            from splitmodel import GPT2LMModel_Client, GPT2Config

            # 创建GPT2配置
            config = GPT2Config(
                vocab_size_or_config_json_file=50257,
                n_positions=1024,
                n_ctx=1024,
                n_embd=768,
                n_layer=12,
                n_head=12,
                lora_attn_dim=self.lora_rank,  # 使用实例的lora_rank
                lora_attn_alpha=128,
                lora_dropout=0.0
            )

            if self.mode == 'FROZEN':
                # Frozen模式：只加载前split_point层
                self.client_layers = GPT2LMModel_Client(config, num_layers=self.split_point)
                self.client_layers.to(self.device)
                # 冻结所有参数
                for param in self.client_layers.parameters():
                    param.requires_grad = False
                self.client_layers.eval()
            else:
                # Active模式：加载完整模型用于LoRA训练
                self.model = GPT2LMModel_Client(config, num_layers=12)
                self.model.to(self.device)
                self.model.train()

                # 标记LoRA参数为可训练
                import loralib as lora
                lora.mark_only_lora_as_trainable(self.model)

        except ImportError as e:
            raise ImportError(
                f"Failed to import splitmodel: {e}. "
                f"Please ensure examples/src is in PYTHONPATH. "
                f"Or provide base_model explicitly."
            )

    def _init_optimizer(self):
        """
        初始化Active模式的优化器

        为LoRA参数创建AdamW优化器，仅优化可训练参数
        """
        if self.model is None:
            return

        # 仅优化LoRA参数
        lora_params = []
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                lora_params.append(param)

        if lora_params:
            self.optimizer = torch.optim.AdamW(
                lora_params,
                lr=5e-5,
                weight_decay=0.01,
                betas=(0.9, 0.999),
                eps=1e-8
            )

    def set_central_server(self, central_server):
        """
        绑定Central Server

        Args:
            central_server: CentralServer实例
        """
        self.central_server = central_server

    def set_aggregator_server(self, aggregator_server):
        """
        绑定Aggregation Server

        Args:
            aggregator_server: AggregationServer实例
        """
        self.aggregator_server = aggregator_server

    def set_local_data_size(self, data_size: int):
        """
        设置本地数据集大小（用于加权聚合）

        Args:
            data_size: 本地数据集样本数量
        """
        if data_size <= 0:
            raise ValueError(f"data_size must be positive, got {data_size}")
        self.local_data_size = data_size
        self.logger.info(f"Client {self.client_id}: Set local_data_size = {data_size}")

    @staticmethod
    def get_preset_data_size(dataset_name: str) -> int:
        """
        获取预设数据集的默认大小

        Args:
            dataset_name: 数据集名称（如 'e2e', 'webnlg'）

        Returns:
            预设的数据集大小，如果未知返回0
        """
        # 预设数据集大小（基于标准划分）
        preset_sizes = {
            'e2e': {
                'train': 42061,  # e2e train size
                'valid': 4672,  # e2e valid size
                'test': 4623,   # e2e test size
                'default': 42061
            },
            'webnlg': {
                'train': 18102,  # webnlg train size
                'valid': 2248,   # webnlg valid size
                'test': 2409,   # webnlg test size
                'default': 18102
            }
        }

        # 尝试匹配数据集名称
        dataset_lower = dataset_name.lower()
        for preset_name, sizes in preset_sizes.items():
            if preset_name in dataset_lower:
                return sizes.get('default', 0)

        return 0

    def set_servers(self, central_server=None, aggregator_server=None):
        """
        同时绑定Central Server和Aggregation Server

        Args:
            central_server: CentralServer实例
            aggregator_server: AggregationServer实例
        """
        self.central_server = central_server
        self.aggregator_server = aggregator_server

    def sync_global_lora(self, lora_state_dict: Optional[Dict] = None):
        """
        同步服务器全局LoRA（从Aggregation Server拉取）

        实现流程（参考gpt2_ft_sfl.py:400-430）：
        1. 从Aggregation Server获取全局LoRA状态
        2. 键名适配（处理transformer_Client前缀差异）
        3. 加载到本地模型（仅LoRA参数）
        4. 更新版本号

        Args:
            lora_state_dict: 可选的LoRA状态字典，如果为None则从Aggregation Server拉取

        Example:
            >>> client.sync_global_lora()  # 从Aggregation Server拉取最新
        """
        if self.mode != 'ACTIVE':
            return

        # 1. 从Aggregation Server获取全局LoRA状态
        if lora_state_dict is None:
            if self.aggregator_server is not None:
                # 关键：获取属于本客户端的切片（支持异构rank）
                lora_state_dict = self.aggregator_server.get_lora_for_client(self.client_id)
            elif self.central_server is not None:
                # 回退到从Central Server获取
                lora_state_dict = self.central_server.get_lora_state()
            else:
                return

        if not lora_state_dict:
            return

        # 2. 键名适配（处理transformer_Client前缀差异）
        # 参考 gpt2_ft_sfl.py:418-420
        adapted_state = {}

        for key, value in lora_state_dict.items():
            # 跳过非LoRA参数
            if not ('lora_A' in key or 'lora_B' in key):
                continue

            # 处理服务器键名带前缀而本地不带的情况
            # 例如: "transformer_Client.transformer.h.0.attn.c_attn.lora_A" -> "transformer.h.0.attn.c_attn.lora_A"
            local_key = key
            if key.startswith('transformer_Client.'):
                local_key = key[len('transformer_Client.'):]

            adapted_state[local_key] = value

        if not adapted_state:
            return

        # 3. 加载到本地LoRA模型（仅加载LoRA参数，保持其他参数不变）
        # 参考 gpt2_ft_sfl.py:425-426
        if self.model is not None:
            # 分离LoRA参数和其他参数
            lora_state = {}
            other_state = {}

            current_state = self.model.state_dict()
            for key, value in adapted_state.items():
                if key in current_state:
                    lora_state[key] = value
                else:
                    # 尝试匹配带前缀的键
                    for current_key in current_state:
                        if current_key.endswith(key) or key in current_key:
                            lora_state[current_key] = value
                            break

            # 仅更新LoRA参数
            if lora_state:
                try:
                    self.model.load_state_dict(lora_state, strict=False)
                except Exception as e:
                    # 如果strict=False仍然失败，尝试更宽松的匹配
                    print(f"Warning: Failed to load LoRA state: {e}")

        # 4. 更新版本号
        if self.aggregator_server is not None:
            received_version = self.aggregator_server.current_version
            # 版本一致性检查
            if received_version < self.current_version:
                self.logger.warning(
                    f"Client {self.client_id} version regression: "
                    f"local={self.current_version}, server={received_version}"
                )
            elif received_version > self.current_version + 5:  # 假设max_staleness=5
                self.logger.warning(
                    f"Client {self.client_id} version too far behind: "
                    f"local={self.current_version}, server={received_version}"
                )
            self.current_version = received_version
        elif self.central_server is not None:
            self.current_version = self.central_server.current_version

    def local_step(self, batch_data: Dict) -> Dict:
        """
        本地训练步骤

        Args:
            batch_data: 批次数据，包含input_ids, attention_mask, labels等

        Returns:
            更新字典，包含梯度/激活值和元数据

        Example:
            >>> update = client.local_step(batch_data)
            >>> print(update['client_type'])  # 'FROZEN' or 'ACTIVE'
        """
        # Active模式：训练前同步最新LoRA (从Aggregation Server)
        if self.mode == 'ACTIVE' and self.aggregator_server is not None:
            server_version = self.aggregator_server.current_version
            if server_version > self.current_version:
                self.sync_global_lora()

        if self.mode == 'FROZEN':
            return self._frozen_forward(batch_data)
        else:
            return self._active_training(batch_data)

    def _frozen_forward(self, batch_data: Dict) -> Dict:
        """
        Frozen模式：仅前向传播

        Args:
            batch_data: 批次数据

        Returns:
            更新字典
        """
        start_time = time.time()

        with torch.no_grad():
            # 简化实现：假设batch_data包含input_ids
            input_ids = batch_data.get('input_ids')
            if input_ids is None:
                raise ValueError("batch_data must contain 'input_ids'")

            # 前向传播到分割点
            activations = input_ids
            if self.client_layers is not None:
                for layer in self.client_layers:
                    activations = layer(activations)[0]

            # 量化激活值
            if self.quantizer is not None:
                activations, scale = self.quantizer.quantize_batch(activations)

        self.forward_time_ms = (time.time() - start_time) * 1000
        self.local_step_count += 1

        return {
            'client_id': self.client_id,
            'type': 'FROZEN',
            'activations': activations,
            'scale': scale if self.quantizer else None,
            'labels': batch_data.get('labels', input_ids),
            'version': self.current_version,
            'staleness': 0,  # 服务器计算
            'device_capacity': self.device_capacity,
            'layers': self.split_point,
            'forward_time_ms': self.forward_time_ms,
            'timestamp': time.time()
        }

    def _server_additional_forward(
        self,
        hidden_states: torch.Tensor,
        labels: torch.Tensor,
        attention_mask: torch.Tensor
    ) -> Dict:
        """
        请求Server执行Additional Forward + loss + backward

        参考gpt2_ft_sfl.py:470-472的Server前向逻辑

        Args:
            hidden_states: Client传回的hidden states
            labels: 标签
            attention_mask: 注意力掩码

        Returns:
            包含loss和grad_to_client的字典
        """
        if self.central_server is None:
            return {'loss': 0.0, 'grad_to_client': None}

        try:
            # 获取Central Server的transformer_Server
            if hasattr(self.central_server, 'transformer_server'):
                transformer_server = self.central_server.transformer_server
            else:
                return {'loss': 0.0, 'grad_to_client': None}

            if transformer_server is None:
                return {'loss': 0.0, 'grad_to_client': None}

            # 移动到Central Server设备
            hidden_states = hidden_states.to(self.central_server.device)
            labels = labels.to(self.central_server.device)

            # Additional Forward
            input_shape = hidden_states.shape[:2]
            hidden_states_server, presents = transformer_server(
                hidden_states,
                presents=[],
                input_shape=input_shape,
                client_layer_count=self.split_point
            )

            # 计算loss
            if hasattr(self.central_server.model, 'lm_head'):
                logits = self.central_server.model.lm_head(hidden_states_server)
            else:
                logits = hidden_states_server

            # 移位计算loss
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()

            loss_fct = torch.nn.CrossEntropyLoss(ignore_index=-100)
            loss = loss_fct(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1)
            )

            # 反向传播
            self.central_server.optimizer.zero_grad()
            loss.backward()

            # 获取传给Client的梯度
            grad_to_client = hidden_states.grad.clone() if hidden_states.grad is not None else None

            return {
                'loss': loss.item() if hasattr(loss, 'item') else loss,
                'grad_to_client': grad_to_client
            }

        except Exception as e:
            print(f"Warning: Server additional forward failed: {e}")
            return {'loss': 0.0, 'grad_to_client': None}

    def _extract_lora_state(self) -> Dict[str, torch.Tensor]:
        """
        提取本地LoRA参数状态

        Returns:
            LoRA状态字典
        """
        if self.model is None:
            return {}

        lora_state = {}
        for name, param in self.model.named_parameters():
            if 'lora' in name.lower():
                lora_state[name] = param.detach().clone()

        return lora_state

    def upload_lora_to_aggregator(self):
        """
        上传本地LoRA参数到Aggregation Server

        定期调用此方法上传LoRA适配器到聚合服务器
        """
        if self.aggregator_server is None:
            return

        if self.model is None:
            return

        # 提取LoRA状态
        lora_state = self._extract_lora_state()
        if not lora_state:
            return

        # 上传到Aggregation Server
        self.aggregator_server.receive_lora_update(
            client_id=self.client_id,
            lora_state=lora_state,
            data_size=self.local_data_size,
            version=self.current_version
        )

    def _active_training(self, batch_data: Dict) -> Dict:
        """
        Active模式：本地LoRA训练（与Server协作）

        实现真实的SplitLoRA微调流程（参考gpt2_ft_sfl.py:468-472）：
        1. Client执行前向传播到分割点
        2. Server执行Additional Forward + 计算loss + backward
        3. Server将梯度传回Client
        4. Client执行backward

        Args:
            batch_data: 批次数据，包含input_ids, attention_mask, labels等

        Returns:
            更新字典，包含梯度信息和元数据
        """
        import torch.nn.functional as F
        from torch.nn import CrossEntropyLoss
        import loralib as lora

        start_time = time.time()

        # 检查模型是否初始化
        if self.model is None:
            raise RuntimeError("Model not initialized. Call init_model() first.")

        input_ids = batch_data.get('input_ids')
        labels = batch_data.get('labels', input_ids)
        attention_mask = batch_data.get('attention_mask', torch.ones_like(input_ids))

        if input_ids is None:
            raise ValueError("batch_data must contain 'input_ids'")

        # 确保模型在训练模式
        self.model.train()

        # 1. 标记LoRA参数为可训练（非LoRA参数冻结）
        lora.mark_only_lora_as_trainable(self.model)

        # 2. Client前向传播（到分割点）
        # 返回: hidden_states, presents, state_dict
        hidden_states, presents, _ = self.model(input_ids)

        # 确保hidden_states需要梯度（用于接收Server回传的梯度）
        hidden_states.requires_grad_(True)

        # 3. 与Central Server协作：Server执行Additional Forward + loss + backward
        if self.central_server is not None and hasattr(self.central_server, 'model'):
            # Central Server执行Additional Forward
            server_result = self._server_additional_forward(hidden_states, labels, attention_mask)
            loss = server_result.get('loss', 0.0)
            grad_to_client = server_result.get('grad_to_client')

            # 4. Client执行backward（使用Central Server传回的梯度）
            if grad_to_client is not None:
                # 使用Server传回的梯度进行反向传播
                # 需要retain_grad以便后续获取梯度
                hidden_states.retain_grad()
                hidden_states.backward(grad_to_client)

                # 梯度裁剪（防止梯度爆炸）
                torch.nn.utils.clip_grad_norm_(
                    filter(lambda p: p.requires_grad, self.model.parameters()),
                    max_norm=1.0
                )

                # 更新参数（关键缺失：必须调用optimizer.step更新LoRA参数）
                if self.optimizer is not None:
                    self.optimizer.step()
                    self.optimizer.zero_grad()  # 必须清零，防止梯度累积
                else:
                    self.logger.warning(f"Client {self.client_id}: optimizer not initialized")
            else:
                # 如果没有Server梯度，忽略（可能是fallback情况）
                pass
        else:
            # 如果没有Server，使用简化的本地训练（fallback）
            hidden_states = hidden_states.to(self.device)
            shift_logits = hidden_states[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss_fct = CrossEntropyLoss(ignore_index=-100)
            loss = loss_fct(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1)
            )
            self.model.zero_grad()
            loss.backward()

        # 5. 提取LoRA梯度（关键：仅提取lora_A和lora_B的梯度）
        lora_grads = {}
        lora_config = {}

        for name, param in self.model.named_parameters():
            if param.grad is not None and 'lora' in name.lower():
                # 分解参数名：例如 "transformer.h.0.attn.c_attn.lora_A"
                parts = name.split('.')
                layer_idx = '0'
                matrix_type = 'A'

                # 尝试提取层索引和矩阵类型
                for i, part in enumerate(parts):
                    if part.isdigit():
                        layer_idx = part
                    elif 'lora_a' in part.lower():
                        matrix_type = 'A'
                    elif 'lora_b' in part.lower():
                        matrix_type = 'B'

                key = f"layer_{layer_idx}.lora_{matrix_type}"
                lora_grads[key] = {
                    'tensor': param.grad.clone().detach().cpu(),
                    'shape': list(param.grad.shape),
                    'layer': int(layer_idx) if layer_idx.isdigit() else 0,
                    'type': f'lora_{matrix_type}',
                    'device_rank': self.lora_rank if hasattr(self, 'lora_rank') else 8,
                    'param_name': name
                }

                # 记录LoRA配置信息
                if layer_idx not in lora_config:
                    lora_config[layer_idx] = {
                        'rank': param.grad.shape[0] if matrix_type == 'A' else param.grad.shape[1]
                    }

        # 6. 计算梯度范数（用于公正性验证）
        total_norm = 0.0
        for grad_info in lora_grads.values():
            total_norm += torch.norm(grad_info['tensor']).item() ** 2
        grad_norm = total_norm ** 0.5

        self.forward_time_ms = (time.time() - start_time) * 1000
        self.local_step_count += 1

        return {
            'client_id': self.client_id,
            'type': 'ACTIVE',
            'lora_grads': lora_grads,  # 结构化梯度信息，支持异构rank
            'grad_norm': grad_norm,
            'version': self.current_version,
            'loss': loss.item() if hasattr(loss, 'item') else loss,
            'device_capacity': self.device_capacity,
            'layers': self.model.num_layers if hasattr(self.model, 'num_layers') else self.split_point,
            'lora_config': lora_config,
            'forward_time_ms': self.forward_time_ms,
            'timestamp': time.time()
        }

    def create_update_log(self, update: Dict, round_num: int) -> ClientUpdateLog:
        """
        创建客户端更新日志

        Args:
            update: 更新字典
            round_num: 当前轮次

        Returns:
            ClientUpdateLog实例
        """
        # 从update中提取梯度范数
        grad_norm = update.get('grad_norm', 0.0)

        # 如果update中没有grad_norm但有lora_grads，则计算
        if grad_norm == 0.0 and 'lora_grads' in update:
            import torch
            total_norm = 0.0
            for grad_info in update['lora_grads'].values():
                total_norm += torch.norm(grad_info['tensor']).item() ** 2
            grad_norm = total_norm ** 0.5

        return ClientUpdateLog(
            client_id=self.client_id,
            client_type=self.mode,
            round=round_num,
            timestamp=update.get('timestamp', time.time()),
            forward_time_ms=self.forward_time_ms,
            transmission_time_ms=self.transmission_time_ms,
            grad_norm=grad_norm,
            loss=update.get('loss'),
            staleness=update.get('staleness', 0),
            device_capacity=self.device_capacity,
            layers=self.split_point
        )

    def get_device_info(self) -> Dict[str, Any]:
        """
        获取设备信息

        Returns:
            设备信息字典
        """
        return {
            'client_id': self.client_id,
            'mode': self.mode,
            'device': self.device,
            'split_point': self.split_point,
            'device_capacity': self.device_capacity,
            'version': self.current_version,
            'local_step_count': self.local_step_count
        }


def create_client(
    client_id: int,
    model_name: str,
    mode: Optional[str] = None,
    split_point: int = 3
) -> ElasticClient:
    """
    创建ElasticClient实例

    Args:
        client_id: 客户端ID
        model_name: 模型名称
        mode: 设备模式，如果为None则自动检测
        split_point: 分割点

    Returns:
        ElasticClient实例

    Example:
        >>> client = create_client(0, 'gpt2', mode='FROZEN', split_point=3)
    """
    client = ElasticClient(
        client_id=client_id,
        model_name=model_name,
        split_point=split_point,
        auto_classify=(mode is None)
    )

    if mode is not None:
        client.mode = mode

    return client
