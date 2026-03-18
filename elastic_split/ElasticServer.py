#  ------------------------------------------------------------------------------------------
#  ElasticSplitServer 兼容封装
#  功能: 提供与旧API兼容的接口，内部使用三服务器架构
#  ------------------------------------------------------------------------------------------

"""
ElasticSplitServer 兼容封装

本模块提供与旧ElasticSplitServer API兼容的接口，
内部使用CentralServer + AggregationServer三服务器架构。

保留此文件用于向后兼容，新代码建议直接使用CentralServer和AggregationServer。
"""

import torch
import time
from typing import Dict, List, Optional, Any
import logging

from .central_server import CentralServer
from .aggregation_server import AggregationServer
from .staleness import StalenessHandler


class ElasticSplitServer:
    """
    ElasticSplitServer 兼容封装

    内部使用CentralServer + AggregationServer三服务器架构，
    提供与旧API兼容的接口。

    Attributes:
        central_server: CentralServer实例
        aggregator: AggregationServer实例
        staleness_handler: StalenessHandler实例
    """

    def __init__(
        self,
        model_name: str = 'gpt2',
        lora_rank: int = 8,
        cut_layer: int = 3,
        max_staleness: int = 5,
        aggregation_mode: str = 'async',
        aggregation_interval: int = 10,
        enable_heterogeneous: bool = True,
        experiment_name: str = 'experiment',
        device: Optional[str] = None,
        central_server: Optional[CentralServer] = None,
        aggregator_server: Optional[AggregationServer] = None,
        frozen_buffer_size: int = 4
    ):
        """
        初始化ElasticSplitServer (兼容封装)

        Args:
            model_name: 模型名称
            lora_rank: LoRA秩
            cut_layer: 切割层索引
            max_staleness: 最大延迟
            aggregation_mode: 聚合模式 ('sync' 或 'async')
            aggregation_interval: 聚合间隔
            enable_heterogeneous: 是否启用异构聚合
            experiment_name: 实验名称
            device: 设备
            central_server: 传入的CentralServer实例（可选）
            aggregator_server: 传入的AggregationServer实例（可选）
            frozen_buffer_size: Frozen客户端缓冲区大小
        """
        self.logger = logging.getLogger(__name__)

        # 内部使用三服务器架构
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')

        # Central Server (负责Additional Forward + loss计算)
        self.central_server = central_server or CentralServer(
            model_name=model_name,
            cut_layer=cut_layer,
            lora_rank=lora_rank,
            device=self.device
        )

        # Aggregation Server (负责LoRA聚合)
        self.aggregator = aggregator_server or AggregationServer(
            lora_rank=lora_rank,
            aggregation_interval=aggregation_interval,
            enable_heterogeneous=enable_heterogeneous
        )

        # Frozen客户端缓冲区 (用于批量处理Frozen客户端的激活值)
        self.frozen_buffer: List[Dict] = []
        self.frozen_buffer_size = frozen_buffer_size

        # Frozen缓冲区超时刷新机制
        self.last_frozen_flush = time.time()
        self.frozen_flush_timeout = 5.0  # 5秒超时

        # Staleness处理器
        self.staleness_handler = StalenessHandler(
            max_staleness=max_staleness,
            decay_func='exponential' if aggregation_mode == 'async' else 'none'
        )

        # 元数据
        self.model_name = model_name
        self.lora_rank = lora_rank
        self.cut_layer = cut_layer
        self.aggregation_mode = aggregation_mode

        # 当前版本
        self.current_version = 0

    def set_base_model(self, model: torch.nn.Module):
        """
        设置基础模型

        Args:
            model: 基础模型
        """
        self.central_server.set_base_model(model)

    def get_transformer_server(self):
        """
        获取transformer_server (兼容旧API)

        Returns:
            transformer_server模块
        """
        return self.central_server.transformer_server

    def get_current_version(self) -> int:
        """
        获取当前版本号

        Returns:
            版本号
        """
        return max(
            self.central_server.current_version if hasattr(self.central_server, 'current_version') else 0,
            self.aggregator.current_version
        )

    def get_lora_state(self) -> Dict:
        """
        获取LoRA状态字典

        Returns:
            LoRA状态字典
        """
        return self.central_server.get_lora_state()

    def receive_update(self, update: Dict) -> bool:
        """
        路由客户端更新到正确的服务器：
        - FROZEN -> Central Server (立即处理或缓冲)
        - ACTIVE -> Aggregation Server (缓冲等待聚合)

        Args:
            update: 更新字典

        Returns:
            是否成功
        """
        try:
            client_type = update.get('type', 'ACTIVE')

            if client_type == 'FROZEN':
                # Frozen客户端：激活值直接送Central Server处理
                return self._process_frozen_update(update)
            else:
                # Active客户端：LoRA参数送Aggregation Server
                lora_state = update.get('lora_grads', {})
                if not lora_state:
                    return False

                # 转换为标准格式（提取tensor）
                standard_state = {}
                for key, val in lora_state.items():
                    if isinstance(val, dict) and 'tensor' in val:
                        standard_state[val.get('param_name', key)] = val['tensor']
                    else:
                        standard_state[key] = val

                self.aggregator.receive_lora_update(
                    client_id=update.get('client_id', 0),
                    lora_state=standard_state,
                    data_size=update.get('data_size', 1),
                    version=update.get('version', 0)
                )
                return True

        except Exception as e:
            self.logger.error(f"Failed to receive update: {e}")
            return False

    def _process_frozen_update(self, update: Dict) -> bool:
        """
        处理Frozen客户端更新：执行Additional Forward + 反向传播

        Args:
            update: Frozen客户端更新字典

        Returns:
            是否成功
        """
        try:
            activations = update.get('activations')
            labels = update.get('labels')

            if activations is None:
                return False

            # 反量化（如果需要）
            if isinstance(activations, tuple):  # (quantized, scale)
                activations = self._dequantize(activations)

            # 立即处理或加入缓冲区
            self.frozen_buffer.append({
                'hidden_states': activations,
                'labels': labels,
                'client_id': update.get('client_id'),
                'client_layer_count': update.get('layers', self.cut_layer)
            })

            # 缓冲区满时批量处理
            if len(self.frozen_buffer) >= self.frozen_buffer_size:
                self._process_frozen_batch()

            # 风险修复：超时强制刷新Frozen缓冲区
            # 避免Frozen客户端很少时，更新一直积压
            current_time = time.time()
            if current_time - self.last_frozen_flush > self.frozen_flush_timeout:
                if self.frozen_buffer:  # 有积压的更新
                    self.logger.info(
                        f"Flushing frozen buffer due to timeout: "
                        f"{len(self.frozen_buffer)} pending updates"
                    )
                    self._process_frozen_batch()

            return True

        except Exception as e:
            self.logger.error(f"Error processing frozen update: {e}")
            return False

    def _process_frozen_batch(self):
        """
        批量处理Frozen客户端的激活值
        """
        if not self.frozen_buffer:
            return

        # 批量送Central Server处理
        for item in self.frozen_buffer:
            result = self.central_server.process_client_request(
                hidden_states=item['hidden_states'],
                labels=item['labels'],
                client_layer_count=item['client_layer_count']
            )
            # Central Server内部已完成反向传播和LoRA更新

        self.frozen_buffer.clear()

        # 更新最后刷新时间
        self.last_frozen_flush = time.time()

    def _dequantize(self, quantized_data: tuple) -> torch.Tensor:
        """
        反量化激活值

        Args:
            quantized_data: (quantized_tensor, scale)

        Returns:
            反量化后的tensor
        """
        from .quantization import ActivationQuantizer
        quantizer = ActivationQuantizer(bits=8)
        return quantizer.dequantize_batch(quantized_data[0], quantized_data[1])

    def aggregate(self) -> float:
        """
        触发聚合（仅针对Active客户端）
        Frozen客户端的梯度已通过Central Server实时更新
        """
        # 关键：强制处理所有残留的Frozen更新，避免数据丢失
        if self.frozen_buffer:
            self._process_frozen_batch()

        # 聚合Active客户端的LoRA
        result = self.aggregator.aggregate_lora()
        if result.get('status') == 'aggregated':
            self.current_version = self.aggregator.current_version

            # 关键：将聚合后的LoRA同步到Central Server
            self._sync_to_central_server()

        return 0.0

    def flush_frozen_buffer(self):
        """
        强制处理剩余Frozen更新（训练epoch结束时调用）

        确保在训练结束前，所有缓冲的Frozen客户端激活值都被处理
        """
        if self.frozen_buffer:
            self.logger.info(f"Flushing {len(self.frozen_buffer)} remaining frozen updates")
            self._process_frozen_batch()

    def _sync_to_central_server(self):
        """将Aggregation Server的聚合结果同步到Central Server"""
        global_state = self.aggregator.global_lora_state

        # 如果Central Server需要显式加载LoRA参数
        if hasattr(self.central_server, 'load_lora_state'):
            self.central_server.load_lora_state(global_state)

    def get_lora_for_client(self, client_id: int) -> Dict:
        """
        获取指定客户端的LoRA切片（支持异构rank）

        Args:
            client_id: 客户端ID

        Returns:
            LoRA参数切片
        """
        return self.aggregator.get_lora_for_client(client_id)

    def get_lora_state_dict(self) -> Dict:
        """
        获取全局LoRA状态字典

        Returns:
            LoRA状态字典
        """
        return self.aggregator.get_lora_state_dict()

    def process_frozen_batch(self, frozen_updates: List[Dict]) -> List[Dict]:
        """
        处理Frozen客户端更新

        Args:
            frozen_updates: Frozen客户端更新列表

        Returns:
            处理结果列表
        """
        results = []
        for update in frozen_updates:
            try:
                hidden_states = update.get('activations')
                labels = update.get('labels')

                if hidden_states is not None:
                    result = self.central_server.process_client_request(
                        hidden_states=hidden_states,
                        labels=labels,
                        input_shape=hidden_states.shape[:2]
                    )
                    results.append({
                        'client_id': update.get('client_id'),
                        'loss': result.get('loss', 0.0),
                        'grad_to_client': result.get('grad_to_client')
                    })
            except Exception as e:
                self.logger.error(f"Error processing frozen batch: {e}")

        return results

    def _heterogeneous_lora_aggregation(self, active_updates: List[Dict]) -> Dict:
        """
        异构LoRA聚合 (兼容旧API)

        Args:
            active_updates: Active客户端更新列表

        Returns:
            聚合结果
        """
        # 收集所有LoRA更新
        for update in active_updates:
            if update.get('type') == 'ACTIVE':
                self.receive_update(update)

        # 执行聚合
        self.aggregate()

        return self.get_lora_state()

    def _apply_staleness_weighting(self, updates: List[Dict]) -> List[Dict]:
        """
        应用延迟加权 (兼容旧API)

        Args:
            updates: 更新列表

        Returns:
            加权后的更新列表
        """
        weighted = []
        for update in updates:
            staleness = update.get('staleness', 0)
            weight = self.staleness_handler.compute_weight(staleness)
            weighted.append({
                **update,
                'weight': weight
            })
        return weighted

    def get_statistics(self) -> Dict[str, Any]:
        """
        获取统计信息

        Returns:
            统计信息字典
        """
        return {
            'central_server': self.central_server.get_statistics(),
            'aggregator': self.aggregator.get_statistics(),
            'current_version': self.current_version,
            'aggregation_mode': self.aggregation_mode,
            'frozen_buffer_size': len(self.frozen_buffer)
        }

    def reset(self):
        """重置服务器状态"""
        self.aggregator.reset()
        self.frozen_buffer.clear()
        self.current_version = 0

    def __repr__(self) -> str:
        return (
            f"ElasticSplitServer("
            f"central={self.central_server}, "
            f"aggregator={self.aggregator})"
        )


# 导出旧API兼容的别名
__all__ = ['ElasticSplitServer']
