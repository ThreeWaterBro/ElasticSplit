#  ------------------------------------------------------------------------------------------
#  ElasticSplit Aggregation Server 模块
#  功能: 负责LoRA适配器的聚合与分发，独立于Central Server
#  ------------------------------------------------------------------------------------------

"""
Aggregation Server 模块

职责:
1. 独立于Central Server，仅负责LoRA适配器的聚合与分发
2. 周期性聚合所有Client Server上传的LoRA适配器
3. 按数据集规模加权平均
4. 将聚合后的LoRA适配器下发给所有Client Server

隐私保护:
- 不访问激活值，仅处理LoRA参数
- 无法通过LoRA参数重构原始数据

Reference:
    SplitLoRA论文第III-E节"Noise-free Adapter Aggregation"
"""

import os
import sys
import time
import threading
import multiprocessing as mp
from collections import defaultdict
from typing import Dict, List, Optional, Any
import logging

import torch
import torch.nn as nn


class AggregationServer:
    """
    ElasticSplit Aggregation Server (Fed Server)

    职责:
    1. 独立于Central Server，仅负责LoRA适配器的聚合与分发
    2. 周期性聚合所有Client Server上传的LoRA适配器
    3. 按数据集规模加权平均
    4. 将聚合后的LoRA适配器下发给所有Client Server

    隐私保护:
    - 不访问激活值，仅处理LoRA参数
    - 无法通过LoRA参数重构原始数据

    Attributes:
        lora_rank: LoRA秩
        aggregation_interval: 聚合间隔
        enable_heterogeneous: 是否启用异构聚合
    """

    def __init__(
        self,
        lora_rank: int = 8,
        aggregation_interval: int = 10,
        enable_heterogeneous: bool = True,
        device: Optional[str] = None
    ):
        """
        初始化Aggregation Server

        Args:
            lora_rank: LoRA秩
            aggregation_interval: 聚合间隔 (每I轮聚合一次)
            enable_heterogeneous: 是否启用异构聚合 (HSplitLoRA)
            device: 设备 (默认自动选择)
        """
        self.lora_rank = lora_rank
        self.aggregation_interval = aggregation_interval
        self.enable_heterogeneous = enable_heterogeneous
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')

        # 日志
        self.logger = logging.getLogger(__name__)

        # 全局LoRA参数 (拼接矩阵版本)
        self.global_lora_A: Optional[torch.Tensor] = None
        self.global_lora_B: Optional[torch.Tensor] = None
        self.global_lora_state: Dict[str, torch.Tensor] = {}  # 完整的拼接状态
        self.global_lora_by_layer: Dict[int, Dict[str, torch.Tensor]] = {}  # 按层组织

        # 客户端rank配置和偏移信息 (用于切片提取)
        self.client_rank_config: Dict[int, Dict[str, int]] = {}  # {client_id: {layer_A: rank, ...}}
        self.rank_offsets: Dict[int, Dict[str, Any]] = {}  # {client_id: {layer_A: offset, layer_A_rank: rank, ...}}

        self.current_version = 0

        # 客户端更新缓冲区
        self.client_updates: Dict[int, Dict] = {}  # {client_id: {'lora_state': ..., 'version': ...}}
        self.client_data_sizes: Dict[int, int] = {}  # {client_id: data_size}

        # 聚合统计
        self.total_aggregations = 0
        self.total_clients_served = 0

        # 线程锁 - 使用 RLock（可重入锁）支持嵌套调用
        # 策略：乐观并发控制 - 极短临界区 + 快照隔离
        self._lock = threading.RLock()

    def receive_lora_update(
        self,
        client_id: int,
        lora_state: Dict[str, torch.Tensor],
        data_size: int,
        version: int
    ) -> Dict[str, Any]:
        """
        接收Client Server的LoRA更新

        策略：乐观并发控制
        - 极短临界区（< 1ms）：仅复制字典引用
        - 快照隔离：聚合计算不阻塞新更新
        - 无死锁风险：只有一个锁，顺序固定

        Args:
            client_id: 客户端ID
            lora_state: LoRA状态字典
            data_size: 客户端数据集大小 (用于加权)
            version: 客户端版本号

        Returns:
            状态字典
        """
        # 乐观接收：假设不会冲突，直接放入
        # 临界区极短，仅修改 dict 结构
        with self._lock:
            self.client_updates[client_id] = {
                'lora_state': lora_state,
                'version': version,
                'timestamp': time.time()
            }
            self.client_data_sizes[client_id] = data_size
            self.total_clients_served += 1

            buffer_size = len(self.client_updates)
            should_aggregate = buffer_size >= self.aggregation_interval

        # 立即返回，不在锁内等待聚合
        # 聚合在锁外执行，避免长时间阻塞

        # 检查是否触发聚合（在锁外执行，使用独立方法）
        if should_aggregate:
            self._trigger_aggregation()

        return {
            'status': 'received',
            'buffer_size': buffer_size,
            'version': self.current_version
        }

    def _trigger_aggregation(self):
        """
        触发聚合（独立方法，避免锁内等待）

        使用快照隔离：
        - 复制引用，快速释放锁
        - 在锁外执行耗时计算（拼接、矩阵乘法）
        - 即使新更新到来，也进入下一轮，不影响当前聚合
        """
        # 获取快照（在锁内，但极快）
        with self._lock:
            snapshot = dict(self.client_updates)
            snapshot_data_sizes = dict(self.client_data_sizes)

        # 在锁外执行耗时聚合计算
        if snapshot:
            self._perform_aggregation_snapshot(snapshot, snapshot_data_sizes)

    def _perform_aggregation_snapshot(
        self,
        snapshot: Dict[int, Dict],
        snapshot_data_sizes: Dict[int, int]
    ):
        """
        执行快照聚合（无锁执行）

        Args:
            snapshot: 更新快照
            snapshot_data_sizes: 数据大小快照
        """
        if not snapshot:
            return

        start_time = time.time()

        # 临时替换为快照数据，执行聚合
        original_updates = self.client_updates
        original_data_sizes = self.client_data_sizes

        self.client_updates = {}
        self.client_data_sizes = {}

        try:
            if self.enable_heterogeneous:
                self._heterogeneous_aggregation_with_data(snapshot, snapshot_data_sizes)
            else:
                self._homogeneous_aggregation_with_data(snapshot, snapshot_data_sizes)

            # 版本递增
            self.current_version += 1
            self.total_aggregations += 1

            elapsed_ms = (time.time() - start_time) * 1000
            self.logger.debug(
                f"Aggregation completed in {elapsed_ms:.2f}ms, "
                f"version={self.current_version}, clients={len(snapshot)}"
            )

        except Exception as e:
            self.logger.error(f"Aggregation failed: {e}")
            # 失败时恢复原状态
            self.client_updates = original_updates
            self.client_data_sizes = original_data_sizes

    def _heterogeneous_aggregation_with_data(
        self,
        updates: Dict[int, Dict],
        data_sizes: Dict[int, int]
    ):
        """异构聚合（使用传入的快照数据）"""
        # 按层和类型分组收集
        grads_by_layer = defaultdict(lambda: {'A': [], 'B': []})
        client_ranks: Dict[int, Dict[str, int]] = {}

        total_data_size = sum(data_sizes.values())
        if total_data_size == 0:
            return

        for client_id, update in updates.items():
            lora_state = update['lora_state']
            data_size = data_sizes[client_id]

            if client_id not in client_ranks:
                client_ranks[client_id] = {}

            for key, param in lora_state.items():
                layer_idx = self._extract_layer_idx(key)

                if 'lora_A' in key:
                    rank = param.shape[0]
                    client_ranks[client_id][f'layer_{layer_idx}_A'] = rank
                    weight = data_size / total_data_size
                    grads_by_layer[layer_idx]['A'].append({
                        'tensor': param * weight,
                        'client_id': client_id,
                        'rank': rank,
                        'weight': weight
                    })
                elif 'lora_B' in key:
                    rank = param.shape[1]
                    client_ranks[client_id][f'layer_{layer_idx}_B'] = rank
                    weight = data_size / total_data_size
                    grads_by_layer[layer_idx]['B'].append({
                        'tensor': param * weight,
                        'client_id': client_id,
                        'rank': rank,
                        'weight': weight
                    })

        # 执行拼接式聚合
        aggregated = {}
        rank_offsets: Dict[int, Dict[str, Any]] = {}

        for layer_idx, matrices in grads_by_layer.items():
            if matrices['A']:
                sorted_a = sorted(matrices['A'], key=lambda x: x['client_id'])
                a_tensors = [m['tensor'] for m in sorted_a]
                a_concat = torch.cat(a_tensors, dim=0)

                offset = 0
                for m in sorted_a:
                    cid = m['client_id']
                    if cid not in rank_offsets:
                        rank_offsets[cid] = {}
                    rank_offsets[cid][f'layer_{layer_idx}_A'] = offset
                    rank_offsets[cid][f'layer_{layer_idx}_A_rank'] = m['rank']
                    offset += m['rank']

                aggregated[f'layer_{layer_idx}.lora_A'] = a_concat

            if matrices['B']:
                sorted_b = sorted(matrices['B'], key=lambda x: x['client_id'])
                b_tensors = [m['tensor'] for m in sorted_b]
                b_concat = torch.cat(b_tensors, dim=1)

                offset = 0
                for m in sorted_b:
                    cid = m['client_id']
                    if cid not in rank_offsets:
                        rank_offsets[cid] = {}
                    rank_offsets[cid][f'layer_{layer_idx}_B'] = offset
                    rank_offsets[cid][f'layer_{layer_idx}_B_rank'] = m['rank']
                    offset += m['rank']

                aggregated[f'layer_{layer_idx}.lora_B'] = b_concat

        self.client_rank_config = client_ranks
        self.rank_offsets = rank_offsets
        self._update_global_lora_concat(aggregated)

    def _homogeneous_aggregation_with_data(
        self,
        updates: Dict[int, Dict],
        data_sizes: Dict[int, int]
    ):
        """同质聚合（使用传入的快照数据）"""
        total_data_size = sum(data_sizes.values())
        if total_data_size == 0:
            return

        aggregated_state = {}
        for client_id, update in updates.items():
            weight = data_sizes[client_id] / total_data_size
            lora_state = update['lora_state']

            for key, param in lora_state.items():
                if key not in aggregated_state:
                    aggregated_state[key] = param.clone() * weight
                else:
                    aggregated_state[key] += param.clone() * weight

        self._update_global_lora_homogeneous(aggregated_state)

    def aggregate_lora(self) -> Dict[str, Any]:
        """
        聚合LoRA适配器

        策略：快照隔离
        - 在锁内获取快照（极快）
        - 在锁外执行耗时聚合计算
        - 新更新可并行接收，不阻塞

        支持两种模式:
        1. 同质聚合: 所有客户端使用相同rank
        2. 异构聚合 (HSplitLoRA): 不同客户端使用不同rank

        Returns:
            聚合结果
        """
        # 使用快照隔离：获取快照后立即释放锁
        with self._lock:
            if not self.client_updates:
                return {'status': 'no_updates'}
            snapshot = dict(self.client_updates)
            snapshot_data_sizes = dict(self.client_data_sizes)

        # 在锁外执行聚合（耗时操作）
        start_time = time.time()

        # 临时清空缓冲区（允许新更新进入下一轮）
        with self._lock:
            self.client_updates = {}
            self.client_data_sizes = {}

        # 执行聚合
        try:
            if self.enable_heterogeneous:
                self._heterogeneous_aggregation_with_data(snapshot, snapshot_data_sizes)
            else:
                self._homogeneous_aggregation_with_data(snapshot, snapshot_data_sizes)

            # 版本递增
            self.current_version += 1
            self.total_aggregations += 1

            elapsed_ms = (time.time() - start_time) * 1000

            return {
                'status': 'aggregated',
                'version': self.current_version,
                'aggregation_time_ms': elapsed_ms
            }

        except Exception as e:
            self.logger.error(f"Aggregation failed: {e}")
            # 失败时恢复缓冲区（虽然可能导致本轮更新丢失，但避免死锁）
            with self._lock:
                for cid, update in snapshot.items():
                    if cid not in self.client_updates:
                        self.client_updates[cid] = update
                        self.client_data_sizes[cid] = snapshot_data_sizes.get(cid, 1)

            return {
                'status': 'error',
                'error': str(e)
            }

    def _homogeneous_aggregation(self):
        """同质聚合 - 所有客户端相同rank，使用标准FedAvg"""
        total_data_size = sum(self.client_data_sizes.values())
        if total_data_size == 0:
            return

        # 加权平均（非拼接）
        aggregated_state = {}
        for client_id, update in self.client_updates.items():
            weight = self.client_data_sizes[client_id] / total_data_size
            lora_state = update['lora_state']

            for key, param in lora_state.items():
                if key not in aggregated_state:
                    aggregated_state[key] = param.clone() * weight
                else:
                    aggregated_state[key] += param.clone() * weight

        # 同质场景：直接保存，不按层组织为拼接格式
        self._update_global_lora_homogeneous(aggregated_state)

    def _heterogeneous_aggregation(self):
        """
        异构聚合 (HSplitLoRA Noise-free Adapter Aggregation)

        实现真正的拼接式聚合:
        - A矩阵: 沿dim=0 (rank维度/行) 拼接 [r, d_in] -> [sum_r, d_in]
        - B矩阵: 沿dim=1 (rank维度/列) 拼接 [d_out, r] -> [d_out, sum_r]

        关键: 保持 ΔW = B·A 的矩阵乘法兼容性
        """
        # 按层和类型分组收集
        grads_by_layer = defaultdict(lambda: {'A': [], 'B': []})
        client_ranks: Dict[int, Dict[str, int]] = {}  # 记录每个客户端的rank配置

        total_data_size = sum(self.client_data_sizes.values())

        for client_id, update in self.client_updates.items():
            lora_state = update['lora_state']
            data_size = self.client_data_sizes[client_id]

            # 记录该客户端的rank配置（用于后续切片）
            if client_id not in client_ranks:
                client_ranks[client_id] = {}

            for key, param in lora_state.items():
                layer_idx = self._extract_layer_idx(key)

                if 'lora_A' in key:
                    # A矩阵: [rank, d_in]
                    rank = param.shape[0]
                    client_ranks[client_id][f'layer_{layer_idx}_A'] = rank
                    weight = data_size / total_data_size
                    grads_by_layer[layer_idx]['A'].append({
                        'tensor': param * weight,  # 预加权
                        'client_id': client_id,
                        'rank': rank,
                        'weight': weight  # 保存权重供验证函数使用
                    })
                elif 'lora_B' in key:
                    # B矩阵: [d_in, rank]
                    rank = param.shape[1]
                    client_ranks[client_id][f'layer_{layer_idx}_B'] = rank
                    weight = data_size / total_data_size
                    grads_by_layer[layer_idx]['B'].append({
                        'tensor': param * weight,  # 预加权
                        'client_id': client_id,
                        'rank': rank,
                        'weight': weight  # 保存权重供验证函数使用
                    })

        # 执行拼接式聚合
        aggregated = {}
        rank_offsets: Dict[int, Dict[str, Any]] = {}  # 记录每个客户端在拼接矩阵中的偏移

        for layer_idx, matrices in grads_by_layer.items():
            # 处理A矩阵：沿dim=0（rank维度/行）拼接
            if matrices['A']:
                # 按client_id排序确保一致性
                sorted_a = sorted(matrices['A'], key=lambda x: x['client_id'])
                a_tensors = [m['tensor'] for m in sorted_a]
                a_concat = torch.cat(a_tensors, dim=0)  # [sum_r, d_in]

                # 记录每个客户端的偏移
                offset = 0
                for m in sorted_a:
                    cid = m['client_id']
                    if cid not in rank_offsets:
                        rank_offsets[cid] = {}
                    rank_offsets[cid][f'layer_{layer_idx}_A'] = offset
                    rank_offsets[cid][f'layer_{layer_idx}_A_rank'] = m['rank']
                    offset += m['rank']

                aggregated[f'layer_{layer_idx}.lora_A'] = a_concat

            # 处理B矩阵：沿dim=1（rank维度/列）拼接
            if matrices['B']:
                sorted_b = sorted(matrices['B'], key=lambda x: x['client_id'])
                b_tensors = [m['tensor'] for m in sorted_b]
                b_concat = torch.cat(b_tensors, dim=1)  # [d_in, sum_r]

                # 记录每个客户端的偏移
                offset = 0
                for m in sorted_b:
                    cid = m['client_id']
                    if cid not in rank_offsets:
                        rank_offsets[cid] = {}
                    rank_offsets[cid][f'layer_{layer_idx}_B'] = offset
                    rank_offsets[cid][f'layer_{layer_idx}_B_rank'] = m['rank']
                    offset += m['rank']

                aggregated[f'layer_{layer_idx}.lora_B'] = b_concat

        # 保存客户端rank配置和偏移（用于后续切片）
        self.client_rank_config = client_ranks
        self.rank_offsets = rank_offsets

        # ==================== HSplitLoRA数学正确性验证 ====================
        # 验证拼接后的 B @ A 应等于各客户端 (B_i @ A_i) 加权之和
        # 这是HSplitLoRA Noise-free Aggregation的核心性质
        if __debug__ and self.logger.isEnabledFor(logging.DEBUG):
            self._verify_hsplitlora_math(grads_by_layer, total_data_size)
        # =================================================================

        # 更新全局LoRA（拼接矩阵）
        self._update_global_lora_concat(aggregated)

    def _update_global_lora_homogeneous(self, aggregated_state: Dict[str, torch.Tensor]):
        """
        更新全局LoRA参数（标准FedAvg版本 - 同质场景）

        Args:
            aggregated_state: 加权平均后的LoRA状态字典
        """
        self.global_lora_state = aggregated_state

        # 重置异构相关属性，避免切片错误
        self.client_rank_config = {}
        self.rank_offsets = {}
        self.global_lora_by_layer = {}

        # 保留兼容属性（取第一个可用的A/B矩阵）
        for key, tensor in aggregated_state.items():
            if 'lora_A' in key and self.global_lora_A is None:
                self.global_lora_A = tensor
            elif 'lora_B' in key and self.global_lora_B is None:
                self.global_lora_B = tensor

    def _update_global_lora_concat(self, aggregated_state: Dict[str, torch.Tensor]):
        """
        更新全局LoRA参数（拼接矩阵版本）

        保存完整的拼接矩阵，不再取第一个
        """
        self.global_lora_state = aggregated_state

        # 按层组织，便于后续切片
        self.global_lora_by_layer = {}
        for key, tensor in aggregated_state.items():
            if 'lora_A' in key or 'lora_B' in key:
                parts = key.split('.')
                for i, part in enumerate(parts):
                    if part.isdigit():
                        layer_idx = int(part)
                        if layer_idx not in self.global_lora_by_layer:
                            self.global_lora_by_layer[layer_idx] = {}
                        self.global_lora_by_layer[layer_idx][key] = tensor
                        break

        # 更新global_lora_A和global_lora_B（用于兼容）
        # 取第一个layer的拼接矩阵作为代表
        if self.global_lora_by_layer:
            first_layer = min(self.global_lora_by_layer.keys())
            layer_state = self.global_lora_by_layer[first_layer]
            for key, tensor in layer_state.items():
                if 'lora_A' in key:
                    self.global_lora_A = tensor
                elif 'lora_B' in key:
                    self.global_lora_B = tensor

    def _update_global_lora(self, aggregated_state: Dict[str, torch.Tensor]):
        """更新全局LoRA参数（支持异构rank）- 兼容接口"""
        self._update_global_lora_concat(aggregated_state)

    def get_lora_for_client(self, client_id: int) -> Dict[str, torch.Tensor]:
        """
        获取指定客户端的LoRA参数切片（从拼接矩阵中提取）

        实现:
        - A矩阵: 沿dim=0切片 [offset:offset+rank, :]
        - B矩阵: 沿dim=1切片 [:, offset:offset+rank]

        Returns:
            该客户端对应的LoRA参数切片
        """
        # 线程安全：使用读锁保护全局状态
        with self._lock:
            # 如果没有全局状态，返回空字典
            if not self.global_lora_state:
                self.logger.warning(f"No global LoRA state available for client {client_id}")
                return {}

            # 如果没有异构配置，直接返回全局（同质场景）
            if not self.client_rank_config or client_id not in self.client_rank_config:
                self.logger.debug(f"Client {client_id} not in heterogeneous config, returning global state")
                return self.global_lora_state.copy()

            # 检查客户端是否有rank配置
            if not self.client_rank_config.get(client_id):
                self.logger.warning(f"Client {client_id} has empty rank config, returning global state")
                return self.global_lora_state.copy()

            client_state = {}
            offsets = self.rank_offsets.get(client_id, {})

            # 遍历所有层
            layer_indices = list(self.global_lora_by_layer.keys()) if self.global_lora_by_layer else []
            if not layer_indices:
                # 尝试从global_lora_state推断层索引
                for key in self.global_lora_state.keys():
                    if 'lora_A' in key or 'lora_B' in key:
                        parts = key.split('.')
                        for part in parts:
                            if part.startswith('layer_'):
                                layer_indices.append(int(part.replace('layer_', '')))
                                break
                layer_indices = list(set(layer_indices))

            for layer_idx in layer_indices:
                a_key = f'layer_{layer_idx}.lora_A'
                b_key = f'layer_{layer_idx}.lora_B'

                # 提取A矩阵切片
                if a_key in self.global_lora_state:
                    full_tensor = self.global_lora_state[a_key]
                    if f'layer_{layer_idx}_A' in offsets:
                        offset = offsets[f'layer_{layer_idx}_A']
                        rank = offsets[f'layer_{layer_idx}_A_rank']
                        # 验证维度
                        if offset + rank > full_tensor.shape[0]:
                            self.logger.error(
                                f"Client {client_id} A matrix slice out of bounds: "
                                f"offset={offset}, rank={rank}, shape={full_tensor.shape}"
                            )
                            continue
                        # A沿dim=0拼接，切片[ offset:offset+rank , : ]
                        client_state[a_key] = full_tensor[offset:offset + rank, :].clone()
                    else:
                        # 该客户端没有A矩阵配置，使用全局第一个
                        self.logger.warning(
                            f"Client {client_id} missing A config for layer {layer_idx}, using global"
                        )
                        client_state[a_key] = full_tensor[0:min(8, full_tensor.shape[0]), :].clone()

                # 提取B矩阵切片
                if b_key in self.global_lora_state:
                    full_tensor = self.global_lora_state[b_key]
                    if f'layer_{layer_idx}_B' in offsets:
                        offset = offsets[f'layer_{layer_idx}_B']
                        rank = offsets[f'layer_{layer_idx}_B_rank']
                        # 验证维度
                        if offset + rank > full_tensor.shape[1]:
                            self.logger.error(
                                f"Client {client_id} B matrix slice out of bounds: "
                                f"offset={offset}, rank={rank}, shape={full_tensor.shape}"
                            )
                            continue
                        # B沿dim=1拼接，切片[ : , offset:offset+rank ]
                        client_state[b_key] = full_tensor[:, offset:offset + rank].clone()
                    else:
                        # 该客户端没有B矩阵配置，使用全局第一个
                        self.logger.warning(
                            f"Client {client_id} missing B config for layer {layer_idx}, using global"
                        )
                        client_state[b_key] = full_tensor[:, 0:min(8, full_tensor.shape[1])].clone()

            if not client_state:
                self.logger.warning(f"Client {client_id} got empty LoRA slice, returning global state")
                return self.global_lora_state.copy()

            return client_state

    def get_global_lora(self) -> Dict[str, Any]:
        """获取全局LoRA参数"""
        return {
            'lora_A': self.global_lora_A,
            'lora_B': self.global_lora_B,
            'version': self.current_version
        }

    def get_lora_state_dict(self) -> Dict[str, torch.Tensor]:
        """获取全局LoRA状态字典 (完整拼接版本)"""
        return self.global_lora_state

    def get_lora_state_dict_for_client(self, client_id: int) -> Dict[str, torch.Tensor]:
        """获取指定客户端的LoRA状态字典（切片版本）"""
        return self.get_lora_for_client(client_id)

    def _extract_layer_idx(self, key: str) -> int:
        """从键名提取层号"""
        parts = key.split('.')
        for i, part in enumerate(parts):
            if part.isdigit():
                return int(part)
        return 0

    def _verify_hsplitlora_math(
        self,
        grads_by_layer: Dict,
        total_data_size: int
    ):
        """
        HSplitLoRA数学正确性验证

        验证：拼接后的 B @ A 应等于各客户端 (B_i @ A_i) 加权之和
        这是HSplitLoRA Noise-free Aggregation的核心性质

        Args:
            grads_by_layer: 按层和类型分组的梯度
            total_data_size: 总数据大小
        """
        for layer_idx, matrices in grads_by_layer.items():
            if not matrices['A'] or not matrices['B']:
                continue

            try:
                # 计算拼接矩阵的乘积 B_concat @ A_concat
                sorted_a = sorted(matrices['A'], key=lambda x: x['client_id'])
                sorted_b = sorted(matrices['B'], key=lambda x: x['client_id'])

                a_concat = torch.cat([m['tensor'] for m in sorted_a], dim=0)
                b_concat = torch.cat([m['tensor'] for m in sorted_b], dim=1)

                # 拼接矩阵的乘积
                product_concat = torch.mm(b_concat, a_concat)  # [d_in, d_out]

                # 计算各客户端乘积的加权和
                # 注意：tensor已经预加权，需要除以weight恢复原始值后再计算
                weighted_sum = torch.zeros_like(product_concat)
                for m_a, m_b in zip(sorted_a, sorted_b):
                    # 从预加权tensor恢复原始梯度（除以之前乘的weight）
                    original_a = m_a['tensor'] / m_a['weight']
                    original_b = m_b['tensor'] / m_b['weight']
                    weight = m_a['weight']  # 预存储的权重

                    product = torch.mm(original_b, original_a)  # [d_in, d_out]
                    weighted_sum += product * weight

                # 验证误差
                diff = (product_concat - weighted_sum).abs().max().item()
                self.logger.debug(
                    f"HSplitLoRA math verify layer {layer_idx}: "
                    f"max_diff={diff:.2e} (should be < 1e-5)"
                )

                if diff > 1e-5:
                    self.logger.warning(
                        f"HSplitLoRA math verification failed for layer {layer_idx}: "
                        f"max_diff={diff:.2e}"
                    )

            except RuntimeError as e:
                self.logger.error(f"HSplitLoRA拼接矩阵乘法验证失败: {e}")

    def get_statistics(self) -> Dict[str, Any]:
        """获取统计信息"""
        return {
            'current_version': self.current_version,
            'total_aggregations': self.total_aggregations,
            'total_clients_served': self.total_clients_served,
            'buffer_size': len(self.client_updates),
            'enable_heterogeneous': self.enable_heterogeneous,
            'lora_rank': self.lora_rank,
            'aggregation_interval': self.aggregation_interval,
            'client_rank_config': self.client_rank_config,
            'rank_offsets': {cid: {k: v for k, v in offs.items() if not k.endswith('_rank')}
                           for cid, offs in self.rank_offsets.items()}
        }

    def reset(self):
        """重置服务器状态"""
        self.client_updates = {}
        self.client_data_sizes = {}
        self.client_rank_config = {}
        self.rank_offsets = {}
        self.global_lora_state = {}
        self.global_lora_by_layer = {}
        self.current_version = 0

    def __repr__(self) -> str:
        return (
            f"AggregationServer("
            f"version={self.current_version}, "
            f"total_aggregations={self.total_aggregations}, "
            f"heterogeneous={self.enable_heterogeneous})"
        )
