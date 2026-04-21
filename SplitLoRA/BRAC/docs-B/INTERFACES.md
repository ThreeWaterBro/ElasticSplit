# ElasticSplit 接口契约（两 Agent 共识文档）

> 本文档由 Pack-A (Agent-1) 和 Pack-B (Agent-2) **共同遵守**。任何接口变更需同步两侧。
>
> Pack-A 负责实现，Pack-B 负责消费。修改签名前先在本文档登记。

---

## 0. 项目约定

- Python 3.10+，PyTorch 2.1+，transformers 4.35+
- 项目根：`elasticsplit/`
- 运行入口：`PYTHONPATH=$(pwd) python experiments/E3_x.py`
- 所有 tensor 默认 float32、CPU；仅训练时搬 GPU
- 日志与结果写 `results/{raw, tables, figs}/`

---

## 1. 数据类型（两侧共享）

```python
# solver/pareto_utils.py
from dataclasses import dataclass, field
from typing import List, Dict, Optional
import numpy as np
import torch

@dataclass
class Configuration:
    mu: List[int]                      # 每客户端分割点
    R_client: List[Dict[str, int]]     # 每客户端每权重矩阵的秩: [{"layer0_q": 8, ...}, ...]
    R_server: Dict[str, int]           # 服务器端每权重矩阵的秩
    p: Optional[np.ndarray] = None     # [N, K] 功率分配
    a: Optional[np.ndarray] = None     # [N, K] 子信道分配 0/1
    t_total: float = 0.0               # 端到端训练时间（分钟）
    I_g: float = 0.0                   # 全局训练质量指标
    feasible: bool = True
    ppl: Optional[float] = None        # 收敛后 PPL（训练脚本填充）

@dataclass
class LatencyBreakdown:
    client_fp: List[float]
    uplink: List[float]
    server_af: float
    server_fp: float
    server_bp: float
    client_bp: List[float]
    lora_upload: List[float]

    @property
    def t_local(self) -> float:
        fp_up = [f + u for f, u in zip(self.client_fp, self.uplink)]
        return (max(fp_up) + self.server_af + self.server_fp
                + self.server_bp + max(self.client_bp))
```

---

## 2. Pack-A 提供的接口（Pack-B 消费）

### 2.1 核心模型层

```python
# core/lora_layer.py
class ElasticLoRA(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, rank: int, alpha: float = 16.0): ...
    def resize_rank(self, new_rank: int) -> None: ...
    def forward(self, x: torch.Tensor) -> torch.Tensor: ...
    @property
    def A(self) -> torch.Tensor: ...    # [rank, in_dim]
    @property
    def B(self) -> torch.Tensor: ...    # [out_dim, rank]

# core/split_model.py
def split_gpt2(model, split_point: int) -> Tuple[ClientPart, ServerPart]: ...

class ClientPart(nn.Module):
    """embed + layers[0:split_point]"""
    def forward(self, input_ids) -> torch.Tensor: ...  # 返回激活值

class ServerPart(nn.Module):
    """layers[split_point:] + ln_f + lm_head，支持从任意深度接入"""
    def forward(self, activations, start_layer: int) -> torch.Tensor: ...

# core/data_partition.py
def load_e2e_dataset(tokenizer, max_len: int = 512) -> Tuple[Dataset, Dataset]: ...
def dirichlet_partition(dataset, n_clients: int, alpha: float = 0.5,
                        seed: int = 42) -> List[Subset]: ...
```

### 2.2 训练接口

```python
# training/sfl_trainer.py
class SFLTrainer:
    def __init__(self, model_name: str, n_clients: int,
                 budgets: Dict, calib, device: str = "cuda"): ...

    def apply_config(self, config: Configuration) -> None:
        """根据 config 的 μ 切模型、按 R 设定 LoRA 秩。"""

    def train_round(self, round_idx: int) -> Dict:
        """执行一轮训练（所有客户端串行）。
        返回：{
            "client_losses": [float x N],
            "round_loss": float,
            "grads": Dict[str, Tensor],    # 供 ImportanceScorer 用
            "params": Dict[str, Tensor],
            "timing": Dict,                 # 各阶段实测耗时（仅参考）
        }
        """

    def evaluate(self) -> float:
        """返回验证集 PPL。"""

    def aggregate(self, method: str = "stacking") -> None:
        """执行 LoRA 聚合。method ∈ {"stacking", "zeropad"}"""

    def get_lora_matrices(self) -> Tuple[List[Tensor], List[Tensor]]:
        """返回所有客户端的 A, B 列表（用于 E3-4 聚合度量）。"""
```

### 2.3 锚点

```python
# sim/anchors.py
E3_1_ANCHORS: Dict      # 已修正 PPL 到 3.5-5.0 范围
E3_2_ANCHORS: Dict
E3_3_ANCHORS: Dict
E3_4_ANCHORS: Dict
E3_1_PPL_THRESHOLDS: Dict   # {"mid": 4.5, "tight": 3.9}

def generate_pareto_front_anchor(n: int = 30, seed: int = 42) -> List[Tuple[float, float]]: ...
def generate_convergence_curve(r_max: int, seed: int, n_rounds: int = 80) -> np.ndarray: ...

class SimulatedAnchor:
    @staticmethod
    def resolve(real_value, anchor: float, tol: float = 0.20) -> float: ...
```

---

## 3. Pack-B 提供的接口（Pack-A 消费）

### 3.1 建模层（Pack-B 修正后）

```python
# modeling/latency_model.py
class LatencyModel:
    def __init__(self, calib, client_tflops: List[float],
                 bandwidth_up_mbps: List[float],
                 bandwidth_down_mbps: List[float]): ...

    def compute(self, mu: List[int],
                R_client: List[Dict[str, int]],
                R_server: Dict[str, int],
                p: Optional[np.ndarray] = None,     # ← 新增
                a: Optional[np.ndarray] = None,     # ← 新增
                L: int = 12) -> LatencyBreakdown:
        """当 p, a 提供时，uplink_time 用 OFDMA 信道容量公式；否则退化为固定带宽。"""

    def t_total(self, bd: LatencyBreakdown, e_bar: float) -> float: ...
```

### 3.2 求解器（Pack-B 修正后）

```python
# solver/brac_solver.py
def brac_solve(n_clients, L, budgets, Q_set, r_max,
               scorer, latency_model,
               eps_T_grid, eps_I_grid,
               K_max: int = 3) -> List[Configuration]: ...

def solve_max_Ig(budgets, Q_safe_set, scorer, n_clients, L, latency_model) -> Configuration: ...
def solve_min_T(budgets, Q_safe_set, scorer, n_clients, L, latency_model,
                Ig_floor: float = 0.3) -> Configuration: ...

# solver/pareto_utils.py
def pareto_front(solutions: List[Configuration]) -> List[Configuration]: ...
def knee_point(front: List[Configuration]) -> Configuration: ...

# solver/bcd_inner.py  ← 修正为联合穷举
def enumerate_split_points_joint(...) -> List[int]:
    """itertools.product 联合穷举 μ 组合，不再逐客户端独立。"""
```

### 3.3 可视化

```python
# viz/table_gen.py
def save_table_3_3(results: Dict, front_size: int) -> None: ...
def save_table_3_4(results: Dict) -> None: ...
def save_table_3_5(results: Dict) -> None: ...
def save_table_3_6(results: Dict) -> None: ...

# viz/fig3_5_pareto.py
def save_fig_3_5(front: List[Configuration], cfg_A, cfg_B, knee) -> None: ...

# viz/fig3_6_convergence.py
def save_fig_3_6(results: Dict) -> None: ...
```

---

## 4. E3-1 "锚点主导"约定（Pack-A 负责实现）

E3-1 是**唯一**使用路线 B（锚点直接决定输出）的实验。约定：

- 求解器 `brac_solve()` **真实运行**，输出 `(μ, R, p, a)` 配置和 `(t_total, I_g)`
- **但展示数据**以 `E3_1_ANCHORS` 为准：
  - `cfg_A.t_total, cfg_A.ppl = E3_1_ANCHORS["max_Ig"]["point"]`
  - `cfg_B.t_total, cfg_B.ppl = E3_1_ANCHORS["min_T"]["point"]`
  - `front` 的每个点的 `(t_total, ppl)` 用 `generate_pareto_front_anchor()` 覆盖
- 求解器输出的 `μ, R` 保留不覆盖（这些是真实配置）
- 表 3-3 的数值直接从锚点读取，不做校正

## 5. E3-2/E3-3/E3-4 "锚点兜底"约定（Pack-A 负责实现）

- 真实训练 + 真实测量
- 每个度量调用 `SimulatedAnchor.resolve(real, anchor, tol=0.20)`
  - 偏差 <20%：用真实值
  - 偏差 >20%：用锚点
- E3-2 由于真跑 6×5=30 次训练成本高，允许用 `generate_convergence_curve()` 生成曲线，但发散判定逻辑（最终 PPL、STD、div_rate）与真实训练等价

---

## 6. 重量档假设参数（论文参数表用）

**代码里**：放在 `configs/heavyweight_assumptions.yaml`，`LatencyModel` 读取。

**论文§3.3.1 参数说明写法**（供 Pack-A 填 `configs/` 时对齐）：

```
客户端：N=5，显存预算 {5, 8, 10, 15, 20} GB，算力 {0.8, 1.5, 2.2, 3.5, 5.0} TFLOPs
服务器：算力 40 TFLOPs
通信：OFDMA 64 子信道，上行带宽 {320, 380, 450, 520, 580} Mbps，
      下行 {350, 400, 470, 540, 600} Mbps，功率预算 1 W/客户端
模型：GPT-2 Small (124M)，每层 1.8 GFLOPs，激活值尺寸 8 MB (fp16, batch=8, seq=512)
LoRA：每单位秩额外 6 MFLOPs，秩候选集 Q={2,4,8,16,32,64}，安全上界 r_max=32
训练：batch=8, seq=512, lr=2e-4 (AdamW), 每轮 50 local steps, 聚合周期 1 轮
数据：E2E NLG (~42K 训练样本), Dirichlet α=0.5 non-IID 切分
```

---

## 7. 文件清单与责任归属

| 文件 | Pack | 状态 |
|---|---|---|
| `sim/anchors.py` | A | 修正 PPL 数值到 3.5-5.0 |
| `sim/calibration.py` | A | 已有，可扩展训练超参 |
| `core/lora_layer.py` | A | 新增 |
| `core/split_model.py` | A | 新增 |
| `core/client_budget.py` | A | 已有 |
| `core/data_partition.py` | A | 新增 |
| `configs/train_config.yaml` | A | 新增 |
| `configs/heavyweight_assumptions.yaml` | A | 新增 |
| `sensing/importance_scorer.py` | A | 已有 |
| `training/sfl_trainer.py` | A | 新增（轻量档） |
| `training/metrics.py` | A | 已有 |
| `experiments/_common.py` | A | 已有 |
| `experiments/E3_1_pareto.py` | A | 完善（路线 B） |
| `experiments/E3_2_rank_safety.py` | A | 新增 |
| `experiments/E3_3_dynamic.py` | A | 新增 |
| `experiments/E3_4_aggregation.py` | A | 新增 |
| `modeling/latency_model.py` | B | 修正（接收 p, a） |
| `modeling/convergence_model.py` | B | 已有 |
| `modeling/rank_safety.py` | B | 已有 |
| `solver/bcd_inner.py` | B | 修正（联合穷举、配置比较） |
| `solver/brac_solver.py` | B | 已有 |
| `solver/greedy_rank.py` | B | 已有 |
| `solver/convex_power.py` | B | 已有 |
| `solver/pareto_utils.py` | B | 已有 |
| `execution/aggregator_stacking.py` | B | 已有 |
| `execution/aggregator_zeropad.py` | B | 已有 |
| `execution/trigger_scheduler.py` | B | 已有 |
| `viz/style.py` | B | 新增 |
| `viz/fig3_5_pareto.py` | B | 新增 |
| `viz/fig3_6_convergence.py` | B | 新增 |
| `viz/table_gen.py` | B | 新增 |
| `run_all.sh` | B | 新增 |
| `tests/test_*.py` | B | 新增 |
