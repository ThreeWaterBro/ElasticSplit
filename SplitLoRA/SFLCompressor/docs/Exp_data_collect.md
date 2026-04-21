之前讨论中**没有**系统化的实验数据收集规范——我们聊过每个实验的"目标指标"（如 NMSE、PPL），但没明确过 agent 实施时要在代码里埋哪些 logging 点、以什么频率记录、存成什么格式。下面补齐这份规范。

---

# 第四章实验数据收集规范

> 本文档定义六组实验（E4-1 ~ E4-6）的**数据收集清单**，包括：每组实验的必收指标、记录频率、存储格式、以及 agent 需要在代码中插桩的位置。

---

## 0. 通用规范

### 0.1 存储格式约定

所有实验数据使用**两级存储**：

1. **实时日志（JSONL）**：每个 step/epoch 一行 JSON，便于流式分析
```
./experiments/{exp_id}/{run_id}/log_steps.jsonl    # step 级
./experiments/{exp_id}/{run_id}/log_epochs.jsonl   # epoch 级
```

2. **最终汇总（JSON + CSV）**：实验结束后汇总为一份可直接导入论文表格的文件
```
./experiments/{exp_id}/{run_id}/summary.json       # 结构化汇总
./experiments/{exp_id}/summary_table.csv           # 跨 run 汇总（供论文表格用）
```

### 0.2 命名规范

```
exp_id:  E4-1, E4-2, ..., E4-6
run_id:  {关键配置}_{seed}       # 如 "beta0.1_bw300_seed42"
```

### 0.3 强制通用字段（每条日志都要含）

```json
{
  "exp_id": "E4-3",
  "run_id": "beta0.1_seed42",
  "global_step": 1234,
  "epoch": 2,
  "timestamp": "2026-04-21T14:30:15",
  "wall_clock_sec": 3600.5,
  "gpu_mem_mb": 12800
}
```

### 0.4 随机种子要求

**每组实验至少 3 个 seed（42, 123, 456）**，最终结果报告 mean ± std。Agent 在代码中必须：
- 在实验启动时读取 seed 参数
- 设置 `torch.manual_seed`, `numpy.random.seed`, `random.seed`
- 在 `summary.json` 中记录使用的 seed

---

## 1. E4-1：SFL 通信瓶颈量化 （已完成可跳过）

### 1.1 实验目标

测量 GPT-2 Small 在不同分割点处的单步传输数据量，论证通信瓶颈的实质性。

### 1.2 必收指标

| 指标 | 维度 | 说明 |
|---|---|---|
| `activation_size_mb` | per cut_layer | 单 step 激活值传输量 |
| `gradient_size_mb` | per cut_layer | 单 step 梯度传输量 |
| `total_per_step_mb` | per cut_layer | activation + gradient |
| `cumulative_per_epoch_gb` | per cut_layer | 单 epoch 累积 |
| `cumulative_per_training_gb` | per cut_layer, per (N_clients) | 完整训练累积（对比 FL baseline） |
| `baseline_fl_comm_gb` | 标量 | FL 50 轮微调通信量（对比基线） |

### 1.3 实验配置矩阵

| 变量 | 取值 | 说明 |
|---|---|---|
| `cut_layer` | {1, 3, 6, 9} | 覆盖浅/中/深三档 |
| `batch_size` | 8 | 固定 |
| `seq_len` | 128, 256, 512 | **三种序列长度** |
| `precision` | FP32, FP16 | **两种精度** |

共 **4 × 3 × 2 = 24 组配置**。

### 1.4 Agent 插桩位置

```python
# 在 client 前向完成后，打印激活值张量形状和字节数
logger.log("E4-1", {
    "cut_layer": cut_layer,
    "seq_len": seq_len,
    "batch_size": batch_size,
    "precision": precision,
    "activation_shape": list(h.shape),
    "activation_bytes": h.element_size() * h.numel(),
    "activation_size_mb": h.element_size() * h.numel() / (1024**2),
})

# 在 server 反向完成后，同样记录梯度
logger.log("E4-1", {
    "gradient_shape": list(g.shape),
    "gradient_bytes": g.element_size() * g.numel(),
    "gradient_size_mb": g.element_size() * g.numel() / (1024**2),
})
```

### 1.5 汇总输出

输出 `summary_table.csv`，字段：

```
cut_layer, seq_len, precision, act_mb, grad_mb, total_mb, epoch_gb, total_training_gb, ratio_vs_fl
```

### 1.6 论文表 4-1 所需的衍生指标

- **SFL 单 epoch 通信量 / FL 50 轮通信量**的比值（数量级对比）
- 不同 cut_layer 之间的通信量差异（论文论证"单纯调整分割点无法缓解"需要）

---

## 2. E4-2：朴素压缩方法的精度代价（已完成可跳过）

### 2.1 实验目标

量化 FP16、INT8、INT4、Top-K 在 SFL-LoRA 微调场景下的精度-压缩比权衡。

### 2.2 必收指标

| 指标 | 收集频率 | 说明 |
|---|---|---|
| `train_loss` | per step | 任务损失 |
| `val_ppl` | per epoch | 验证集 PPL |
| `val_ppl_final` | run 结束 | 收敛后 PPL |
| `compression_ratio` | 标量（配置） | 固定压缩比 |
| `comm_per_step_mb` | per step | 压缩后单 step 传输量 |
| `cumulative_comm_gb` | per step | 累积传输量 |
| `quantization_error_mse` | per step（可选） | 量化引入的数值误差 |
| `sparsity_topk_mask` | per step（Top-K 专用） | 实际保留的非零元素占比 |

### 2.3 实验配置矩阵

| 方法 | 配置 | 压缩比 |
|---|---|---|
| 无压缩 (FP32) | baseline | 1.0× |
| FP16 | 半精度 | 2.0× |
| INT8 量化 | symmetric | 4.0× |
| INT4 量化 | symmetric | 8.0× |
| Top-K 50% | 按幅值 | 2.0× |
| Top-K 10% | 按幅值 | 10.0× |

共 **6 种方法 × 3 seeds = 18 次训练**。

### 2.4 Agent 插桩位置

```python
# 每个 step 压缩后立即记录
if compression_method != "none":
    compressed_bytes = h_compressed.element_size() * h_compressed.numel()
    if compression_method.startswith("topk"):
        mask = (h_compressed != 0).float()
        logger.log("E4-2", {
            "sparsity_mask_ratio": mask.mean().item(),
        })
    logger.log("E4-2", {
        "compression_method": compression_method,
        "compression_ratio": original_bytes / compressed_bytes,
        "comm_per_step_mb": compressed_bytes / (1024**2),
    })
```

### 2.5 汇总输出（对应论文表 4-2）

```
method, compression_ratio, comm_per_step_mb, converged_ppl, delta_ppl
```

### 2.6 论文表 4-2 所需衍生指标

- `delta_ppl = converged_ppl - baseline_ppl`
- 三个 seed 的 mean ± std

---

## 3. E4-3：固定 β 的率-失真权衡

### 3.1 实验目标

扫描不同固定 β 值下的压缩比、重建 MSE、PPL，验证 β 作为率失真控制旋钮的有效性，为 β-Adaptive 三档取值选型。

### 3.2 必收指标

| 指标 | 收集频率 | 说明 |
|---|---|---|
| `beta` | 标量（配置） | 本 run 的固定 β |
| `train_loss` | per step | 任务损失 |
| `vib_mse` | per step | 重建 MSE |
| `vib_kl` | per step | KL 散度 |
| `vib_nmse` | per step | MSE / Var(h) 归一化 |
| `val_ppl` | per epoch | 验证 PPL |
| `val_ppl_final` | run 结束 | 收敛后 PPL |
| `effective_compression_ratio` | per step | 实际综合压缩比 |
| `z_norm_stats` | per 100 step | `z` 的 mean / std / max |
| `mu_stats` | per 100 step | `μ_e` 的 mean / std |
| `sigma_stats` | per 100 step | `σ_e` 的 mean / std |

### 3.3 实验配置矩阵

| 变量 | 取值 |
|---|---|
| `beta` | {0.01, 0.05, 0.1, 0.5, 1.0} |
| `bandwidth` | 300 Mbps 恒定（排除带宽干扰） |
| `seed` | {42, 123, 456} |

共 **5 × 3 = 15 次训练**。

### 3.4 Agent 插桩位置

```python
# 在 train_step 返回前记录
logger.log("E4-3", {
    "beta": beta_current,
    "vib_mse": vib_out['mse'].item(),
    "vib_kl": vib_out['kl'].item(),
    "vib_nmse": vib_out['mse'].item() / h_var_baseline,
    "effective_compression_ratio": compute_effective_cr(compressor),
})

# 每 100 步记录 z/mu/sigma 统计
if global_step % 100 == 0:
    with torch.no_grad():
        logger.log("E4-3", {
            "z_mean": z.mean().item(),
            "z_std": z.std().item(),
            "z_max_abs": z.abs().max().item(),
            "mu_mean": mu.mean().item(),
            "mu_std": mu.std().item(),
            "sigma_mean": torch.exp(0.5 * logvar).mean().item(),
            "sigma_std": torch.exp(0.5 * logvar).std().item(),
        })
```

### 3.5 汇总输出（对应论文表 4-4 + 图 4-6）

**表 4-4 所需**：
```
beta, compression_ratio, vib_nmse_final, val_ppl_final, delta_ppl (mean±std over 3 seeds)
```

**图 4-6 率-失真曲线所需**：
```
x: compression_ratio (log scale)
y: delta_ppl
点：每个 β 一个点（聚合 3 seed）
```

### 3.6 关键拐点的识别

Agent 需在 summary 中额外计算并输出：
- **率失真曲线拐点**（ΔPPL 开始超线性增长的 β 值）
- **β-Adaptive 三档建议取值**（基于曲线形态自动推荐）

---

## 4. E4-4：β-Adaptive vs 固定 β

### 4.1 实验目标

在三类带宽场景下对比 β-Adaptive 与三个固定 β，验证动态调度的综合增益。

### 4.2 必收指标

| 指标 | 收集频率 | 说明 |
|---|---|---|
| `strategy` | 标量（配置） | "fixed_0.01" / "fixed_0.1" / "fixed_0.5" / "adaptive" |
| `bandwidth_mbps` | per step | 实时带宽 |
| `beta_used` | per step | 当前步实际使用的 β |
| `train_loss` | per step | 任务损失 |
| `vib_mse` | per step | 重建 MSE |
| `comm_volume_mb` | per step | 当步传输量（受 β 影响） |
| `comm_latency_ms` | per step | 通信延迟（基于带宽 + 传输量） |
| `cumulative_comm_gb` | per step | 累积传输量 |
| `cumulative_time_sec` | per step | 累积训练时间 |
| `val_ppl_final` | run 结束 | 收敛后 PPL |
| `beta_switch_count` | run 结束 | β-Adaptive 策略下档位切换次数 |

### 4.3 实验配置矩阵

| 策略 | 带宽场景 | 总 run 数 |
|---|---|---|
| fixed β=0.01 | {low=100, mid=300, high=600} Mbps 各一次 | 3 |
| fixed β=0.1 | 同上 | 3 |
| fixed β=0.5 | 同上 | 3 |
| β-Adaptive | 同上 | 3 |

共 **4 × 3 × 3 seeds = 36 次训练**。

### 4.4 Agent 插桩位置

```python
# 在 train_step 记录带宽和 beta
logger.log("E4-4", {
    "strategy": strategy_name,
    "bandwidth_mbps": bandwidth,
    "beta_used": beta_current,
    "comm_volume_mb": packet.total_elements() * 4 / (1024**2),  # FP32
    "comm_latency_ms": (comm_volume_mb * 8) / bandwidth * 1000,  # 转为 ms
})

# β-Adaptive 档位切换监控
if strategy_name == "adaptive":
    if current_beta != last_beta:
        beta_switch_count += 1
        logger.log("E4-4", {"beta_switch": True, "from": last_beta, "to": current_beta})
    last_beta = current_beta
```

### 4.5 汇总输出（对应论文表 4-5）

```
strategy, bw_scenario, val_ppl_final, avg_comm_mb_per_step, total_time_min, beta_switch_count
```

按带宽场景分组比较：β-Adaptive 应在**平均 ΔPPL** 和**平均延迟**两个综合指标上优于任何单一固定 β。

---

## 5. E4-5：在线适应必要性

### 5.1 实验目标

对比"仅预训练"、"每 50 步影子更新"、"每 10 步影子更新"三种策略，验证影子更新对应对分布漂移的必要性。

### 5.2 必收指标

| 指标 | 收集频率 | 说明 |
|---|---|---|
| `shadow_strategy` | 标量（配置） | "none" / "freq50" / "freq10" |
| `shadow_triggered` | per step | 本步是否触发了影子更新 |
| `shadow_update_count` | per step 累积 | 累积触发次数 |
| `vib_mse` | per step | **关键**：反映分布漂移 |
| `vib_nmse` | per step | 归一化 MSE |
| `shadow_avg_mse` | per 影子更新 | 影子更新内部的 MSE |
| `shadow_avg_loss` | per 影子更新 | 影子更新内部的 VIB loss |
| `val_ppl` | per epoch | 验证 PPL（**按 epoch 的曲线**是核心图表） |
| `val_ppl_final` | run 结束 | 收敛后 PPL |
| `activation_drift_metric` | per 1000 step | **关键**：激活值分布漂移度量 |

### 5.3 激活值漂移度量（专属指标）

E4-5 需要显式度量分布漂移，agent 需要在代码中实现：

```python
class DriftTracker:
    """每 1000 步对比当前激活值 moments 与 M1 baseline 的差异"""
    def __init__(self, baseline_h_stats):
        self.baseline_mean = baseline_h_stats['mean']  # from M1 collection
        self.baseline_std = baseline_h_stats['std']
    
    def compute_drift(self, h_current):
        # 用 Wasserstein-1 距离或简单的 moment 差异
        cur_mean = h_current.mean().item()
        cur_std = h_current.std().item()
        mean_drift = abs(cur_mean - self.baseline_mean) / self.baseline_std
        std_drift = abs(cur_std - self.baseline_std) / self.baseline_std
        return mean_drift + std_drift  # 聚合指标
```

### 5.4 实验配置矩阵

| 策略 | 带宽 | β | Seeds |
|---|---|---|---|
| 仅预训练 (update_freq=∞) | 300 Mbps 恒定 | 0.1 固定 | 3 |
| 每 50 步影子更新 | 同上 | 同上 | 3 |
| 每 10 步影子更新 | 同上 | 同上 | 3 |

共 **3 × 3 = 9 次训练**。排除带宽和 β 变量以隔离影子更新的独立贡献。

### 5.5 汇总输出（对应论文表 4-6 + 图 4-7）

**表 4-6**：
```
shadow_strategy, shadow_trigger_count, vib_mse_early (first 10% training), 
vib_mse_late (last 10% training), val_ppl_final
```

**图 4-7（双 y 轴折线）**：
- x: training epoch
- y1 (左): val_ppl
- y2 (右): vib_mse 或 activation_drift_metric
- 三条线：三种策略

### 5.6 关键验证点

E4-5 的**核心论证**在于**仅预训练组的 MSE 末期显著上升**：
- 若"仅预训练"组 MSE 末期 < 2× 初期 → 漂移不严重，影子更新价值弱
- 若"仅预训练"组 MSE 末期 > 3× 初期 → 漂移严重，影子更新价值大
- Agent 需要在 summary 中自动计算这个比值

---

## 6. E4-6：双阶段正交压缩消融

### 6.1 实验目标

分别关闭 Token 选择、VIB 编码，验证两阶段的独立贡献与正交性。

### 6.2 必收指标

| 指标 | 收集频率 | 说明 |
|---|---|---|
| `ablation_mode` | 标量（配置） | "full" / "token_only" / "vib_only" / "none" |
| `sequence_compression_ratio` | 标量 | Token 选择贡献的压缩比 |
| `feature_compression_ratio` | 标量 | VIB 编码贡献的压缩比 |
| `total_compression_ratio` | 标量 | 综合压缩比 |
| `val_ppl_final` | run 结束 | 收敛后 PPL |
| `delta_ppl` | run 结束 | 相对无压缩的 PPL 增量 |
| `single_step_latency_ms` | per step | 单步总延迟 |
| `comm_latency_ms` | per step | 通信延迟 |
| `compression_latency_ms` | per step | 压缩/解压计算延迟 |

### 6.3 实验配置矩阵

| 模式 | γ (token) | d_z (feat) | 理论压缩比 |
|---|---|---|---|
| 无压缩 | 1.0 | 768 (=d) | 1× |
| 仅 Token 选择 | 0.25 | 768 | 4× |
| 仅 VIB 编码 | 1.0 | 96 | 8× |
| 完整双阶段 | 0.25 | 96 | 32× |

**其他固定**：β=0.1, bandwidth=300Mbps, 3 seeds

共 **4 × 3 = 12 次训练**。

### 6.4 Agent 插桩位置

这需要在 `SFLCompressor` 上加 `ablation_mode` 参数：

```python
class SFLCompressor(nn.Module):
    def __init__(self, ..., ablation_mode: str = "full"):
        self.ablation_mode = ablation_mode
    
    def client_compress(self, h, alpha):
        if self.ablation_mode == "none":
            return CompressedPacket(z=h, h_agg=None, keep_idx=None)
        elif self.ablation_mode == "token_only":
            select_out = self.token_selector(h, alpha)
            return CompressedPacket(
                z=select_out.h_selected,  # 不过 VIB
                h_agg=select_out.h_selected[:, -1:, :],
                keep_idx=select_out.keep_idx,
            )
        elif self.ablation_mode == "vib_only":
            # h 不过 token selector，直接进 VIB
            mu, logvar = self.vib.encoder(h.detach())
            z = self.vib.reparameterize(mu, logvar) if self.training else mu
            return CompressedPacket(
                z=z, h_agg=None, keep_idx=None,
            )
        else:  # "full"
            # 原实现
            ...
```

对应的 `server_decompress` 也需要分支处理。

### 6.5 汇总输出（对应论文表 4-7）

```
ablation_mode, seq_compression, feat_compression, total_compression, 
val_ppl_final, delta_ppl, avg_step_latency_ms
```

### 6.6 关键分析指标（需 agent 自动计算）

- **正交性验证**：若 `Δ_full ≈ Δ_token_only + Δ_vib_only`，说明两阶段精度损失近似可加，支持正交假设
- **超线性/次线性判断**：
  - `Δ_full < Δ_token_only + Δ_vib_only` → 超线性增益（两阶段互补）
  - `Δ_full > Δ_token_only + Δ_vib_only` → 次线性（两阶段精度耦合）

---

## 7. 统一的 Logger 接口设计

建议 agent 实现一个统一的 logger 类，所有实验复用：

```python
# sfl_compressor/utils/experiment_logger.py

import json
import os
import time
from pathlib import Path
from typing import Dict, Any

class ExperimentLogger:
    def __init__(self, exp_id: str, run_id: str, log_dir: str = "./experiments"):
        self.exp_id = exp_id
        self.run_id = run_id
        self.base_dir = Path(log_dir) / exp_id / run_id
        self.base_dir.mkdir(parents=True, exist_ok=True)
        
        self.step_log_path = self.base_dir / "log_steps.jsonl"
        self.epoch_log_path = self.base_dir / "log_epochs.jsonl"
        self.summary_path = self.base_dir / "summary.json"
        
        self.start_time = time.time()
        self.step_buffer = []  # 缓冲，避免每步 I/O
        self.buffer_size = 100
    
    def log_step(self, data: Dict[str, Any]):
        """记录 step 级数据"""
        data['wall_clock_sec'] = time.time() - self.start_time
        self.step_buffer.append(data)
        if len(self.step_buffer) >= self.buffer_size:
            self._flush_steps()
    
    def log_epoch(self, data: Dict[str, Any]):
        """记录 epoch 级数据（立即写入）"""
        data['wall_clock_sec'] = time.time() - self.start_time
        with open(self.epoch_log_path, 'a') as f:
            f.write(json.dumps(data) + '\n')
    
    def _flush_steps(self):
        with open(self.step_log_path, 'a') as f:
            for item in self.step_buffer:
                f.write(json.dumps(item) + '\n')
        self.step_buffer.clear()
    
    def save_summary(self, summary: Dict[str, Any]):
        """run 结束时保存汇总"""
        self._flush_steps()
        summary['total_wall_clock_sec'] = time.time() - self.start_time
        with open(self.summary_path, 'w') as f:
            json.dump(summary, f, indent=2)
    
    def __del__(self):
        self._flush_steps()
```

### 7.1 统一调用方式

```python
# 实验脚本开头
logger = ExperimentLogger(exp_id="E4-3", run_id=f"beta{beta}_seed{seed}")

# 训练循环中
for step in range(total_steps):
    metrics = trainer.train_step(...)
    logger.log_step({
        "global_step": step,
        **metrics,
    })

# epoch 结束
logger.log_epoch({
    "epoch": epoch,
    "val_ppl": val_ppl,
    "avg_train_loss": avg_loss,
})

# run 结束
logger.save_summary({
    "exp_id": "E4-3",
    "config": {...},
    "final_metrics": {...},
    "seed": seed,
})
```

---

## 8. 跨 run 汇总脚本（后处理）

每组实验结束后，agent 需要额外提供一个汇总脚本：

```python
# scripts/aggregate_e4_results.py
"""
扫描 ./experiments/{exp_id}/ 下所有 run 的 summary.json，
聚合为一份 CSV 供论文表格直接使用。
"""

def aggregate_experiment(exp_id: str):
    exp_dir = Path(f"./experiments/{exp_id}")
    summaries = []
    for run_dir in exp_dir.iterdir():
        if run_dir.is_dir():
            summary_file = run_dir / "summary.json"
            if summary_file.exists():
                with open(summary_file) as f:
                    summaries.append(json.load(f))
    
    # 按配置分组，聚合 3 seed 的 mean ± std
    df = pd.DataFrame(summaries)
    grouped = df.groupby([non_seed_config_cols]).agg(['mean', 'std'])
    grouped.to_csv(exp_dir / "summary_table.csv")
    return grouped
```

---

## 9. 总训练次数与时间估算

| 实验 | Run 数 | 单 run 时间 | 总时间 |
|---|---|---|---|
| E4-1 | 24 (纯测量，无训练) | 10 min | ~4 小时 |
| E4-2 | 18 | 2 小时 | ~36 小时 |
| E4-3 | 15 | 2 小时 | ~30 小时 |
| E4-4 | 36 | 2 小时 | ~72 小时 |
| E4-5 | 9 | 2 小时 | ~18 小时 |
| E4-6 | 12 | 2 小时 | ~24 小时 |
| **合计** | **114 次训练** | | **~7-8 GPU 天** |

> 建议：E4-1 优先跑（快速验证）；E4-2 可用 PHASE 1 已有数据直接填表；E4-3/E4-6 并行跑；E4-4/E4-5 最后集中跑。

---

## 10. Agent 实施 Checklist

给 agent 补充 logging 代码时，按以下顺序：

- [ ] 实现 `ExperimentLogger` 统一接口
- [ ] 在 `SFLTrainerWithCompression.train_step` 中插桩通用指标
- [ ] 为每组实验创建独立脚本 `scripts/run_e4_{id}.py`
- [ ] 实现汇总后处理脚本 `scripts/aggregate_e4_results.py`
- [ ] E4-5 需额外实现 `DriftTracker` 类
- [ ] E4-6 需在 `SFLCompressor` 加 `ablation_mode` 参数并改造 compress/decompress
- [ ] 所有实验脚本必须支持 `--seed` 命令行参数
- [ ] 所有实验脚本结束时必须调用 `logger.save_summary()`
- [ ] 验证 summary CSV 字段与论文表 4-1 ~ 4-7 的列完全对应

---

**本文档到此结束。Agent 在补充数据收集代码时应严格遵循第 0 节通用规范和各实验节的字段清单。任何新增的指标都应同步更新本文档。**