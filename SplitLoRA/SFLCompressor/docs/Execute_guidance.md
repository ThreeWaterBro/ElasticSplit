# SFLCompressor 实现指导文档（M1-M4 完整路线图）

> 本文档整合 M1~M4 四个里程碑的代码设计、验收标准、调试策略和实验对应关系，作为后续实施工作的**权威参考**。

---

## 文档使用说明

本文档按**实施顺序**而非**功能完整度**组织。严格按 M1 → M2 → M3 → M4 顺序推进，每个里程碑稳定后再进入下一个。任何跳跃式实施都会导致 bug 混杂、难以定位。

---

## 0. 全局架构与设计决策回顾

### 0.1 三个核心架构决策（不可回退）

| 决策 | 选择 | 理由 |
|---|---|---|
| **VIB 训练方式** | **方案 B**：独立 VIB 损失（`MSE + β·KL`），不流过主模型 | 保持主任务与压缩目标的清晰边界；避免 KL 项与任务 loss 冲突 |
| **客户端参数更新路径** | **STE（Straight-Through Estimator）**：`h_for_server = h + (h̃ - h).detach()` | 方案 B 下任务梯度必须绕过 VIB 回传到客户端 LoRA |
| **策略模式** | **策略 B**：全局共享单例 `SFLCompressor` + per-client `ActivationBuffer` | 避免 N 份参数同步噩梦；LN 提供跨客户端的归一化一致性 |

### 0.2 实施范围（不做什么）

- **不做 M5**（反向梯度压缩）—— 前向 Token 选择已天然压缩梯度张量
- **不做动态 cut_layer**（保持 `cut_layer=3` 固定）—— 留给 BRAC 模块负责
- **不做多编码器切换**（类似 Alhussein 的 z/z'）—— 用 β 连续调控替代

### 0.3 关键参数默认值（论文 §4.2.3 对齐）

```
模型:        GPT-2 Small (d=768, L=128, layers=12)
cut_layer:   3
keep_ratio:  γ = 0.25    (Token 保留 k=32 个 + 1 个聚合代表)
d_hidden:    d_h = 192   (d/4)
d_bottleneck: d_z = 96   (d/8)
d_hidden_dec: 256
综合压缩比:   ~32×
β-Adaptive:  {0.01, 0.1, 0.5} 三档
带宽阈值:    {200, 500} Mbps
影子更新:    每 50 步 3-5 次，学习率 1/10
```

---

## 1. 里程碑 M1：VIB 编解码器独立验证

### 1.1 目标

在**不接入 SFL 训练循环**的前提下，独立验证 VIB 架构能否重建 GPT-2 的 `cut_layer=3` 激活值。

### 1.2 文件交付物

```
sfl_compressor/
├── config.py                        # ModelConfig, VIBConfig, CollectionConfig, TrainingConfig
├── models/vib_module.py             # VIBEncoder, VIBDecoder, VIBCompressor
├── data/activation_collector.py     # ActivationCollector, ActivationDataset
├── training/train_vib_offline.py    # M1 训练循环
└── scripts/
    ├── m1_collect_activations.py    # 采集未微调 GPT-2 的激活值
    └── m1_train_vib.py              # 训练 VIB 编解码器
```

### 1.3 执行步骤

```bash
# Step 1: 采集激活值（预计 5-10 分钟）
python scripts/m1_collect_activations.py
# 输出: ./cache/activations/activations.pt  约 800MB (8000 样本 × 128 × 768)

# Step 2: 训练 VIB（预计 30-60 分钟，取决于 GPU）
python scripts/m1_train_vib.py
# 输出: ./checkpoints/m1_vib/vib_offline.pt
```

### 1.4 验收标准

| 指标 | 目标值 | 失败响应 |
|---|---|---|
| **NMSE** (MSE / Var(h)) | **< 0.01** | 先试 `d_bottleneck=192`；再增 `kl_warmup_steps=2000`；最后开 `use_residual_refine=True` |
| **KL 值** | 稳定在 [10, 100] | <1 说明 posterior collapse（β 太大）；>500 说明没压（β 太小） |
| **MSE 单调下降** | 最后 5 epoch 波动 < 5% | 训练曲线在中段震荡 → 降 lr 到 5e-5 |

### 1.5 设计要点回顾

- **KL warmup**：前 500 步 β 线性从 0 增长到 target，避免 posterior collapse
- **logvar clamp**：限制在 `[-10, 10]` 防数值爆炸
- **eval 模式用 `z=mu`**：推理时确定性输出，不引入采样噪声
- **NMSE 归一化**：`MSE / Var(h)` 让不同激活幅度可比

### 1.6 代码关键接口

```python
class VIBCompressor(nn.Module):
    def forward(h)                -> dict            # {h_tilde, mu, logvar, z}
    def compress(h, deterministic) -> (z, mu, logvar)  # 客户端侧调用
    def decompress(z)             -> h_tilde         # 服务器侧调用
    @staticmethod kl_divergence(mu, logvar) -> scalar
    @staticmethod reparameterize(mu, logvar) -> z
```

---

## 2. 里程碑 M2：Token 选择模块独立验证

### 2.1 目标

独立实现注意力引导的 Top-k Token 选择 + 加权聚合 + Unshuffle 回填，**在未微调 GPT-2 上测量不同 γ 对 E2E 验证集 PPL 的影响**，确定 γ 的安全工作区间。

### 2.2 关键设计点

- **Top-k + 加权聚合**（不硬丢弃）：被丢弃的 L-k 个 token 聚合成 1 个代表向量 `h_agg`，与保留的 k 个拼接为 `h_selected ∈ R^{B × (k+1) × d}`
- **Unshuffle 回填策略**：保留位置填入 `h_tilde_keep`，丢弃位置广播填入 `h_agg_reconstructed`
- **注意力分数提取**：式 (4-7) `α_i = (1/H) Σ_h Σ_j A[h, j, i]`，即头维度求均值、query 维度求和
- **drop_idx 无需传输**：可从 `keep_idx + L` 本地推导

### 2.3 文件交付物

```
sfl_compressor/models/token_selector.py  # TokenSelector, TokenSelectOutput
scripts/m2_eval_token_selection.py        # γ 扫描脚本
```

### 2.4 执行步骤

```bash
python scripts/m2_eval_token_selection.py
# 遍历 γ ∈ {1.0, 0.75, 0.5, 0.25, 0.1}，输出 PPL 对比表
```

### 2.5 验收标准：确定 γ 拐点

| γ | k | 压缩比 | 预期 ΔPPL 区间 | 判断 |
|---|---|---|---|---|
| 1.0 | 128 | 1.0× | +0.00 | Baseline |
| 0.75 | 96 | 1.33× | +0.02 ~ +0.05 | 无影响 |
| 0.50 | 64 | 2.00× | +0.05 ~ +0.15 | 安全 |
| 0.25 | 32 | 3.88× | +0.15 ~ +0.50 | **论文默认值，必须可接受** |
| 0.10 | 12 | 9.85× | +0.50 ~ +2.00 | 拐点附近 |

### 2.6 关键实验决策（M3 参数化依据）

- **若 γ=0.25 时 ΔPPL > 1.0**：调大默认 γ 到 0.4 或 0.5
- **关注 ΔPPL 的二阶导数**：γ=0.25→0.1 时如果超线性增长（如 0.3→1.5），M3 中的 `h_agg` 广播放大效应会是主要风险点

### 2.7 代码关键接口

```python
class TokenSelector(nn.Module):
    @staticmethod compute_importance(attention) -> alpha  # 式 (4-7)
    def forward(h, alpha)  -> TokenSelectOutput           # 客户端：选择+聚合
    def unshuffle(h_tilde_selected, keep_idx, drop_idx) -> h_full  # 服务器：回填
```

---

## 3. 里程碑 M3：双阶段集成 + SFL 前向链路

### 3.1 目标

把 TokenSelector + VIBCompressor 串联，接入 BRAC 的 SplitLoRA 训练循环，实现：
1. **双阶段压缩流水线**：`h → Token选择 → VIB压缩 → 传输 → VIB解压 → Unshuffle → h̃`
2. **STE + 双优化器时序**：任务梯度绕过 VIB 回传客户端 LoRA
3. **完整 SFL 训练收敛**

M3 **不包含** β-Adaptive 和影子更新（固定 β=0.1）。

### 3.2 文件交付物

```
sfl_compressor/
├── models/compressor.py                    # SFLCompressor, CompressedPacket
├── training/sfl_integration.py             # SFLTrainerWithCompression (V1)
└── scripts/
    ├── m3_pretrain_vib.py                  # 基于 Token 选择后的数据预训 VIB
    └── m3_sfl_training.py                  # 完整 SFL 训练主入口

BRAC/sfl_compat/                            # 接口适配层
├── __init__.py
├── model_adapter.py                        # build_split_gpt2()
├── data_adapter.py                         # load_e2e_dataloader(), partition_data_dirichlet()
└── client_wrapper.py                       # ClientWrapper (h, alpha) 接口
```

### 3.3 关键时序（每个训练 step）

```
1. h, alpha = client_part(input_ids, attention_mask)
2. h_frozen = h.detach().clone()                     # 冻结副本供 VIB 用
   alpha_frozen = alpha.detach().clone()
3. packet = compressor.client_compress(h, alpha)     # encoder 输入 detach
4. h_tilde = compressor.server_decompress(packet)
5. h_for_server = apply_ste(h, h_tilde)              # STE 注入
6. task_loss = server_part(h_for_server, labels)
7. optimizer_main.zero_grad()
   task_loss.backward()                              # 不 retain_graph
   optimizer_main.step()                             # 更新 LoRA + server
8. vib_out = compressor(h_frozen, alpha_frozen, β)   # 重新 forward
   vib_loss = vib_out['vib_loss']
   optimizer_vib.zero_grad()
   vib_loss.backward()                               # 只更新 encoder/decoder
   optimizer_vib.step()
```

### 3.4 三个必须避免的 Bug（M3 代码已修复）

1. **不要 `retain_graph=True`**：两次 forward 比保留计算图更清晰且无显存泄漏风险
2. **必须 `h.detach().clone()`**：防止 `optimizer_main.step()` 后的参数更新污染 VIB 用的 `h`
3. **`CompressedPacket.kl_scalar` 删除**：M3 走"重新 forward"路径，不复用客户端算的 KL

### 3.5 BRAC 接口适配的两个必须确认点

在用 `client_wrapper.py` 之前核对：

1. **BRAC 的 ClientPart 结构路径** —— `_locate_attn_module` 中假设 `client_part.layers[cut_layer-1].attn`；若实际为 `client_part.transformer.h[i].attn` 则改这一行
2. **`output_attentions=True` 是否被接受** —— 若 BRAC ClientPart.forward 不接受此参数，需在 BRAC 侧暴露，或 hook 到 attention 内部 QK^T 计算点

### 3.6 验收标准

**硬指标（失败必返工）**：

| 指标 | 目标 |
|---|---|
| task_loss 单调下降 | 验证 STE 和双优化器正确 |
| 验证 PPL - M2 下界 | **≤ 0.3** |

**观察指标（记录不阻塞）**：

| 指标 | 用途 |
|---|---|
| NMSE 随训练的漂移趋势 | 为 M4 影子更新评估建立基线 |
| 实际综合压缩比 | 验证接近 32× 的理论值 |

### 3.7 M3 Debug 优先级（按发生频率排序）

1. **STE 没接对** → `assert h_for_server.grad_fn is not None`
2. **encoder 输入没 detach** → VIB step 后检查 `client_part.parameters()[0].grad` 应为 None
3. **两个优化器 param_groups 重叠** → `assert set(id(p) for p in main.param_groups[0]['params']).isdisjoint(set(id(p) for p in vib.param_groups[0]['params']))`

### 3.8 代码关键接口

```python
class SFLCompressor(nn.Module):
    def forward(h, alpha, beta)           -> dict            # 模式 A：同设备完整流程
    def client_compress(h, alpha)          -> CompressedPacket  # 客户端侧
    def server_decompress(packet)          -> h_tilde           # 服务器侧

@dataclass
class CompressedPacket:
    z: Tensor            # [B, k+1, dz]
    h_agg: Tensor        # [B, 1, d]
    keep_idx: Tensor     # [B, k]
    kl_scalar: Tensor    # （已移除，M3 重新 forward 算 KL）

class SFLTrainerWithCompression:
    def __init__(client_parts, server_part, compressor, beta, main_lr, vib_lr)
    def train_step(client_id, input_ids, attention_mask, labels) -> dict
```

---

## 4. 里程碑 M4：β-Adaptive + Shadow Update

### 4.1 目标

在 M3 基础上加入两个正交的机制：
1. **β-Adaptive 调度**：带宽感知 + 训练阶段衰减的 β 动态选择
2. **影子更新**：周期性用最近激活值微调 compressor，应对训练中的分布漂移

### 4.2 文件交付物

```
sfl_compressor/
├── training/
│   ├── sfl_integration.py              # 升级为 SFLTrainerWithCompressionV2
│   ├── beta_scheduler.py               # [M4 新增] BetaAdaptive, BandwidthSimulator
│   └── shadow_updater.py               # [M4 新增] ShadowUpdater
└── utils/
    └── activation_buffer.py            # [M4 新增] ActivationBuffer
```

### 4.3 关键设计

#### β-Adaptive 调度（两层）

```
Layer 1 (带宽感知):
    bandwidth < 200 Mbps     → β_high = 0.5  (压缩优先)
    200 ≤ bandwidth < 500    → β_mid = 0.1   (平衡)
    bandwidth ≥ 500 Mbps     → β_low = 0.01  (保真优先)

Layer 2 (训练阶段衰减):
    progress > 0.6 时,  β ← β × linear_decay(progress, end_factor=0.5)
```

#### 影子更新（策略 B 实现）

```
每 N_shadow=50 步触发:
    1. 由当前训练的 client_id 的 buffer 采样 batch_size=16
    2. compressor.forward(h_sample, alpha_sample, β_current)
    3. 独立 optimizer_shadow（保留 Adam 动量）跑 M=3 步 VIB loss 反向
    4. 学习率 = main_lr × 0.1

隔离保证:
    - buffer 中 h 是 detach().cpu() 过的叶子节点 → 天然无计算图
    - 无需显式 freeze client_part 的 requires_grad
```

#### ActivationBuffer 核心决策

| 决策点 | 选择 | 理由 |
|---|---|---|
| 存 `h` 还是 `h_selected` | **存 `h`** | TokenSelector 能随 alpha 分布漂移自适应 |
| CPU 还是 GPU | **CPU** | 400 样本 ≈ 150MB，CPU 内存远便宜 |
| 数据结构 | `deque(maxlen=50)` | 自动环形覆盖，无需手动管理 |

### 4.4 execute 步骤

```bash
# M4 不需要额外的 pretrain 步骤，直接用 M3 的预训练 checkpoint
python scripts/m4_sfl_training.py  # 或修改 m3_sfl_training.py 切换 trainer 为 V2
```

### 4.5 验收标准（对应 E4-3 ~ E4-5）

#### E4-4：β-Adaptive vs 固定 β

| 策略 | 100 Mbps | 300 Mbps | 600 Mbps | 平均 ΔPPL |
|---|---|---|---|---|
| 固定 β=0.01 | 高带宽最优 | 中等 | **最佳** | - |
| 固定 β=0.1 | 中等 | **平衡** | 中等 | - |
| 固定 β=0.5 | **压缩优先最佳** | 中等 | 保真差 | - |
| **β-Adaptive** | 接近 0.5 | 接近 0.1 | 接近 0.01 | **必须最低** |

**判定**：β-Adaptive 的平均 ΔPPL 必须低于**任何**单一固定 β 策略。

#### E4-5：影子更新必要性

| 策略 | 末期 NMSE | 最终 PPL |
|---|---|---|
| 仅预训练，不更新 | **显著上升 (>2× baseline)** | 最差 |
| 每 50 步影子更新 | 接近稳定 | **目标最优** |
| 每 10 步影子更新 | 最稳定 | 略优，但开销 5× |

**判定**：后两者 PPL 应显著低于第一组（0.1~0.3 差距）。

### 4.6 E4-3 和 E4-6 的复用方案

- **E4-3（固定 β 率失真）**：将 `BetaScheduleConfig` 三档 β 都设为同一值退化为固定 β，遍历 `{0.01, 0.05, 0.1, 0.5, 1.0}`
- **E4-6（双阶段消融）**：在 `SFLCompressor.__init__` 加 `ablation_mode` 参数，支持 `"full" / "token_only" / "vib_only" / "none"` 四模式

### 4.7 代码关键接口

```python
class BetaAdaptive:
    def get_beta(current_step, bandwidth_mbps) -> float

class BandwidthSimulator:
    def sample() -> float    # uniform / constant / scripted 三种模式

class ActivationBuffer:
    def add_batch(h, alpha)              # 入队，自动 detach().cpu()
    def sample(batch_size, device)       # 出队，搬回 GPU
    def is_ready(min_size) -> bool

class ShadowUpdater:
    def should_trigger(current_step) -> bool
    def update(buffer, beta, current_step, device) -> dict

class SFLTrainerWithCompressionV2(SFLTrainerWithCompression):
    # 继承 M3 的 train_step，增加:
    # - self.beta_scheduler, self.bandwidth_sim
    # - self.shadow_updater
    # - self.activation_buffers  (per-client)
```

---

## 5. 实验对应关系总览

| 实验 | 所需里程碑 | 执行方式 |
|---|---|---|
| **E4-1** 通信瓶颈量化 | PHASE 1 完成 | 复用已有数据 |
| **E4-2** 朴素压缩代价 | PHASE 1 完成 | 复用已有数据 |
| **E4-3** 固定 β 率失真 | M4（β 退化为固定） | 遍历 β ∈ {0.01, 0.05, 0.1, 0.5, 1.0} 各跑一次 |
| **E4-4** β-Adaptive vs 固定 β | M4 完整 | 4 策略 × 3 带宽 = 12 次训练 |
| **E4-5** 影子更新必要性 | M4 完整 | 3 种更新频率策略各跑一次 |
| **E4-6** 双阶段消融 | M3 + `ablation_mode` 改造 | 4 种模式各跑一次 |

---

## 6. 时间估算与推进顺序

### 6.1 分阶段时间估算

| 里程碑 | 编码 | 调试 | 实验 | 合计 |
|---|---|---|---|---|
| M1 | 0.5 天 | 0.5-1 天 | 0.5 天 | **~2 天** |
| M2 | 0.5 天 | 0.5 天 | 0.5 天 | **~1.5 天** |
| M3 | 1.5 天 | 1-2 天 | 1 天 | **~4 天** |
| M4 | 1 天 | 0.5-1 天 | 3 天（6 组实验） | **~5 天** |
| **合计** | | | | **~12-15 天** |

### 6.2 推进铁律

```
M1 稳 → M2 稳 → M3 稳 → M4
   ↑      ↑      ↑
   必须达到验收标准才能进下一步
   任何一步失败, 只回退一层, 不要跨级 debug
```

### 6.3 常见失败回退路径

| 失败点 | 回退到 | 典型原因 |
|---|---|---|
| M1 NMSE 下不去 | 调 `d_bottleneck` / `kl_warmup_steps` | VIB 容量不够或 posterior collapse |
| M2 γ=0.25 时 ΔPPL > 1.0 | 上调默认 γ 到 0.4 | attention 分布对 top-k 不够稀疏 |
| M3 不收敛 | 按 §3.7 三项顺序排查 | STE/detach/优化器重叠 |
| M4 β-Adaptive 没优势 | 检查带宽阈值是否与 β 档位匹配 | 阈值设定不当导致档位切换过频繁 |

---

## 7. 风险清单与缓解措施

| 风险 | 严重度 | 缓解措施 |
|---|---|---|
| 策略 B 共享 encoder 对浅层/深层客户端适配不足 | 中 | E4-1 监控各客户端 NMSE，>20% 偏差触发策略 C 回退 |
| γ=0.25 的 `h_agg` 广播放大效应 | 中 | M2 确认 ΔPPL 二阶导数；必要时对 `h_agg` 单独 VIB 编码 |
| BRAC ClientPart 不暴露 attention | 低 | 修改 ClientPart 或 hook QK^T 内部点 |
| 分布漂移超出影子更新补救能力 | 低 | 降低 `update_freq` 到 10-20；加大 `num_shadow_steps` 到 5-10 |
| 多客户端并发时影子更新时机不合理 | 中 | 当前方案单客户端顺序训练；并发场景需要 client-level lock |

---

## 8. 与论文文本的对应关系（供写作参考）

| 论文章节 | 对应代码 |
|---|---|
| §4.2.1 VIB 理论框架 | `VIBCompressor.kl_divergence`, `VIBCompressor.reparameterize` |
| §4.2.2 双阶段正交压缩 | `SFLCompressor.forward` 的 Stage 1+2 |
| §4.2.3 β-Adaptive 策略 | `BetaAdaptive.get_beta` |
| §4.2.4 反向链路梯度压缩 | **省略**（M5 跳过） |
| §4.2.5 在线适应机制 | `ShadowUpdater`, `ActivationBuffer` |
| §4.2.6 计算与通信开销分析 | `VIBCompressor.num_encoder_params()`, `CompressedPacket.total_elements()` |

---

## 9. 实施 Checklist

开始每个里程碑前，先在脑中过一遍这个清单：

### M1 开工前
- [ ] 确认 PyTorch + HuggingFace transformers 环境就绪
- [ ] E2E 数据集可访问（`datasets.load_dataset("e2e_nlg")`）
- [ ] GPU 显存 ≥ 8GB（GPT-2 Small 前向 + 激活值采集）

### M2 开工前
- [ ] M1 的 `vib_offline.pt` 存在，NMSE < 0.01
- [ ] `TokenSelector.compute_importance` 单元测试通过

### M3 开工前
- [ ] BRAC 的 `split_gpt2`, `load_e2e_dataset`, `dirichlet_partition` 都能独立跑通
- [ ] 确认 BRAC ClientPart 的 attention 模块路径和 `output_attentions` 支持
- [ ] 适配层四个文件编写完成并通过单元测试

### M4 开工前
- [ ] M3 的 SFL 训练 task_loss 单调下降
- [ ] M3 的验证 PPL 合理（距 M2 下界 ≤ 0.3）
- [ ] M3 的 NMSE 随训练漂移数据已记录（作为 E4-5 的 baseline）

---

## 10. 附：参数调试经验表

若各环节不达验收标准，按优先级尝试：

### VIB 容量问题（M1/M3）
```
d_bottleneck:  96 → 128 → 192
d_hidden:      192 → 256 → 384
d_hidden_dec:  256 → 384 → 512
use_residual_refine: False → True
```

### KL 问题（M1/M3）
```
β:                     0.1 → 0.05 → 0.01
kl_warmup_steps:       500 → 1000 → 2000
```

### 训练稳定性（全部里程碑）
```
lr:                    1e-4 → 5e-5
grad_clip_norm:        1.0 → 0.5
batch_size:            64 → 32  (显存不够时)
```

### 影子更新调参（M4）
```
update_freq:           50 → 20 (漂移严重时) → 100 (漂移轻微时)
num_shadow_steps:      3 → 5 (追不上分布) → 1 (过拟合时)
lr_ratio:              0.1 → 0.05 (震荡时) → 0.2 (收敛慢时)
```

---

**本文档到此结束。接下来可以按 M1 → M2 → M3 → M4 的顺序开始实施。每个里程碑完成后对照本文档的验收标准自检。如遇到文档未覆盖的问题，可重新提问并附上具体的错误信息或训练曲线。**