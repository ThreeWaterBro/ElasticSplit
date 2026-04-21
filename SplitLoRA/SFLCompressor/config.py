# sfl_compressor/config.py
from dataclasses import dataclass, field
from typing import Optional

@dataclass
class ModelConfig:
    model_name: str = "gpt2"               # GPT-2 Small (124M)
    cut_layer: int = 3                     # 切分点，与 PHASE 1 对齐
    hidden_dim: int = 768                  # GPT-2 Small 的 d

@dataclass
class VIBConfig:
    """VIB 编解码器结构"""
    d_input: int = 768                     # = hidden_dim
    d_hidden: int = 192                    # d_h = d/4，编码器中间维度
    d_bottleneck: int = 96                 # d_z = d/8，瓶颈维度
    d_hidden_dec: int = 256                # 解码器中间维度（≥d_h）
    use_residual_refine: bool = True       # 解码器尾部 TransformerBlock
    dropout: float = 0.0                   # M1 先关闭，M3 再开

@dataclass
class CollectionConfig:
    """激活值采集"""
    dataset_name: str = "e2e_nlg"
    split: str = "train"
    max_samples: int = 8000                # 1-2 epoch 规模
    batch_size: int = 8
    seq_len: int = 128
    output_dir: str = "./cache/activations"
    dtype: str = "float32"

@dataclass
class TrainingConfig:
    """M1 离线训练"""
    beta: float = 0.1                      # 固定 β，M4 再动态
    lr: float = 1e-4
    weight_decay: float = 0.0
    num_epochs: int = 50
    batch_size: int = 64                   # 激活值 batch 可以大（没 LLM 前向）
    kl_warmup_steps: int = 500             # KL 项线性 warmup，避免早期塌缩
    log_interval: int = 50
    save_dir: str = "./checkpoints/m1_vib"
    seed: int = 42