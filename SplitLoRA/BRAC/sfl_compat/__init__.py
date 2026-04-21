#  ------------------------------------------------------------------------------------------
#  Copyright (c) 2026, ElasticSplit Project
#  All rights reserved.
"""SFLCompressor PHASE 3 适配层。

将 PHASE 1 的核心接口适配为 SFLCompressor 期望的格式：
  - build_split_gpt2(cut_layer, lora_rank)
  - load_e2e_dataloader(split, batch_size, seq_len)
  - partition_data_dirichlet(dataloader, num_clients, alpha)

以及提供 Wrapper 类来包装 ClientPart 和 ServerPart：
  - ClientWrapper: 包装 ClientPart，支持输出 (h, alpha)
  - ServerWrapper: 包装 ServerPart，支持 HuggingFace 风格接口

注意：所有核心适配函数都在 adapters.py 中定义。
"""
from sfl_compat.adapters import (
    build_split_gpt2,
    load_e2e_dataloader,
    partition_data_dirichlet,
)
from sfl_compat.client_wrapper import ClientWrapper
from sfl_compat.server_wrapper import ServerWrapper

__all__ = [
    "build_split_gpt2",
    "load_e2e_dataloader",
    "partition_data_dirichlet",
    "ClientWrapper",
    "ServerWrapper",
]
