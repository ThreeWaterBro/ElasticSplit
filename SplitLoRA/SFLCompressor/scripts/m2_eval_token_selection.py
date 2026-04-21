# scripts/m2_eval_token_selection.py
"""
M2 验证：在未微调的 GPT-2 上，测量不同 γ 对 E2E 验证集 PPL 的影响。

实现方式：
1. 加载预训练 GPT-2
2. Hook 到 cut_layer 处，前向传播分两段：
   - 前半段：正常算到 cut_layer，获取 h 和 attention
   - 中间：做 token_select → unshuffle（不做 VIB 压缩）
   - 后半段：用 unshuffle 后的 h̃ 继续跑到末端，算 loss
3. 对不同 γ ∈ {1.0, 0.75, 0.5, 0.25, 0.1} 各跑一次，对比 PPL
"""

import torch
import torch.nn.functional as F
from transformers import GPT2LMHeadModel, GPT2Tokenizer
from datasets import load_dataset
from tqdm import tqdm
import math

from sfl_compressor.models.token_selector import TokenSelector
from sfl_compressor.config import ModelConfig


def inject_token_selection(
    model: GPT2LMHeadModel,
    cut_layer: int,
    selector: TokenSelector,
) -> callable:
    """
    返回一个 hook 函数，作用于 model.transformer.h[cut_layer-1] 的 forward_hook。
    
    关键：GPT-2 的第 cut_layer 层 transformer block 的输出，就是我们要 
    token_select 的 h。输出的注意力从该 block 的 attn 里拿。
    """
    # 用闭包保存本 batch 的注意力
    state = {'attention': None}
    
    # 我们需要注册两个 hook：
    # 1. 在 cut_layer-1 的 attn 模块输出上 capture attention scores
    # 2. 在 cut_layer-1 这个 transformer block 的输出上做 token_select + unshuffle
    
    def attn_hook(module, input, output):
        # GPT-2 attention forward 返回 (attn_output, present, attn_weights)
        # 需要 output_attentions=True 启用
        if len(output) >= 3 and output[2] is not None:
            state['attention'] = output[2]  # [B, H, L, L]
    
    def block_hook(module, input, output):
        # output 是 (hidden_states, present, ...)
        h = output[0] if isinstance(output, tuple) else output
        
        attn = state['attention']
        if attn is None:
            return output  # 防御
        
        # Token 选择 + Unshuffle（不经过 VIB，验证纯 Top-k 的精度影响）
        alpha = TokenSelector.compute_importance(attn)
        select_out = selector(h, alpha)
        # 模拟 "VIB 理想压缩"：直接用 h_selected 作为 h_tilde_selected
        h_tilde = selector.unshuffle(
            select_out.h_selected,
            select_out.keep_idx,
            select_out.drop_idx,
        )
        
        # 替换 transformer block 的输出
        if isinstance(output, tuple):
            return (h_tilde,) + output[1:]
        return h_tilde
    
    return attn_hook, block_hook


@torch.no_grad()
def evaluate_ppl(model, tokenizer, texts, seq_len, batch_size, device):
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    
    for i in tqdm(range(0, len(texts), batch_size), desc="Eval PPL"):
        batch = texts[i:i + batch_size]
        enc = tokenizer(
            batch, padding="max_length", truncation=True,
            max_length=seq_len, return_tensors="pt",
        ).to(device)
        
        labels = enc['input_ids'].clone()
        labels[enc['attention_mask'] == 0] = -100  # 忽略 padding
        
        outputs = model(
            input_ids=enc['input_ids'],
            attention_mask=enc['attention_mask'],
            labels=labels,
            output_attentions=True,  # ⚠️ 必须开，否则 attention 为 None
        )
        
        # 按 token 数加权累计
        n_tokens = (labels != -100).sum().item()
        total_loss += outputs.loss.item() * n_tokens
        total_tokens += n_tokens
    
    avg_loss = total_loss / total_tokens
    ppl = math.exp(avg_loss)
    return ppl, avg_loss


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_cfg = ModelConfig(cut_layer=3)
    seq_len = 128
    batch_size = 8

    # 加载模型和 tokenizer
    tokenizer = GPT2Tokenizer.from_pretrained(model_cfg.model_name)
    tokenizer.pad_token = tokenizer.eos_token
    model = GPT2LMHeadModel.from_pretrained(model_cfg.model_name).to(device)
    
    # 加载 E2E 验证集
    ds = load_dataset("e2e_nlg", split="validation", trust_remote_code=True)
    texts = [ex["meaning_representation"] + " " + ex["human_reference"] 
             for ex in ds][:500]  # 取 500 条做快速评估
    
    # Baseline: 不做任何 token 选择
    print("\n===== Baseline (no compression) =====")
    baseline_ppl, baseline_loss = evaluate_ppl(
        model, tokenizer, texts, seq_len, batch_size, device
    )
    print(f"Baseline PPL: {baseline_ppl:.4f}")
    
    # 遍历不同 γ
    results = [('baseline', 1.0, baseline_ppl, 0.0)]
    gammas = [0.75, 0.5, 0.25, 0.1]
    
    for gamma in gammas:
        print(f"\n===== γ = {gamma} =====")
        selector = TokenSelector(seq_len=seq_len, keep_ratio=gamma).to(device)
        print(f"  k = {selector.k}, compression ratio = {selector.compression_ratio():.2f}x")
        
        # 注册 hooks
        attn_hook, block_hook = inject_token_selection(
            model, model_cfg.cut_layer, selector
        )
        target_block = model.transformer.h[model_cfg.cut_layer - 1]
        h_attn = target_block.attn.register_forward_hook(attn_hook)
        h_block = target_block.register_forward_hook(block_hook)
        
        try:
            ppl, loss = evaluate_ppl(
                model, tokenizer, texts, seq_len, batch_size, device
            )
            print(f"  PPL = {ppl:.4f}  (Δ = {ppl - baseline_ppl:+.4f})")
            results.append((f'γ={gamma}', gamma, ppl, ppl - baseline_ppl))
        finally:
            h_attn.remove()
            h_block.remove()
    
    # 打印汇总
    print("\n===== Summary =====")
    print(f"{'Config':<15} {'γ':<8} {'PPL':<10} {'Δ PPL':<10}")
    for name, gamma, ppl, delta in results:
        print(f"{name:<15} {gamma:<8.2f} {ppl:<10.4f} {delta:<+10.4f}")


if __name__ == "__main__":
    main()