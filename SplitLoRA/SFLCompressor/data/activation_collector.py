# sfl_compressor/data/activation_collector.py
import os
import torch
from torch.utils.data import Dataset
from transformers import GPT2LMHeadModel, GPT2Tokenizer
from datasets import load_dataset
from tqdm import tqdm
from typing import List

class ActivationCollector:
    """
    加载未微调的 GPT-2，在 E2E 数据上前向传播，
    采集 cut_layer 处的激活值，保存为 torch tensor 文件。
    
    输出格式:
        activations.pt : {
            'activations': Tensor[N, L, d],  # N = max_samples
            'attention_scores': Tensor[N, L],  # 注意力分数（M3 会用到）
            'meta': {...}
        }
    """
    def __init__(self, model_cfg, collect_cfg):
        self.model_cfg = model_cfg
        self.collect_cfg = collect_cfg
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        self.tokenizer = GPT2Tokenizer.from_pretrained(model_cfg.model_name)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        
        self.model = GPT2LMHeadModel.from_pretrained(model_cfg.model_name)
        self.model.to(self.device).eval()
        
        self.cut_layer = model_cfg.cut_layer
        self.hidden_dim = model_cfg.hidden_dim

    def _load_dataset(self):
        """加载 E2E 数据并预处理"""
        ds = load_dataset(
            self.collect_cfg.dataset_name, 
            split=self.collect_cfg.split,
            trust_remote_code=True,
        )
        # E2E 有 meaning_representation 和 human_reference 两列
        texts = []
        for ex in ds:
            txt = ex["meaning_representation"] + " " + ex["human_reference"]
            texts.append(txt)
            if len(texts) >= self.collect_cfg.max_samples:
                break
        return texts

    @torch.no_grad()
    def collect(self):
        texts = self._load_dataset()
        print(f"[Collector] Loaded {len(texts)} samples")

        all_activations = []
        all_attn_scores = []

        for i in tqdm(range(0, len(texts), self.collect_cfg.batch_size), 
                      desc="Collecting"):
            batch_texts = texts[i:i + self.collect_cfg.batch_size]
            enc = self.tokenizer(
                batch_texts,
                padding="max_length",
                truncation=True,
                max_length=self.collect_cfg.seq_len,
                return_tensors="pt",
            ).to(self.device)

            # 关键：output_hidden_states=True 可取中间层激活
            #      output_attentions=True   可取注意力分数
            outputs = self.model(
                **enc,
                output_hidden_states=True,
                output_attentions=True,
            )
            # hidden_states 是 tuple: (emb, layer1_out, layer2_out, ..., layerN_out)
            # cut_layer=3 表示切在第 3 层 transformer block 之后
            h = outputs.hidden_states[self.cut_layer]  # [B, L, d]

            # 注意力分数：attentions[cut_layer-1] 是第 cut_layer 层的 attention
            # shape: [B, H, L, L] - H 是头数
            attn = outputs.attentions[self.cut_layer - 1]  
            # 按式 (4-7): 对头求均值，对 query 维度求和，得到每个 key 的重要性
            alpha = attn.mean(dim=1).sum(dim=1)  # [B, L]

            all_activations.append(h.cpu())
            all_attn_scores.append(alpha.cpu())

        activations = torch.cat(all_activations, dim=0)    # [N, L, d]
        attn_scores = torch.cat(all_attn_scores, dim=0)    # [N, L]

        os.makedirs(self.collect_cfg.output_dir, exist_ok=True)
        save_path = os.path.join(self.collect_cfg.output_dir, "activations.pt")
        torch.save({
            'activations': activations,
            'attention_scores': attn_scores,
            'meta': {
                'model': self.model_cfg.model_name,
                'cut_layer': self.cut_layer,
                'num_samples': activations.shape[0],
                'seq_len': activations.shape[1],
                'hidden_dim': activations.shape[2],
            }
        }, save_path)
        print(f"[Collector] Saved to {save_path}")
        print(f"[Collector] Shape: {activations.shape}, "
              f"Mean: {activations.mean():.4f}, Std: {activations.std():.4f}")
        return save_path


class ActivationDataset(Dataset):
    """供 M1 VIB 训练使用的 Dataset 包装"""
    def __init__(self, path: str):
        data = torch.load(path)
        self.activations = data['activations']
        self.attn_scores = data['attention_scores']
        self.meta = data['meta']

    def __len__(self):
        return self.activations.shape[0]

    def __getitem__(self, idx):
        return {
            'h': self.activations[idx],          # [L, d]
            'alpha': self.attn_scores[idx],      # [L]
        }