# scripts/m1_collect_activations.py
from sfl_compressor.config import ModelConfig, CollectionConfig
from sfl_compressor.data.activation_collector import ActivationCollector

if __name__ == "__main__":
    model_cfg = ModelConfig(cut_layer=3)
    collect_cfg = CollectionConfig(max_samples=8000, batch_size=8, seq_len=128)
    collector = ActivationCollector(model_cfg, collect_cfg)
    collector.collect()