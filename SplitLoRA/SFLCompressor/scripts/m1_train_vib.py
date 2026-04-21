# scripts/m1_train_vib.py
from sfl_compressor.config import VIBConfig, TrainingConfig
from sfl_compressor.training.train_vib_offline import train_vib_offline

if __name__ == "__main__":
    vib_cfg = VIBConfig(
        d_input=768,
        d_hidden=192,
        d_bottleneck=96,
        d_hidden_dec=256,
        use_residual_refine=True,
    )
    train_cfg = TrainingConfig(
        beta=0.1,
        lr=1e-4,
        num_epochs=50,
        batch_size=64,
        kl_warmup_steps=500,
    )
    train_vib_offline(
        vib_cfg=vib_cfg,
        train_cfg=train_cfg,
        activation_path="./cache/activations/activations.pt",
    )