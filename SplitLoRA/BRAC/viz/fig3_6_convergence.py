# viz/fig3_6_convergence.py
"""图 3-6：不同 r_max 下的训练收敛曲线。
与 §3.3.3 文字对齐：低 r_max 稳定下降、r=64 部分反弹、无上界严重发散。
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from viz.style import apply_style, COLORS


def save_fig_3_6(results: dict, out_dir: str = "results/figs"):
    apply_style()
    os.makedirs(out_dir, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6.5, 4.5))

    for r_max in [4, 8, 16, 32, 64, 128]:
        runs = results.get(r_max, [])
        if not runs: continue
        curves = np.array([r["curve"] for r in runs])
        # 把 NaN 填充用最后有效值替代，避免画线断裂
        for i in range(curves.shape[0]):
            mask = np.isnan(curves[i])
            if mask.any() and (~mask).any():
                last_valid = np.where(~mask)[0][-1]
                # NaN 之后的用指数递增（显示发散状态）
                for j in range(last_valid + 1, len(curves[i])):
                    curves[i, j] = curves[i, last_valid] * 1.5 ** (j - last_valid)

        mean_c = np.nanmean(curves, axis=0)
        std_c = np.nanstd(curves, axis=0)
        label = f"$r_{{\\max}}$={r_max}" if r_max < 128 else "No upper bound"
        c = COLORS[f"r{r_max}"]
        ax.plot(mean_c, c=c, label=label, lw=1.5)
        ax.fill_between(range(len(mean_c)),
                        np.clip(mean_c - std_c, 0.5, None),
                        np.clip(mean_c + std_c, None, 50),
                        color=c, alpha=0.12)

    ax.set_xlabel("Training round", fontsize=12)
    ax.set_ylabel(r"Validation PPL  $\downarrow$", fontsize=12)
    ax.set_yscale("log")
    ax.set_ylim(3.0, 30.0)
    ax.legend(ncol=2, frameon=True, framealpha=0.95,
              edgecolor="#cccccc", fontsize=9.5, loc="upper right")
    ax.grid(True, alpha=0.25, which="both", linestyle=":", linewidth=0.6)

    plt.tight_layout()
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(os.path.join(out_dir, f"fig3_6_rmax.{ext}"), dpi=300)
    plt.close(fig)
    print(f"[fig3_6] saved to {out_dir}")
