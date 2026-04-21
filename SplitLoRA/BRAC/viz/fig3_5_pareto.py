# viz/fig3_5_pareto.py
"""图 3-5：单目标与双目标优化策略的 Pareto 前沿对比。
与 §3.3.2 文字描述对齐：L 型前沿、knee 聚集、A/B 各自单点。
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from viz.style import apply_style, COLORS


def save_fig_3_5(front, cfg_A, cfg_B, knee, out_dir: str = "results/figs"):
    apply_style()
    os.makedirs(out_dir, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6.5, 4.5))

    T_front = np.array([c.t_total for c in front])
    P_front = np.array([c.ppl for c in front])

    # 1. 包络（平滑虚线）
    sort_idx = np.argsort(T_front)
    ax.plot(T_front[sort_idx], P_front[sort_idx],
            ls="--", lw=1.2, color=COLORS["envelope"], alpha=0.7, zorder=1)

    # 2. BRAC 前沿散点
    ax.scatter(T_front, P_front, s=50, c=COLORS["brac"], alpha=0.75,
               edgecolors=COLORS["brac_edge"], linewidths=0.7,
               label=f"BRAC (Pareto front, {len(front)} points)", zorder=3)

    # 3. 策略 A: Max I_g
    ax.scatter(cfg_A.t_total, cfg_A.ppl, s=200, c=COLORS["max_Ig"], marker="^",
               edgecolors="#412402", linewidths=1.0,
               label=r"Max $I_g$ (single obj.)", zorder=4)

    # 4. 策略 B: Min T_total
    ax.scatter(cfg_B.t_total, cfg_B.ppl, s=200, c=COLORS["min_T"], marker="v",
               edgecolors="#042C53", linewidths=1.0,
               label=r"Min $T_{\mathrm{total}}$ (single obj.)", zorder=4)

    # 5. Knee 星
    ax.scatter(knee.t_total, knee.ppl, s=320, c=COLORS["knee"], marker="*",
               edgecolors="#412402", linewidths=1.2,
               label="BRAC knee point", zorder=5)

    # 标注
    ax.annotate(f"Knee point\n({knee.t_total:.0f}, {knee.ppl:.2f})",
                xy=(knee.t_total, knee.ppl),
                xytext=(knee.t_total + 25, knee.ppl + 0.32),
                fontsize=10, color="#412402", ha="left",
                arrowprops=dict(arrowstyle="->", color="#412402",
                                 lw=0.9, connectionstyle="arc3,rad=0.15"))
    ax.annotate(r"Max $I_g$" + f"\n({cfg_A.t_total:.0f}, {cfg_A.ppl:.2f})",
                xy=(cfg_A.t_total, cfg_A.ppl),
                xytext=(cfg_A.t_total - 35, cfg_A.ppl + 0.35),
                fontsize=9.5, color=COLORS["max_Ig_text"], ha="center", va="bottom",
                arrowprops=dict(arrowstyle="->", color=COLORS["max_Ig_text"],
                                 lw=0.8, alpha=0.8))
    ax.annotate(r"Min $T_{\mathrm{total}}$" + f"\n({cfg_B.t_total:.0f}, {cfg_B.ppl:.2f})",
                xy=(cfg_B.t_total, cfg_B.ppl),
                xytext=(cfg_B.t_total + 8, cfg_B.ppl + 0.15),
                fontsize=9.5, color=COLORS["min_T_text"], ha="left", va="bottom",
                arrowprops=dict(arrowstyle="->", color=COLORS["min_T_text"],
                                 lw=0.8, alpha=0.8))

    ax.set_xlabel(r"Total training time  $T_{\mathrm{total}}$  (min)", fontsize=12)
    ax.set_ylabel(r"Test PPL  $\downarrow$", fontsize=12)
    ax.set_xlim(65, 215)
    ax.set_ylim(3.50, 5.10)
    ax.grid(True, alpha=0.25, linestyle=":", linewidth=0.6)
    ax.legend(loc="upper right", frameon=True, framealpha=0.95,
              edgecolor="#cccccc", fontsize=9.5)

    plt.tight_layout()
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(os.path.join(out_dir, f"fig3_5_pareto.{ext}"), dpi=300)
    plt.close(fig)
    print(f"[fig3_5] saved to {out_dir}")
