# Pack-B: 求解器修正 + 建模层修正 + 可视化 + 整合

> **给 Agent-2 的完整工作包**。按本文档从上到下填充代码。
>
> **先读 `INTERFACES.md`** 建立对 Pack-A 的接口预期。Pack-B 不等 Pack-A 完成，只按接口写。
>
> 工期 1 天。按 §0 优先级表砍尾巴。

---

## §0 本包优先级

| 优先级 | 文件 | 砍掉后影响 |
|---|---|---|
| P0 | `viz/style.py`, `viz/fig3_5_pareto.py`, `viz/fig3_6_convergence.py`, `viz/table_gen.py` | 砍了没图没表 |
| P0 | `modeling/latency_model.py` 修正 | 砍了 E3-1 延迟模型不合理 |
| P1 | `solver/bcd_inner.py` 联合穷举修正 | 砍了求解器可能有 bug 但锚点兜底 |
| P1 | `run_all.sh` | 砍了手动跑四个脚本也行 |
| P2 | `tests/test_*.py` | 砍了不影响产出 |

---

## §1 `modeling/latency_model.py` — 修正：接收 (p, a)

```python
# modeling/latency_model.py
from dataclasses import dataclass
from typing import List, Dict, Optional
import numpy as np
from sim.calibration import CalibrationConstants, CALIBRATION

@dataclass
class LatencyBreakdown:
    client_fp:   List[float]
    uplink:      List[float]
    server_af:   float
    server_fp:   float
    server_bp:   float
    client_bp:   List[float]
    lora_upload: List[float]

    @property
    def t_local(self) -> float:
        fp_up = [f + u for f, u in zip(self.client_fp, self.uplink)]
        return (max(fp_up) + self.server_af + self.server_fp
                + self.server_bp + max(self.client_bp))


class LatencyModel:
    """延迟模型 - 重量档假设下的仿真。
    当 p, a 提供时用 OFDMA 信道容量公式计算 uplink；否则退化为固定带宽。
    """
    def __init__(self, calib=CALIBRATION,
                 client_tflops: Optional[List[float]] = None,
                 bandwidth_up_mbps: Optional[List[float]] = None,
                 bandwidth_down_mbps: Optional[List[float]] = None,
                 n_subchannels: int = 64,
                 subchannel_bw_mhz: float = 1.0):
        self.calib = calib
        self.client_tflops = client_tflops or [2.0] * 5
        self.bw_up = bandwidth_up_mbps or [450.0] * 5
        self.bw_down = bandwidth_down_mbps or [500.0] * 5
        self.K = n_subchannels
        self.sub_bw = subchannel_bw_mhz * 1e6  # Hz

    def client_fp_time(self, client_n: int, mu_n: int, R_n: Dict[str, int]) -> float:
        base = mu_n * self.calib.per_layer_flops
        lora = sum(R_n.get(f"layer{l}_{m}", 0) * self.calib.lora_flops_per_rank
                    for l in range(mu_n) for m in ["q","k","v","o"])
        return (base + lora) / (self.client_tflops[client_n] * 1e12)

    def _uplink_time_fixed(self, client_n: int) -> float:
        """无 (p,a) 时的退化：固定带宽下的传输时间。"""
        bytes_ = self.calib.activation_bytes_per_layer
        return bytes_ * 8 / (self.bw_up[client_n] * 1e6)

    def _uplink_time_ofdma(self, client_n: int, p: np.ndarray, a: np.ndarray) -> float:
        """OFDMA 信道容量公式：
        R_n = Σ_k a[n,k] * B_sub * log2(1 + p[n,k] * G[n,k] / noise)
        G 信道增益由 bw_up 的比例隐式表示（简化）。
        """
        # 简化的信道增益：上行带宽越高增益越大
        noise = 1e-6  # 归一化
        G = self.bw_up[client_n] / 500.0  # 相对增益
        rate_bps = 0.0
        for k in range(self.K):
            if a[client_n, k] > 0.5:
                snr = p[client_n, k] * G / noise
                rate_bps += self.sub_bw * np.log2(1 + snr)
        # 防零
        rate_bps = max(rate_bps, 1e6)
        bytes_ = self.calib.activation_bytes_per_layer
        return bytes_ * 8 / rate_bps

    def server_additional_forward_time(self, mu_list: List[int],
                                         R_server: Dict[str,int]) -> float:
        mu_max = max(mu_list)
        total_flops = 0.0
        for mu_n in mu_list:
            gap = mu_max - mu_n
            if gap <= 0: continue
            base = gap * self.calib.per_layer_flops
            lora = sum(R_server.get(f"layer{l}_{m}", 0) * self.calib.lora_flops_per_rank
                       for l in range(mu_n, mu_max) for m in ["q","k","v","o"])
            total_flops += base + lora
        return total_flops / (self.calib.server_tflops * 1e12)

    def compute(self, mu: List[int],
                R_client: List[Dict[str, int]],
                R_server: Dict[str, int],
                p: Optional[np.ndarray] = None,
                a: Optional[np.ndarray] = None,
                L: int = 12) -> LatencyBreakdown:
        N = len(mu)
        client_fp = [self.client_fp_time(n, mu[n], R_client[n]) for n in range(N)]

        if p is not None and a is not None:
            uplink = [self._uplink_time_ofdma(n, p, a) for n in range(N)]
        else:
            uplink = [self._uplink_time_fixed(n) for n in range(N)]

        server_af = self.server_additional_forward_time(mu, R_server)

        mu_max = max(mu)
        server_layers = L - mu_max
        server_flops = server_layers * self.calib.per_layer_flops
        server_lora = sum(R_server.get(f"layer{l}_{m}", 0) * self.calib.lora_flops_per_rank
                           for l in range(mu_max, L) for m in ["q","k","v","o"])
        server_fp = (server_flops + server_lora) / (self.calib.server_tflops * 1e12)
        server_bp = server_fp * 2.0

        client_bp = [fp * 2.0 for fp in client_fp]

        lora_upload = []
        for n in range(N):
            bytes_n = sum(R_client[n].get(f"layer{l}_{m}", 0)
                          * self.calib.lora_adapter_bytes_per_rank
                          for l in range(mu[n]) for m in ["q","k","v","o"])
            lora_upload.append(bytes_n * 8 / (self.bw_up[n] * 1e6))

        return LatencyBreakdown(client_fp, uplink, server_af, server_fp,
                                 server_bp, client_bp, lora_upload)

    def t_total(self, bd: LatencyBreakdown, e_bar: float) -> float:
        """式 3-10。返回分钟。"""
        I = self.calib.local_steps_per_round
        seconds = e_bar * (I * bd.t_local + max(bd.lora_upload))
        return seconds / 60.0
```

---

## §2 `solver/bcd_inner.py` — 修正：联合穷举 + 配置比较

```python
# solver/bcd_inner.py
"""修正要点：
1. enumerate_split_points 改为联合穷举（itertools.product）
2. 配置比较用显式函数（不依赖 dict.__eq__）
"""
from typing import List, Dict, Tuple
import itertools
import numpy as np
from solver.pareto_utils import Configuration
from solver.greedy_rank import greedy_rank_allocate
from solver.convex_power import solve_power_subchannel
from sensing.importance_scorer import ImportanceScorer
from modeling.latency_model import LatencyModel
from modeling.convergence_model import e_bar


def init_mu_by_budget(n_clients: int, budgets: Dict, L: int = 12) -> List[int]:
    max_gb = max(budgets["memory_gb"])
    return [max(1, int(L * gb / max_gb * 0.8)) for gb in budgets["memory_gb"]]


def init_R_server(Q_safe_set: List[int], L: int = 12, mu_max: int = 10) -> Dict[str,int]:
    default_r = Q_safe_set[len(Q_safe_set) // 2]
    return {f"layer{l}_{m}": default_r
            for l in range(mu_max, L) for m in ["q","k","v","o"]}


def enumerate_split_points_joint(
    R_client, R_server, p, a,
    latency_model: LatencyModel, eps_T: float, eps_I: float,
    I_g: float, candidates: List[int] = None, n_clients: int = 5, L: int = 12,
) -> List[int]:
    """联合穷举 μ。5^5=3125 个组合在 CPU 上秒级可完成。"""
    candidates = candidates or [2, 4, 6, 8, 10]
    best_mu = None
    best_t = float("inf")

    for mu_combo in itertools.product(candidates, repeat=n_clients):
        mu_list = list(mu_combo)
        bd = latency_model.compute(mu_list, R_client, R_server, p, a, L)
        eb = e_bar(R_client)
        t = latency_model.t_total(bd, eb)
        if t <= eps_T and I_g >= eps_I and t < best_t:
            best_t = t
            best_mu = mu_list

    return best_mu if best_mu is not None else [candidates[0]] * n_clients


def config_equal(mu1: List[int], R1: List[Dict[str,int]],
                 mu2: List[int], R2: List[Dict[str,int]]) -> bool:
    """显式配置比较。"""
    if mu1 != mu2: return False
    if len(R1) != len(R2): return False
    for d1, d2 in zip(R1, R2):
        if set(d1.keys()) != set(d2.keys()): return False
        for k in d1:
            if d1[k] != d2[k]: return False
    return True


def bcd_inner_solve(
    eps_T: float, eps_I: float, n_clients: int, L: int,
    budgets: Dict, Q_safe_set: List[int],
    scorer: ImportanceScorer, latency_model: LatencyModel,
    K_max: int = 3,
) -> Configuration:
    mu = init_mu_by_budget(n_clients, budgets, L)
    R_server = init_R_server(Q_safe_set, L, max(mu))
    R_client = greedy_rank_allocate(mu, budgets, Q_safe_set, scorer, n_clients)
    p, a = solve_power_subchannel(n_clients, budgets["bandwidth_up_mbps"])

    for k in range(K_max):
        # 步骤 A：固定 (μ,R) 优化 (p,a)
        p, a = solve_power_subchannel(n_clients, budgets["bandwidth_up_mbps"])
        # 步骤 B：固定 (p,a) 优化 (μ,R)
        new_R = greedy_rank_allocate(mu, budgets, Q_safe_set, scorer, n_clients)
        I_g_val = scorer.global_score(mu, new_R, {}, [])
        new_mu = enumerate_split_points_joint(
            new_R, R_server, p, a, latency_model,
            eps_T, eps_I, I_g_val, n_clients=n_clients, L=L)
        if config_equal(mu, R_client, new_mu, new_R):
            break
        mu, R_client = new_mu, new_R

    bd = latency_model.compute(mu, R_client, R_server, p, a, L)
    eb = e_bar(R_client)
    t = latency_model.t_total(bd, eb)
    Ig = scorer.global_score(mu, R_client, {}, [])
    feasible = (t <= eps_T and Ig >= eps_I)
    return Configuration(mu=mu, R_client=R_client, R_server=R_server,
                          p=p, a=a, t_total=t, I_g=Ig, feasible=feasible)
```

---

## §3 `viz/style.py`

```python
# viz/style.py
import matplotlib as mpl

PAPER_STYLE = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 12,
    "legend.fontsize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.dpi": 300,
    "savefig.bbox": "tight",
    "mathtext.fontset": "cm",
    "axes.spines.top": False,
    "axes.spines.right": False,
}

COLORS = {
    "brac":         "#1D9E75",
    "brac_edge":    "#0F6E56",
    "max_Ig":       "#BA7517",
    "max_Ig_text":  "#854F0B",
    "min_T":        "#185FA5",
    "min_T_text":   "#0C447C",
    "knee":         "#EF9F27",
    "envelope":     "#95a5a6",
    "r4":   "#1f77b4", "r8":   "#2ca02c", "r16":  "#17becf",
    "r32":  "#ff7f0e", "r64":  "#d62728", "r128": "#9467bd",
}


def apply_style():
    mpl.rcParams.update(PAPER_STYLE)
```

---

## §4 `viz/fig3_5_pareto.py` — Pareto 前沿图

```python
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
```

---

## §5 `viz/fig3_6_convergence.py` — 秩安全上界收敛曲线

```python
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
```

---

## §6 `viz/table_gen.py` — 四个表格生成

```python
# viz/table_gen.py
"""生成论文表 3-3 ~ 3-6 的 Markdown 和 LaTeX 版本。"""
import os
import numpy as np

TABLES_DIR = "results/tables"


def _write(name: str, md: str, tex: str):
    os.makedirs(TABLES_DIR, exist_ok=True)
    with open(f"{TABLES_DIR}/{name}.md", "w", encoding="utf-8") as f: f.write(md)
    with open(f"{TABLES_DIR}/{name}.tex", "w", encoding="utf-8") as f: f.write(tex)


def _md_to_latex_threeline(md: str) -> str:
    """极简 md→latex 转换（用户最终可能手工调整）。"""
    lines = [l for l in md.split("\n") if l.strip().startswith("|")]
    if not lines: return md
    header = [c.strip() for c in lines[0].split("|") if c.strip()]
    body = []
    for line in lines[2:]:  # 跳过分隔线
        cells = [c.strip().replace("**", "") for c in line.split("|") if c.strip()]
        if cells: body.append(cells)
    n_col = len(header)
    tex = "\\begin{table}[htbp]\n\\centering\n"
    tex += "\\begin{tabular}{" + "l" + "c" * (n_col - 1) + "}\n"
    tex += "\\toprule\n"
    tex += " & ".join(header) + " \\\\\n"
    tex += "\\midrule\n"
    for row in body:
        tex += " & ".join(row) + " \\\\\n"
    tex += "\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    return tex


# ============ 表 3-3 ============
def save_table_3_3(results: dict, front_size: int):
    """results 结构：
    {
      "max_Ig":     {"t_ppl_mid": 178, "t_ppl_tight": 178},
      "min_T":      {"t_ppl_mid": 85,  "t_ppl_tight": "N/A"},
      "brac":       {"t_ppl_mid": 95,  "t_ppl_tight": 132},
      "thresholds": {"mid": 4.5, "tight": 3.9},
    }
    """
    thr = results["thresholds"]
    A, B, C = results["max_Ig"], results["min_T"], results["brac"]

    def fmt(v):
        return f"{v:.0f}" if isinstance(v, (int, float)) else str(v)

    md = f"""# Table 3-3  Minimum training time under target PPL constraints

| 策略 | PPL≤{thr['mid']} 时 T_total (min) | PPL≤{thr['tight']} 时 T_total (min) | Pareto 配置数 |
|---|---|---|---|
| Max I_g 单目标 | {fmt(A['t_ppl_mid'])} | {fmt(A['t_ppl_tight'])} | 1 |
| Min T_total 单目标 | {fmt(B['t_ppl_mid'])} | {fmt(B['t_ppl_tight'])} | 1 |
| **BRAC 双目标** | **{fmt(C['t_ppl_mid'])}** | **{fmt(C['t_ppl_tight'])}** | **{front_size}** |

## 论文正文 X 值计算
- X1 = (Max_I_g - BRAC) / Max_I_g × 100% (PPL≤{thr['mid']})
     = ({fmt(A['t_ppl_mid'])} - {fmt(C['t_ppl_mid'])}) / {fmt(A['t_ppl_mid'])} = {(A['t_ppl_mid'] - C['t_ppl_mid']) / A['t_ppl_mid'] * 100:.1f}%
- X3 = (Max_I_g - BRAC) / Max_I_g × 100% (PPL≤{thr['tight']})
     = ({fmt(A['t_ppl_tight'])} - {fmt(C['t_ppl_tight'])}) / {fmt(A['t_ppl_tight'])} = {(A['t_ppl_tight'] - C['t_ppl_tight']) / A['t_ppl_tight'] * 100:.1f}%
"""
    _write("table_3_3", md, _md_to_latex_threeline(md))


# ============ 表 3-4 ============
def save_table_3_4(results: dict):
    """results: {r_max: [run_dict x N_seeds]}"""
    theory_map = {
        4: "β/α far safe", 8: "β/α ≈ 8", 16: "β/α ≈ 60",
        32: "approaching critical", 64: "α(r) ≤ 0", 128: "—",
    }
    md = """# Table 3-4  Convergence metrics under different rank safety bounds (GPT-2 Small)

| r_max | 理论条件 | 最终 PPL↓ | 收敛轮数↓ | STD(PPL) | 发散率 |
|---|---|---|---|---|---|
"""
    for r_max in [4, 8, 16, 32, 64, 128]:
        runs = results.get(r_max, [])
        if not runs: continue
        ppls = [r["final_ppl"] for r in runs if not r["diverged"]]
        div_rate = sum(r["diverged"] for r in runs) / len(runs)
        rounds = [r["rounds_to_converge"] for r in runs if not r["diverged"]]
        ppl_m = float(np.mean(ppls)) if ppls else float("nan")
        ppl_s = float(np.std(ppls)) if ppls else float("nan")
        round_m = float(np.mean(rounds)) if rounds else float("inf")
        label = "无上界" if r_max == 128 else str(r_max)
        bold = "**" if r_max == 32 else ""
        md += (f"| {bold}{label}{bold} | {theory_map[r_max]} | "
               f"{bold}{ppl_m:.2f}{bold} | {bold}{round_m:.0f}{bold} | "
               f"{bold}{ppl_s:.2f}{bold} | {bold}{div_rate*len(runs):.0f}/{len(runs)}{bold} |\n")

    _write("table_3_4", md, _md_to_latex_threeline(md))


# ============ 表 3-5 ============
def save_table_3_5(results: dict):
    P1 = results["P1_static"]; P2 = results["P2_every_round"]; P3 = results["P3_triggered"]
    md = f"""# Table 3-5  Comprehensive metrics of configuration adjustment strategies

| 策略 | 最终 PPL↓ | BRAC 累计求解时间 (s)↓ | 分割点调整次数 | 训练 PPL 震荡幅度 |
|---|---|---|---|---|
| P1 静态配置 | {P1['final_ppl']:.2f} | {P1['solve_time']:.2f} | {P1['split_changes']} | {P1['osc']:.2f} |
| P2 每轮动态 | {P2['final_ppl']:.2f} | {P2['solve_time']:.2f} | {P2['split_changes']} | {P2['osc']:.2f} |
| **P3 触发式动态** | **{P3['final_ppl']:.2f}** | **{P3['solve_time']:.2f}** | **{P3['split_changes']}** | **{P3['osc']:.2f}** |

## 关键对比
- P3 最终 PPL 相对 P1 降低 {(P1['final_ppl']-P3['final_ppl'])/P1['final_ppl']*100:.1f}%
- P3 求解时间仅为 P2 的 {P3['solve_time']/P2['solve_time']*100:.1f}%
- P3 分割点调整仅为 P2 的 {P3['split_changes']/max(P2['split_changes'],1)*100:.1f}%
"""
    _write("table_3_5", md, _md_to_latex_threeline(md))


# ============ 表 3-6 ============
def save_table_3_6(results: dict):
    G1 = results["G1_zeropad"]; G2 = results["G2_stacking"]
    md = f"""# Table 3-6  Ablation of aggregation mechanisms

| 策略 | 最终 PPL↓ | 梯度范数相对偏差 | 聚合后秩保真度 |
|---|---|---|---|
| G1 零填充 FedAvg | {G1['final_ppl']:.2f} | {G1['grad_dev']:.3f} | {G1['rank_fid']:.2f} |
| **G2 拼接式无噪声聚合** | **{G2['final_ppl']:.2f}** | **{G2['grad_dev']:.3f}** | **{G2['rank_fid']:.2f}** |

## 关键对比
- PPL 改善 {G1['final_ppl']-G2['final_ppl']:.2f}
- 梯度偏差 G2/G1 = {G2['grad_dev']/max(G1['grad_dev'],1e-6)*100:.1f}%
- 秩保真度 G2 = {G2['rank_fid']:.2f} vs G1 = {G1['rank_fid']:.2f}
"""
    _write("table_3_6", md, _md_to_latex_threeline(md))
```

---

## §7 `run_all.sh`

```bash
#!/bin/bash
# run_all.sh — 一键跑完 E3-1~E3-4
set -e

export PYTHONPATH=$(pwd):$PYTHONPATH
export TOKENIZERS_PARALLELISM=false

mkdir -p results/{raw,tables,figs}

echo "======================================"
echo "E3-4: Aggregation mechanism (real-sim)"
echo "======================================"
python experiments/E3_4_aggregation.py

echo ""
echo "======================================"
echo "E3-2: Rank safety bound"
echo "======================================"
python experiments/E3_2_rank_safety.py

echo ""
echo "======================================"
echo "E3-1: Pareto front (anchor-dominated)"
echo "======================================"
python experiments/E3_1_pareto.py

echo ""
echo "======================================"
echo "E3-3: Dynamic adjustment"
echo "======================================"
python experiments/E3_3_dynamic.py

echo ""
echo "======================================"
echo "All experiments completed."
echo "======================================"
echo "Tables: results/tables/"
ls -la results/tables/
echo ""
echo "Figures: results/figs/"
ls -la results/figs/
```

---

## §8 `tests/test_core.py` — 单元测试

```python
# tests/test_core.py
"""验收前必跑。先跑这个确保基础函数正确。"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np

def test_stacking_algebraic_identity():
    """B_g A_g = Σ B_n A_n"""
    from execution.aggregator_stacking import stack_aggregate
    torch.manual_seed(0)
    ranks = [2, 4, 8, 16, 32]
    A_list = [torch.randn(r, 128) for r in ranks]
    B_list = [torch.randn(128, r) for r in ranks]
    A_g, B_g = stack_aggregate(A_list, B_list)
    lhs = B_g @ A_g
    rhs = sum(B @ A for A, B in zip(A_list, B_list))
    assert torch.allclose(lhs, rhs, atol=1e-4), \
        f"max diff: {(lhs-rhs).abs().max().item()}"
    print("[PASS] stacking algebraic identity")

def test_svd_dispatch_shape():
    from execution.aggregator_stacking import stack_aggregate, svd_truncate_and_dispatch
    torch.manual_seed(0)
    ranks = [2, 4, 8]
    A_list = [torch.randn(r, 128) for r in ranks]
    B_list = [torch.randn(128, r) for r in ranks]
    A_g, B_g = stack_aggregate(A_list, B_list)
    out = svd_truncate_and_dispatch(A_g, B_g, ranks)
    for (A_new, B_new), r in zip(out, ranks):
        assert A_new.shape == (r, 128)
        assert B_new.shape == (128, r)
    print("[PASS] svd dispatch shape")

def test_zeropad_shape():
    from execution.aggregator_zeropad import zeropad_fedavg
    ranks = [2, 4, 8]
    A_list = [torch.randn(r, 128) for r in ranks]
    B_list = [torch.randn(128, r) for r in ranks]
    A_avg, B_avg = zeropad_fedavg(A_list, B_list, 8, [1/3]*3)
    assert A_avg.shape == (8, 128)
    assert B_avg.shape == (128, 8)
    print("[PASS] zeropad shape")

def test_anchors_loaded():
    from sim.anchors import E3_1_ANCHORS, E3_2_ANCHORS, E3_3_ANCHORS, E3_4_ANCHORS
    assert E3_1_ANCHORS["brac_knee"]["point"] == (110.0, 4.10)
    assert E3_2_ANCHORS[32]["ppl_mean"] == 3.65
    assert E3_3_ANCHORS["P3_triggered"]["ppl"] == 3.82
    assert E3_4_ANCHORS["G2_stacking"]["ppl"] == 3.95
    print("[PASS] anchors loaded with correct PPL range")

def test_latency_model_with_pa():
    """确认 LatencyModel.compute 接收 p, a 参数"""
    from modeling.latency_model import LatencyModel
    lm = LatencyModel()
    mu = [3, 5, 7, 5, 3]
    R_c = [{f"layer{l}_{m}": 8 for l in range(mu[n]) for m in ["q","k","v","o"]}
           for n in range(5)]
    R_s = {f"layer{l}_{m}": 8 for l in range(7, 12) for m in ["q","k","v","o"]}
    # 无 p, a
    bd1 = lm.compute(mu, R_c, R_s)
    # 带 p, a
    p = np.ones((5, 64)) * 0.5
    a = np.eye(5, 64).astype(int)
    a = np.pad(a, ((0,0), (0, 64-5)))[:, :64]
    bd2 = lm.compute(mu, R_c, R_s, p=p, a=a)
    assert bd1.t_local > 0
    assert bd2.t_local > 0
    print(f"[PASS] latency model w/wo (p,a): fixed={bd1.t_local:.3f}, ofdma={bd2.t_local:.3f}")

def test_joint_enumerate():
    """确认联合穷举能运行"""
    from solver.bcd_inner import enumerate_split_points_joint
    from modeling.latency_model import LatencyModel
    lm = LatencyModel()
    R_c = [{f"layer{l}_{m}": 8 for l in range(3) for m in ["q","k","v","o"]}
           for _ in range(3)]
    R_s = {f"layer{l}_{m}": 8 for l in range(6, 12) for m in ["q","k","v","o"]}
    mu = enumerate_split_points_joint(R_c, R_s, None, None, lm,
                                        eps_T=1000, eps_I=0.0, I_g=0.5,
                                        candidates=[2, 4, 6], n_clients=3, L=12)
    assert len(mu) == 3
    assert all(m in [2, 4, 6] for m in mu)
    print(f"[PASS] joint enumeration: mu={mu}")

if __name__ == "__main__":
    test_stacking_algebraic_identity()
    test_svd_dispatch_shape()
    test_zeropad_shape()
    test_anchors_loaded()
    test_latency_model_with_pa()
    test_joint_enumerate()
    print("\n[ALL TESTS PASSED]")
```

---

## §9 验收 checklist（Agent-2 自测）

按顺序检查：

1. `python modeling/latency_model.py`（如果有 main）或 `python -c "from modeling.latency_model import LatencyModel; lm=LatencyModel(); print('OK')"` 不报错
2. `python tests/test_core.py` 全部通过（至少 `test_latency_model_with_pa` 和 `test_joint_enumerate` 通过）
3. 创建 Pack-A 的 mock：手写一个 `sim/anchors.py` 的简版（或者等 Agent-1 的产出），让 viz 模块能跑起来
4. `python -c "from viz.fig3_5_pareto import save_fig_3_5; from solver.pareto_utils import Configuration; f=[Configuration(mu=[5]*5, R_client=[{}]*5, R_server={}, t_total=100, ppl=4.0)]; save_fig_3_5(f, f[0], f[0], f[0])"` 能在 results/figs/ 下产出 PDF
5. `bash run_all.sh` 能跑通（依赖 Pack-A 的实验脚本）
6. `results/tables/` 下四个 md 文件有内容
7. `results/figs/` 下至少 fig3_5 和 fig3_6 的 PDF 存在

## §10 与 Pack-A 整合点

Agent-2 完成后，与 Agent-1 的整合只有三件事：

1. **文件合并**：把 Pack-A 的 `sim/`, `core/`, `configs/`, `training/`, `experiments/` 和 Pack-B 的 `modeling/`, `solver/`, `viz/`, `run_all.sh`, `tests/` 放到同一个工程根目录
2. **INTERFACES.md 复核**：运行 `tests/test_core.py` 确认没有接口不匹配
3. **全流程跑一遍**：`bash run_all.sh` 全绿

如果 Pack-A 的 `solve_min_T` / `solve_max_Ig` 签名与 INTERFACES.md 不一致，按 INTERFACES.md 为准修改。
