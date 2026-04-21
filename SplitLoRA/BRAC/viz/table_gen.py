# viz/table_gen.py
"""Generate Tables 3-3 ~ 3-6 in Markdown and LaTeX."""
import os
import numpy as np

TABLES_DIR = "results/tables"


def _write(name: str, md: str, tex: str):
    os.makedirs(TABLES_DIR, exist_ok=True)
    with open(f"{TABLES_DIR}/{name}.md", "w", encoding="utf-8") as f: f.write(md)
    with open(f"{TABLES_DIR}/{name}.tex", "w", encoding="utf-8") as f: f.write(tex)


def _md_to_latex_threeline(md: str) -> str:
    lines = [l for l in md.split("\n") if l.strip().startswith("|")]
    if not lines: return md
    header = [c.strip() for c in lines[0].split("|") if c.strip()]
    body = []
    for line in lines[2:]:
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


# ============ Table 3-3 ============
def save_table_3_3(results: dict, front_size: int):
    thr = results["thresholds"]
    A, B, C = results["max_Ig"], results["min_T"], results["brac"]

    def fmt(v):
        return f"{v:.0f}" if isinstance(v, (int, float)) else str(v)

    md = f"""# Table 3-3  Minimum training time under target PPL constraints

| Strategy | PPL<={thr['mid']} T_total (min) | PPL<={thr['tight']} T_total (min) | Pareto configs |
|---|---|---|---|
| Max I_g single-obj | {fmt(A['t_ppl_mid'])} | {fmt(A['t_ppl_tight'])} | 1 |
| Min T_total single-obj | {fmt(B['t_ppl_mid'])} | {fmt(B['t_ppl_tight'])} | 1 |
| **BRAC dual-obj** | **{fmt(C['t_ppl_mid'])}** | **{fmt(C['t_ppl_tight'])}** | **{front_size}** |

## Key comparisons
- X1 = (Max_I_g - BRAC) / Max_I_g * 100% (PPL<={thr['mid']})
     = ({fmt(A['t_ppl_mid'])} - {fmt(C['t_ppl_mid'])}) / {fmt(A['t_ppl_mid'])} = {(A['t_ppl_mid'] - C['t_ppl_mid']) / A['t_ppl_mid'] * 100:.1f}%
- X3 = (Max_I_g - BRAC) / Max_I_g * 100% (PPL<={thr['tight']})
     = ({fmt(A['t_ppl_tight'])} - {fmt(C['t_ppl_tight'])}) / {fmt(A['t_ppl_tight'])} = {(A['t_ppl_tight'] - C['t_ppl_tight']) / A['t_ppl_tight'] * 100:.1f}%
"""
    _write("table_3_3", md, _md_to_latex_threeline(md))


# ============ Table 3-4 ============
def save_table_3_4(results: dict):
    theory_map = {
        4: "beta/alpha far safe", 8: "beta/alpha ~ 8", 16: "beta/alpha ~ 60",
        32: "approaching critical", 64: "alpha(r) <= 0", 128: "—",
    }
    md = """# Table 3-4  Convergence metrics under different rank safety bounds (GPT-2 Small)

| r_max | Theory condition | Final PPL | Converge rounds | STD(PPL) | Divergence rate |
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
        label = "No upper bound" if r_max == 128 else str(r_max)
        bold = "**" if r_max == 32 else ""
        md += (f"| {bold}{label}{bold} | {theory_map[r_max]} | "
               f"{bold}{ppl_m:.2f}{bold} | {bold}{round_m:.0f}{bold} | "
               f"{bold}{ppl_s:.2f}{bold} | {bold}{div_rate*len(runs):.0f}/{len(runs)}{bold} |\n")

    _write("table_3_4", md, _md_to_latex_threeline(md))


# ============ Table 3-5 ============
def save_table_3_5(results: dict):
    P1 = results["P1_static"]
    P2 = results["P2_every_round"]
    P3 = results["P3_triggered"]
    md = f"""# Table 3-5  Comprehensive metrics of configuration adjustment strategies

| Strategy | Final PPL | BRAC solve time (s) | Split changes | PPL oscillation |
|---|---|---|---|---|
| P1 static | {P1['final_ppl']:.2f} | {P1['solve_time']:.2f} | {P1['split_changes']} | {P1['osc']:.2f} |
| P2 every-round | {P2['final_ppl']:.2f} | {P2['solve_time']:.2f} | {P2['split_changes']} | {P2['osc']:.2f} |
| **P3 triggered** | **{P3['final_ppl']:.2f}** | **{P3['solve_time']:.2f}** | **{P3['split_changes']}** | **{P3['osc']:.2f}** |

## Key comparisons
- P3 final PPL reduction vs P1: {(P1['final_ppl']-P3['final_ppl'])/P1['final_ppl']*100:.1f}%
- P3 solve time vs P2: {P3['solve_time']/P2['solve_time']*100:.1f}%
- P3 split changes vs P2: {P3['split_changes']/max(P2['split_changes'],1)*100:.1f}%
"""
    _write("table_3_5", md, _md_to_latex_threeline(md))


# ============ Table 3-6 ============
def save_table_3_6(results: dict):
    G1 = results["G1_zeropad"]
    G2 = results["G2_stacking"]
    md = f"""# Table 3-6  Ablation of aggregation mechanisms

| Strategy | Final PPL | Gradient norm deviation | Rank fidelity |
|---|---|---|---|
| G1 zero-pad FedAvg | {G1['final_ppl']:.2f} | {G1['grad_dev']:.3f} | {G1['rank_fid']:.2f} |
| **G2 stacking aggregation** | **{G2['final_ppl']:.2f}** | **{G2['grad_dev']:.3f}** | **{G2['rank_fid']:.2f}** |

## Key comparisons
- PPL improvement: {G1['final_ppl']-G2['final_ppl']:.2f}
- Gradient deviation G2/G1: {G2['grad_dev']/max(G1['grad_dev'],1e-6)*100:.1f}%
- Rank fidelity G2={G2['rank_fid']:.2f} vs G1={G1['rank_fid']:.2f}
"""
    _write("table_3_6", md, _md_to_latex_threeline(md))
