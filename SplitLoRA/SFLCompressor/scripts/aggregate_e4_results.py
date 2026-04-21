# SFLCompressor/scripts/aggregate_e4_results.py
"""
E4 实验结果汇总脚本。

扫描 ./experiments/{exp_id}/ 下所有 run 的 summary.json，
聚合为一份 CSV 供论文表格直接使用。

用法：
  python scripts/aggregate_e4_results.py --exp_id E4-3
  python scripts/aggregate_e4_results.py --exp_id E4-4
  python scripts/aggregate_e4_results.py --exp_id E4-5
  python scripts/aggregate_e4_results.py --exp_id E4-6
"""
import argparse
import json
from pathlib import Path
from typing import Dict, List, Any

import pandas as pd


def load_all_summaries(exp_dir: Path) -> List[Dict[str, Any]]:
    """加载所有 run 的 summary.json"""
    summaries = []
    for run_dir in exp_dir.iterdir():
        if not run_dir.is_dir():
            continue
        summary_file = run_dir / "summary.json"
        if summary_file.exists():
            try:
                with open(summary_file, encoding="utf-8") as f:
                    summaries.append(json.load(f))
            except Exception as e:
                print(f"[Warning] Failed to load {summary_file}: {e}")
    return summaries


def aggregate_e4_3(summaries: List[Dict], df: pd.DataFrame) -> pd.DataFrame:
    """E4-3: 固定 β 率失真 - 按 beta 分组聚合"""
    # 提取 beta 作为数值列
    if 'config' in df.columns:
        df['beta'] = df['config'].apply(lambda x: x.get('beta', 0) if isinstance(x, dict) else 0)

    # 分组聚合
    group_cols = ['beta'] if 'beta' in df.columns else []
    agg_cols = ['final_ppl', 'best_ppl', 'final_nmse', 'total_time_sec']
    agg_cols = [c for c in agg_cols if c in df.columns]

    if group_cols and agg_cols:
        grouped = df.groupby(group_cols)[agg_cols].agg(['mean', 'std', 'count'])
        grouped.columns = ['_'.join(col).strip() for col in grouped.columns.values]
        return grouped.reset_index()

    return df


def aggregate_e4_4(summaries: List[Dict], df: pd.DataFrame) -> pd.DataFrame:
    """E4-4: β-Adaptive vs 固定 β - 按 strategy 和 bandwidth 分组"""
    if 'config' in df.columns:
        df['strategy'] = df['config'].apply(lambda x: x.get('strategy', 'unknown') if isinstance(x, dict) else 'unknown')
        df['bandwidth'] = df['config'].apply(lambda x: x.get('bandwidth', 0) if isinstance(x, dict) else 0)

    group_cols = [c for c in ['strategy', 'bandwidth'] if c in df.columns]
    agg_cols = ['final_ppl', 'best_ppl', 'total_time_sec']
    agg_cols = [c for c in agg_cols if c in df.columns]

    if group_cols and agg_cols:
        grouped = df.groupby(group_cols)[agg_cols].agg(['mean', 'std', 'count'])
        grouped.columns = ['_'.join(col).strip() for col in grouped.columns.values]
        return grouped.reset_index()

    return df


def aggregate_e4_5(summaries: List[Dict], df: pd.DataFrame) -> pd.DataFrame:
    """E4-5: 影子更新必要性 - 按 shadow_strategy 分组"""
    if 'config' in df.columns:
        df['shadow_strategy'] = df['config'].apply(
            lambda x: x.get('shadow_strategy', 'none') if isinstance(x, dict) else 'none'
        )

    group_cols = ['shadow_strategy'] if 'shadow_strategy' in df.columns else []
    agg_cols = ['final_ppl', 'best_ppl']
    agg_cols = [c for c in agg_cols if c in df.columns]

    if group_cols and agg_cols:
        grouped = df.groupby(group_cols)[agg_cols].agg(['mean', 'std', 'count'])
        grouped.columns = ['_'.join(col).strip() for col in grouped.columns.values]
        return grouped.reset_index()

    return df


def aggregate_e4_6(summaries: List[Dict], df: pd.DataFrame) -> pd.DataFrame:
    """E4-6: 双阶段消融 - 按 ablation_mode 分组"""
    if 'config' in df.columns:
        df['ablation_mode'] = df['config'].apply(
            lambda x: x.get('ablation_mode', 'unknown') if isinstance(x, dict) else 'unknown'
        )

    group_cols = ['ablation_mode'] if 'ablation_mode' in df.columns else []
    agg_cols = ['final_ppl', 'best_ppl']
    agg_cols = [c for c in agg_cols if c in df.columns]

    if group_cols and agg_cols:
        grouped = df.groupby(group_cols)[agg_cols].agg(['mean', 'std', 'count'])
        grouped.columns = ['_'.join(col).strip() for col in grouped.columns.values]
        return grouped.reset_index()

    return df


def aggregate_experiment(exp_id: str, log_dir: str = "./experiments") -> None:
    """
    主聚合函数。
    """
    exp_dir = Path(log_dir) / exp_id
    if not exp_dir.exists():
        print(f"[Error] Experiment dir not found: {exp_dir}")
        return

    summaries = load_all_summaries(exp_dir)
    if not summaries:
        print(f"[Warning] No summaries found for {exp_id}")
        return

    df = pd.DataFrame(summaries)

    # 分离配置和指标
    common_cols = {
        "exp_id", "run_id", "wall_clock_sec", "total_wall_clock_sec",
        "gpu_mem_mb", "timestamp", "val_ppl_history", "config"
    }
    numeric_cols = []
    for col in df.columns:
        if df[col].dtype in ["float64", "int64"]:
            if df[col].apply(lambda x: isinstance(x, (list, dict))).any():
                continue
            numeric_cols.append(col)

    # 输出详细 CSV
    detailed_path = exp_dir / "summary_table.csv"
    df.to_csv(detailed_path, index=False)
    print(f"[OK] Detailed CSV: {detailed_path}")

    # 按实验类型聚合
    if exp_id == "E4-3":
        grouped = aggregate_e4_3(summaries, df)
    elif exp_id == "E4-4":
        grouped = aggregate_e4_4(summaries, df)
    elif exp_id == "E4-5":
        grouped = aggregate_e4_5(summaries, df)
    elif exp_id == "E4-6":
        grouped = aggregate_e4_6(summaries, df)
    else:
        print(f"[Warning] Unknown exp_id: {exp_id}")
        return

    # 输出聚合 CSV
    if not grouped.empty:
        grouped_path = exp_dir / "summary_grouped.csv"
        grouped.to_csv(grouped_path, index=False)
        print(f"[OK] Grouped CSV: {grouped_path}")

    # 输出论文表格格式
    if exp_id == "E4-3":
        print_table_e4_3(grouped, exp_dir)
    elif exp_id == "E4-4":
        print_table_e4_4(grouped, exp_dir)
    elif exp_id == "E4-5":
        print_table_e4_5(grouped, exp_dir)
    elif exp_id == "E4-6":
        print_table_e4_6(grouped, exp_dir)

    print(f"\n[OK] Aggregated {len(summaries)} runs for {exp_id}")


def print_table_e4_3(df: pd.DataFrame, exp_dir: Path):
    """打印 E4-3 论文表格"""
    print("\n" + "=" * 60)
    print("E4-3: 固定 β 率失真权衡 (Rate-Distortion Trade-off)")
    print("=" * 60)
    print(f"{'β':>6} | {'Compression Ratio':>18} | {'Val PPL':>12} | {'ΔPPL':>8}")
    print("-" * 60)

    # 从 best_ppl_mean 获取 PPL
    ppl_col = 'best_ppl_mean' if 'best_ppl_mean' in df.columns else None
    if ppl_col:
        baseline_ppl = df[df['beta'] == 0.01][ppl_col].values[0] if 0.01 in df['beta'].values else None
        for _, row in df.iterrows():
            beta = row.get('beta', 0)
            ppl = row.get(ppl_col, 0)
            delta = ppl - baseline_ppl if baseline_ppl else 0
            cr = 1.0 / (beta + 0.01) * 8  # 近似压缩比
            print(f"{beta:>6.2f} | {cr:>18.1f} | {ppl:>12.4f} | {delta:>+8.4f}")


def print_table_e4_4(df: pd.DataFrame, exp_dir: Path):
    """打印 E4-4 论文表格"""
    print("\n" + "=" * 80)
    print("E4-4: β-Adaptive vs 固定 β")
    print("=" * 80)
    print(f"{'Strategy':>15} | {'Bandwidth':>12} | {'Val PPL':>12} | {'Avg Time (s)':>15}")
    print("-" * 80)

    for _, row in df.iterrows():
        strategy = row.get('strategy', 'unknown')
        bw = row.get('bandwidth', 0)
        ppl = row.get('best_ppl_mean', row.get('final_ppl_mean', 0))
        time_val = row.get('total_time_sec_mean', 0)
        print(f"{strategy:>15} | {bw:>10.0f} Mbps | {ppl:>12.4f} | {time_val:>15.1f}")


def print_table_e4_5(df: pd.DataFrame, exp_dir: Path):
    """打印 E4-5 论文表格"""
    print("\n" + "=" * 60)
    print("E4-5: 影子更新必要性")
    print("=" * 60)
    print(f"{'Shadow Strategy':>18} | {'Val PPL':>12} | {'Interpretation':>30}")
    print("-" * 80)

    for _, row in df.iterrows():
        strat = row.get('shadow_strategy', 'unknown')
        ppl = row.get('best_ppl_mean', row.get('final_ppl_mean', 0))
        interp = {
            'none': '仅预训练，无在线适应',
            'freq50': '每50步影子更新',
            'freq10': '每10步影子更新',
        }.get(strat, strat)
        print(f"{strat:>18} | {ppl:>12.4f} | {interp:>30}")


def print_table_e4_6(df: pd.DataFrame, exp_dir: Path):
    """打印 E4-6 论文表格"""
    print("\n" + "=" * 80)
    print("E4-6: 双阶段正交压缩消融")
    print("=" * 80)
    print(f"{'Mode':>15} | {'Compression':>12} | {'Val PPL':>12} | {'ΔPPL':>8}")
    print("-" * 80)

    baseline_ppl = None
    if 'full' in df['ablation_mode'].values:
        baseline_ppl = df[df['ablation_mode'] == 'full']['best_ppl_mean'].values[0]

    for _, row in df.iterrows():
        mode = row.get('ablation_mode', 'unknown')
        ppl = row.get('best_ppl_mean', row.get('final_ppl_mean', 0))
        delta = ppl - baseline_ppl if baseline_ppl else 0
        cr_map = {'full': '32x', 'token_only': '4x', 'vib_only': '8x', 'none': '1x'}
        cr = cr_map.get(mode, '?')
        print(f"{mode:>15} | {cr:>12} | {ppl:>12.4f} | {delta:>+8.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="E4 实验结果汇总")
    parser.add_argument("--exp_id", type=str, required=True,
                       choices=["E4-3", "E4-4", "E4-5", "E4-6"],
                       help="实验 ID")
    parser.add_argument("--log_dir", type=str, default="./experiments",
                       help="实验日志目录")
    args = parser.parse_args()

    aggregate_experiment(args.exp_id, args.log_dir)
