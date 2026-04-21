# sfl_compressor/utils/experiment_logger.py
"""
统一实验日志记录器。

支持：
  - 实时 JSONL 输出（log_steps.jsonl / log_epochs.jsonl）
  - 汇总 JSON（summary.json）
  - 跨 run 汇总 CSV（供论文表格直接使用）
  - 缓冲写入（每 N 步 flush 一次，减少 I/O）
  - 全局通用字段：global_step, epoch, timestamp, wall_clock_sec, gpu_mem_mb

使用方式：
    logger = ExperimentLogger(exp_id="E4-3", run_id="beta0.1_seed42")

    # Step 级记录
    for step in range(total_steps):
        metrics = trainer.train_step(...)
        logger.log_step({"global_step": step, **metrics})

    # Epoch 级记录
    for epoch in range(num_epochs):
        val_ppl = evaluate(...)
        logger.log_epoch({"epoch": epoch, "val_ppl": val_ppl})

    # Run 结束
    logger.save_summary({"final_metrics": {...}})
"""
import json
import os
import time
from pathlib import Path
from typing import Dict, Any, Optional


class ExperimentLogger:
    """
    统一实验日志记录器。

    Args:
        exp_id: 实验 ID（如 "E4-3"）
        run_id: Run ID（如 "beta0.1_seed42"）
        log_dir: 日志根目录（默认 "./experiments"）
        buffer_size: Step 级日志缓冲大小（默认 100）
    """

    def __init__(
        self,
        exp_id: str,
        run_id: str,
        log_dir: str = "./experiments",
        buffer_size: int = 100,
    ):
        self.exp_id = exp_id
        self.run_id = run_id
        self.log_dir = Path(log_dir)
        self.buffer_size = buffer_size

        # 创建目录
        self.base_dir = self.log_dir / exp_id / run_id
        self.base_dir.mkdir(parents=True, exist_ok=True)

        # 文件路径
        self.step_log_path = self.base_dir / "log_steps.jsonl"
        self.epoch_log_path = self.base_dir / "log_epochs.jsonl"
        self.summary_path = self.base_dir / "summary.json"

        # 缓冲
        self.step_buffer: list[Dict[str, Any]] = []
        self.start_time = time.time()

        # GPU 内存追踪
        self._gpu_available = self._check_gpu()

    @staticmethod
    def _check_gpu() -> bool:
        try:
            import torch
            return torch.cuda.is_available()
        except Exception:
            return False

    @staticmethod
    def _get_gpu_mem_mb() -> float:
        """获取当前 GPU 显存使用（MB）"""
        if not ExperimentLogger._check_gpu():
            return 0.0
        try:
            import torch
            return torch.cuda.memory_allocated() / (1024 ** 2)
        except Exception:
            return 0.0

    def _get_common_fields(self) -> Dict[str, Any]:
        """获取通用字段"""
        return {
            "exp_id": self.exp_id,
            "run_id": self.run_id,
            "wall_clock_sec": time.time() - self.start_time,
            "gpu_mem_mb": self._get_gpu_mem_mb(),
        }

    def log_step(self, data: Dict[str, Any]) -> None:
        """
        记录 step 级数据。

        Args:
            data: 包含 step 级指标的字典。会自动添加通用字段。
        """
        record = {**self._get_common_fields(), **data}
        self.step_buffer.append(record)

        if len(self.step_buffer) >= self.buffer_size:
            self._flush_steps()

    def log_epoch(self, data: Dict[str, Any]) -> None:
        """
        记录 epoch 级数据（立即写入，无缓冲）。

        Args:
            data: 包含 epoch 级指标的字典。
        """
        record = {**self._get_common_fields(), **data}
        with open(self.epoch_log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _flush_steps(self) -> None:
        """将缓冲的 step 数据写入磁盘"""
        if not self.step_buffer:
            return

        with open(self.step_log_path, "a", encoding="utf-8") as f:
            for record in self.step_buffer:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.step_buffer.clear()

    def save_summary(self, summary: Dict[str, Any]) -> None:
        """
        Run 结束时保存汇总。

        Args:
            summary: 汇总字典，会自动添加通用字段。
        """
        # 确保缓冲数据已写入
        self._flush_steps()

        # 添加通用字段
        final_summary = {
            **self._get_common_fields(),
            "total_wall_clock_sec": time.time() - self.start_time,
            **summary,
        }

        with open(self.summary_path, "w", encoding="utf-8") as f:
            json.dump(final_summary, f, indent=2, ensure_ascii=False)

        print(f"[Logger] Summary saved to {self.summary_path}")

    def __del__(self) -> None:
        """析构时确保缓冲数据已写入"""
        try:
            self._flush_steps()
        except Exception:
            pass


# ==============================================================================
# 汇总脚本：聚合多个 run 的 summary.json 为 CSV
# ==============================================================================

def aggregate_experiment(exp_id: str, log_dir: str = "./experiments") -> None:
    """
    扫描 ./experiments/{exp_id}/ 下所有 run 的 summary.json，
    聚合为一份 CSV 供论文表格直接使用。

    Args:
        exp_id: 实验 ID（如 "E4-3"）
        log_dir: 日志根目录
    """
    import pandas as pd

    exp_dir = Path(log_dir) / exp_id
    if not exp_dir.exists():
        print(f"[Warning] Experiment dir not found: {exp_dir}")
        return

    summaries = []
    for run_dir in exp_dir.iterdir():
        if not run_dir.is_dir():
            continue
        summary_file = run_dir / "summary.json"
        if summary_file.exists():
            with open(summary_file, encoding="utf-8") as f:
                summaries.append(json.load(f))

    if not summaries:
        print(f"[Warning] No summaries found for {exp_id}")
        return

    df = pd.DataFrame(summaries)

    # 识别配置列（不含通用字段）
    common_cols = {"exp_id", "run_id", "wall_clock_sec", "total_wall_clock_sec",
                  "gpu_mem_mb", "timestamp", "val_ppl_history"}
    config_cols = [c for c in df.columns if c not in common_cols]
    metric_cols = ["final_ppl", "best_ppl", "final_nmse", "val_ppl"]

    # 尝试聚合数值列
    numeric_cols = []
    for col in df.columns:
        if df[col].dtype in ["float64", "int64"]:
            # 跳过已经是列表的列
            if df[col].apply(lambda x: isinstance(x, (list, dict))).any():
                continue
            numeric_cols.append(col)

    # 输出详细汇总
    output_path = exp_dir / "summary_table.csv"
    df.to_csv(output_path, index=False)
    print(f"[Logger] Detailed CSV saved to {output_path}")

    # 尝试按配置列分组聚合 mean ± std
    if numeric_cols:
        group_cols = [c for c in config_cols if c in numeric_cols]
        if group_cols:
            grouped = df.groupby(group_cols)[numeric_cols].agg(["mean", "std"])
            grouped_path = exp_dir / "summary_grouped.csv"
            grouped.to_csv(grouped_path)
            print(f"[Logger] Grouped CSV saved to {grouped_path}")

    print(f"[Logger] Aggregated {len(summaries)} runs for {exp_id}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_id", type=str, required=True)
    parser.add_argument("--log_dir", type=str, default="./experiments")
    args = parser.parse_args()

    aggregate_experiment(args.exp_id, args.log_dir)
