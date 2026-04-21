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
