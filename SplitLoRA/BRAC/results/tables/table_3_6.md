# Table 3-6  Ablation of aggregation mechanisms

| Strategy | Final PPL | Gradient norm deviation | Rank fidelity |
|---|---|---|---|
| G1 zero-pad FedAvg | 4.15 | 0.082 | 0.78 |
| **G2 stacking aggregation** | **3.95** | **0.012** | **0.96** |

## Key comparisons
- PPL improvement: 0.20
- Gradient deviation G2/G1: 14.6%
- Rank fidelity G2=0.96 vs G1=0.78
