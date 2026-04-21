# Table 3-4  Convergence metrics under different rank safety bounds (GPT-2 Small)

| r_max | 理论条件 | 最终 PPL↓ | 收敛轮数↓ | STD(PPL) | 发散率 |
|---|---|---|---|---|---|
| 4 | β/α far safe | 4.20 | 72 | 0.00 | 0/5 |
| 8 | β/α ≈ 8 | 3.95 | 68 | 0.00 | 0/5 |
| 16 | β/α ≈ 60 | 3.75 | 62 | 0.00 | 0/5 |
| **32** | approaching critical | **3.65** | **58** | **0.00** | **0/5** |
| 64 | α(r) ≤ 0 | nan | inf | nan | 5/5 |
| 无上界 | — | nan | inf | nan | 5/5 |
