# Table 3-3  Minimum training time under target PPL constraints

| Strategy | PPL<=4.5 T_total (min) | PPL<=3.9 T_total (min) | Pareto configs |
|---|---|---|---|
| Max I_g single-obj | 178 | 178 | 1 |
| Min T_total single-obj | 85 | N/A | 1 |
| **BRAC dual-obj** | **110** | **132** | **64** |

## Key comparisons
- X1 = (Max_I_g - BRAC) / Max_I_g * 100% (PPL<=4.5)
     = (178 - 110) / 178 = 38.2%
- X3 = (Max_I_g - BRAC) / Max_I_g * 100% (PPL<=3.9)
     = (178 - 132) / 178 = 25.8%
