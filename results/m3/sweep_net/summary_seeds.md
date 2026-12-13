## mixed (5 seed(s): [0, 1, 2, 3, 4])

Config: `lr0.0001_eps0.5_tau0.005_n3_demo300_b256`

| Policy | Reward | Learning gain | Steps to 80% | Violation rate | Frustration | CI over |
|---|---|---|---|---|---|---|
| double_dqn | 26.90 ± 1.71 | 0.168 ± 0.008 | 60.0 | 0.000 | 0.337 ± 0.040 | seeds |
| fixed_path | 3.39 ± 0.92 | 0.048 ± 0.002 | 60.0 | 0.000 | 0.035 ± 0.013 | students |
| random | 19.00 ± 2.61 | 0.131 ± 0.011 | 60.0 | 0.000 | 0.211 ± 0.025 | students |
| greedy | 13.67 ± 1.72 | 0.100 ± 0.008 | 60.0 | 0.000 | 0.075 ± 0.017 | students |
| rule_based | 26.65 ± 4.86 | 0.182 ± 0.018 | 59.9 | 0.000 | 0.618 ± 0.049 | students |
