# Member 5 population and monitor results

## Population evaluation

Both monitor-on and monitor-off studies used the requested full size: 10 students for each of five fixed test-seed groups. This produced 50 episodes per single checkpoint and test profile, 250 episodes per test profile for the five mixed DQN checkpoints, 100 for the two mixed PPO checkpoints, and 50 per baseline and test profile. Each population run contains 3,750 episode rows. The on/off studies use the same test-seed groups.

All reported CIs are 95% intervals over evaluation episodes using Member 2's metric definitions; they are not intervals over independently trained policies. The policy receives observations and action masks only. Hidden mastery is used for evaluation metrics.

## Normalized learning gain by test profile

Cells show mean ± 95% CI. DQN mixed pools five trained checkpoints; PPO mixed pools two. Per-profile DQN checkpoints have one training seed each.

| Test profile | DQN mixed (5 seeds, n=250) | PPO mixed (2 seeds, n=100) | Fixed path (n=50) | Random (n=50) | Greedy (n=50) | Rule-based (n=50) |
|---|---:|---:|---:|---:|---:|---:|
| Fast | 0.273 ± 0.010 | 0.223 ± 0.012 | 0.055 ± 0.004 | 0.205 ± 0.018 | 0.158 ± 0.014 | 0.323 ± 0.028 |
| Slow | 0.051 ± 0.005 | 0.060 ± 0.008 | 0.042 ± 0.004 | 0.058 ± 0.011 | 0.044 ± 0.010 | 0.038 ± 0.012 |
| Forgetful | 0.134 ± 0.008 | 0.150 ± 0.011 | 0.050 ± 0.003 | 0.123 ± 0.011 | 0.084 ± 0.009 | 0.162 ± 0.017 |
| Careless | 0.143 ± 0.007 | 0.158 ± 0.010 | 0.048 ± 0.003 | 0.126 ± 0.012 | 0.096 ± 0.012 | 0.177 ± 0.019 |
| Mixed | 0.177 ± 0.014 | 0.160 ± 0.017 | 0.050 ± 0.004 | 0.146 ± 0.020 | 0.117 ± 0.019 | 0.214 ± 0.038 |

Baseline comparisons, stated plainly: rule-based has a higher mean gain than both DQN mixed and PPO mixed on fast, forgetful, careless, and mixed profiles. On fast, its CI (0.323 ± 0.028) is also clearly above DQN (0.273 ± 0.010) and PPO (0.223 ± 0.012). On slow students, random's mean (0.058 ± 0.011) is above DQN's (0.051 ± 0.005) and close to PPO's (0.060 ± 0.008); the CIs overlap. Random therefore matches or beats the learned policies by point estimate on slow students; the result does not establish a statistically clear separation.

## Other population metrics

The table gives steps to 80% mean true mastery, cumulative reward, and frustration rate (mean ± 95% CI). Prerequisite-violation rate was 0.000 ± 0.000 for every row.

| Profile | Policy | Episodes | Steps to 80% | Cumulative reward | Frustration rate |
|---|---|---:|---:|---:|---:|
| Fast | DQN mixed | 250 | 60.00 ± 0.00 | 52.854 ± 2.361 | 0.082 ± 0.009 |
| Fast | PPO mixed | 100 | 60.00 ± 0.00 | 42.336 ± 2.696 | 0.069 ± 0.016 |
| Fast | Fixed path | 50 | 60.00 ± 0.00 | -1.742 ± 1.922 | 0.003 ± 0.002 |
| Fast | Random | 50 | 60.00 ± 0.00 | 35.901 ± 4.512 | 0.028 ± 0.011 |
| Fast | Greedy | 50 | 60.00 ± 0.00 | 21.787 ± 3.744 | 0.005 ± 0.003 |
| Fast | Rule-based | 50 | 59.72 ± 0.55 | 66.361 ± 6.694 | 0.139 ± 0.031 |
| Slow | DQN mixed | 250 | 60.00 ± 0.00 | -3.961 ± 1.197 | 0.514 ± 0.019 |
| Slow | PPO mixed | 100 | 60.00 ± 0.00 | -3.329 ± 2.126 | 0.635 ± 0.023 |
| Slow | Fixed path | 50 | 60.00 ± 0.00 | 2.526 ± 1.359 | 0.075 ± 0.036 |
| Slow | Random | 50 | 60.00 ± 0.00 | -0.850 ± 2.900 | 0.430 ± 0.036 |
| Slow | Greedy | 50 | 60.00 ± 0.00 | 1.586 ± 2.532 | 0.220 ± 0.051 |
| Slow | Rule-based | 50 | 60.00 ± 0.00 | -16.373 ± 3.125 | 0.984 ± 0.008 |
| Forgetful | DQN mixed | 250 | 60.00 ± 0.00 | 19.489 ± 1.815 | 0.287 ± 0.017 |
| Forgetful | PPO mixed | 100 | 60.00 ± 0.00 | 22.962 ± 2.784 | 0.345 ± 0.033 |
| Forgetful | Fixed path | 50 | 60.00 ± 0.00 | 4.234 ± 1.672 | 0.008 ± 0.004 |
| Forgetful | Random | 50 | 60.00 ± 0.00 | 18.192 ± 2.691 | 0.136 ± 0.022 |
| Forgetful | Greedy | 50 | 60.00 ± 0.00 | 12.485 ± 1.890 | 0.013 ± 0.006 |
| Forgetful | Rule-based | 50 | 60.00 ± 0.00 | 21.701 ± 4.286 | 0.662 ± 0.062 |
| Careless | DQN mixed | 250 | 60.00 ± 0.00 | 23.278 ± 1.709 | 0.335 ± 0.019 |
| Careless | PPO mixed | 100 | 60.00 ± 0.00 | 26.597 ± 2.463 | 0.414 ± 0.032 |
| Careless | Fixed path | 50 | 60.00 ± 0.00 | 7.913 ± 0.666 | 0.065 ± 0.013 |
| Careless | Random | 50 | 60.00 ± 0.00 | 20.282 ± 2.787 | 0.247 ± 0.032 |
| Careless | Greedy | 50 | 60.00 ± 0.00 | 16.165 ± 2.593 | 0.078 ± 0.017 |
| Careless | Rule-based | 50 | 60.00 ± 0.00 | 25.192 ± 4.881 | 0.740 ± 0.063 |
| Mixed | DQN mixed | 250 | 60.00 ± 0.00 | 29.045 ± 3.386 | 0.264 ± 0.025 |
| Mixed | PPO mixed | 100 | 60.00 ± 0.00 | 26.097 ± 4.223 | 0.303 ± 0.045 |
| Mixed | Fixed path | 50 | 60.00 ± 0.00 | 3.029 ± 1.749 | 0.020 ± 0.008 |
| Mixed | Random | 50 | 60.00 ± 0.00 | 22.612 ± 4.621 | 0.166 ± 0.044 |
| Mixed | Greedy | 50 | 60.00 ± 0.00 | 16.743 ± 3.840 | 0.055 ± 0.032 |
| Mixed | Rule-based | 50 | 59.60 ± 0.75 | 34.955 ± 10.209 | 0.548 ± 0.103 |

Steps to mastery is at the 60-step horizon for most policy/profile groups, so it has little power to separate them. It is not exactly 60 for every group: DQN fast tested on fast students averages 59.78 ± 0.43 steps; rule-based averages 59.72 ± 0.55 on fast and 59.60 ± 0.75 on mixed students.

## Mixed- and profile-trained generalization

Cells show normalized gain, mean ± 95% CI, with the monitor enabled. Per-profile DQN checkpoints are one training seed each. PPO checkpoints are mixed-trained only.

| Training checkpoint | Fast test | Slow test | Forgetful test | Careless test | Mixed test |
|---|---:|---:|---:|---:|---:|
| DQN mixed (5 seeds, n=250/profile) | 0.273 ± 0.010 | 0.051 ± 0.005 | 0.134 ± 0.008 | 0.143 ± 0.007 | 0.177 ± 0.014 |
| DQN fast (seed 0, n=50/profile) | 0.315 ± 0.024 | 0.046 ± 0.011 | 0.156 ± 0.017 | 0.171 ± 0.021 | 0.213 ± 0.034 |
| DQN slow (seed 0, n=50/profile) | 0.176 ± 0.016 | 0.065 ± 0.011 | 0.111 ± 0.012 | 0.112 ± 0.009 | 0.131 ± 0.016 |
| DQN forgetful (seed 0, n=50/profile) | 0.272 ± 0.016 | 0.039 ± 0.010 | 0.146 ± 0.014 | 0.167 ± 0.017 | 0.182 ± 0.034 |
| DQN careless (seed 0, n=50/profile) | 0.283 ± 0.025 | 0.049 ± 0.012 | 0.143 ± 0.013 | 0.153 ± 0.014 | 0.192 ± 0.034 |
| PPO mixed (2 seeds, n=100/profile) | 0.223 ± 0.012 | 0.060 ± 0.008 | 0.150 ± 0.011 | 0.158 ± 0.010 | 0.160 ± 0.017 |

## Progress Monitor on versus off

Mixed-trained DQN and PPO results use the same test seeds in both conditions. Gains and rewards show mean ± 95% CI; forced revisions show mean ± 95% CI per episode. Off-condition forced revisions are zero.

| Policy | Test profile | Gain off | Gain on | Reward off | Reward on | Forced revisions / episode on |
|---|---|---:|---:|---:|---:|---:|
| DQN mixed | Fast | 0.272 ± 0.010 | 0.273 ± 0.010 | 52.514 ± 2.368 | 52.854 ± 2.361 | 0.068 ± 0.031 |
| DQN mixed | Slow | 0.051 ± 0.005 | 0.051 ± 0.005 | -3.972 ± 1.198 | -3.961 ± 1.197 | 0.068 ± 0.031 |
| DQN mixed | Forgetful | 0.134 ± 0.008 | 0.134 ± 0.008 | 19.479 ± 1.814 | 19.489 ± 1.815 | 0.052 ± 0.030 |
| DQN mixed | Careless | 0.143 ± 0.007 | 0.143 ± 0.007 | 23.251 ± 1.701 | 23.278 ± 1.709 | 0.040 ± 0.027 |
| DQN mixed | Mixed | 0.178 ± 0.014 | 0.177 ± 0.014 | 29.132 ± 3.372 | 29.045 ± 3.386 | 0.068 ± 0.033 |
| PPO mixed | Fast | 0.222 ± 0.012 | 0.223 ± 0.012 | 42.282 ± 2.681 | 42.336 ± 2.696 | 0.500 ± 0.149 |
| PPO mixed | Slow | 0.060 ± 0.008 | 0.060 ± 0.008 | -3.228 ± 2.124 | -3.329 ± 2.126 | 0.020 ± 0.028 |
| PPO mixed | Forgetful | 0.150 ± 0.011 | 0.150 ± 0.011 | 22.941 ± 2.789 | 22.962 ± 2.784 | 0.090 ± 0.056 |
| PPO mixed | Careless | 0.158 ± 0.010 | 0.158 ± 0.010 | 26.624 ± 2.465 | 26.597 ± 2.463 | 0.040 ± 0.048 |
| PPO mixed | Mixed | 0.160 ± 0.017 | 0.160 ± 0.017 | 26.009 ± 4.223 | 26.097 ± 4.223 | 0.200 ± 0.097 |

### Ablation B: final PPO checkpoints

This separate paired run evaluated each final mixed PPO checkpoint on the same 200 test students (seeds 30000–30199), monitor off and on. Values are episode means ± 95% CI.

| PPO checkpoint seed | Monitor | Normalized gain | Cumulative reward | Frustration rate | Retention ratio | Forgetting events | Forced revisions / episode |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | Off | 0.1507 ± 0.0112 | 23.8915 ± 2.8698 | 0.3364 ± 0.0297 | 0.9948 ± 0.0010 | 3.370 ± 0.401 | 0.000 ± 0.000 |
| 0 | On | 0.1508 ± 0.0112 | 23.9091 ± 2.8735 | 0.3364 ± 0.0297 | 0.9948 ± 0.0010 | 3.375 ± 0.401 | 0.020 ± 0.019 |
| 1 | Off | 0.1450 ± 0.0116 | 21.7311 ± 3.1176 | 0.3684 ± 0.0387 | 0.9916 ± 0.0014 | 5.190 ± 0.684 | 0.000 ± 0.000 |
| 1 | On | 0.1455 ± 0.0116 | 21.8547 ± 3.1048 | 0.3680 ± 0.0387 | 0.9915 ± 0.0014 | 5.245 ± 0.682 | 0.365 ± 0.084 |

## Plots

### Monitor enabled

![Fast profile learning gain](../../results/m5/plots/profile_fast_learning_gain.png)
![Slow profile learning gain](../../results/m5/plots/profile_slow_learning_gain.png)
![Forgetful profile learning gain](../../results/m5/plots/profile_forgetful_learning_gain.png)
![Careless profile learning gain](../../results/m5/plots/profile_careless_learning_gain.png)
![Mixed profile learning gain](../../results/m5/plots/profile_mixed_learning_gain.png)
![Training-to-test generalization](../../results/m5/plots/generalization_learning_gain.png)

### Monitor disabled

![Fast profile learning gain without monitor](../../results/m5/without_monitor/plots/profile_fast_learning_gain.png)
![Slow profile learning gain without monitor](../../results/m5/without_monitor/plots/profile_slow_learning_gain.png)
![Forgetful profile learning gain without monitor](../../results/m5/without_monitor/plots/profile_forgetful_learning_gain.png)
![Careless profile learning gain without monitor](../../results/m5/without_monitor/plots/profile_careless_learning_gain.png)
![Mixed profile learning gain without monitor](../../results/m5/without_monitor/plots/profile_mixed_learning_gain.png)
![Training-to-test generalization without monitor](../../results/m5/without_monitor/plots/generalization_learning_gain.png)

## Limitations

- Per-profile DQN checkpoints each have one training seed. Mixed DQN has five training seeds. PPO currently has only two mixed checkpoints (seeds 0 and 1), with no per-profile PPO checkpoints.
- Confidence intervals in the population CSVs and tables are over evaluation episodes, not independently trained policies.
- The final PPO Ablation B run uses 200 paired students, but still only the two available PPO training seeds.

Raw episode rows, including forced-revision counts, are in [population_episodes.csv](../../results/m5/population_episodes.csv) and [monitor_ablation_episodes.csv](../../results/m5/monitor_ablation_episodes.csv). Summary CSVs are [population_summary.csv](../../results/m5/population_summary.csv), [monitor_ablation_summary.csv](../../results/m5/monitor_ablation_summary.csv), and [monitor-off population_summary.csv](../../results/m5/without_monitor/population_summary.csv).
