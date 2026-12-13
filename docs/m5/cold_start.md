# Cold-start comparison

Paired evaluation of 200 mixed-population students using fixed seeds, the mixed DQN checkpoint `dqn_mixed_seed0_lr0.0001_eps0.5_tau0.005_n3_demo300_b256.pt`, and 10 early steps. Both conditions use the same student seed and policy; only the observable knowledge-tracer starting belief changes.

The population prior is the configured tracer prior (0.55); the uninformed condition sets the tracer prior to 0. The simulator's hidden student mastery is unchanged between paired runs. Values are mean +/- 95% CI.

| Metric | Population prior | Zero belief |
|---|---:|---:|
| Initial estimated mastery | 0.550 +/- 0.000 | 0.000 +/- 0.000 |
| Reward, first 10 steps | 6.057 +/- 1.257 | 4.958 +/- 0.837 |
| Normalized gain, first 10 steps | 0.035 +/- 0.005 | 0.030 +/- 0.004 |
| Full-episode cumulative reward | 24.375 +/- 3.626 | 18.083 +/- 2.685 |
| Full-episode normalized gain | 0.155 +/- 0.015 | 0.130 +/- 0.010 |
| Steps to 80% mastery (horizon if not reached) | 60.000 +/- 0.000 | 60.000 +/- 0.000 |
| Final mean true mastery | 0.579 +/- 0.011 | 0.568 +/- 0.009 |

## Conclusion

The population-prior condition had higher early normalized learning gain in this run.
This comparison isolates the initial belief supplied to the DQN; the zero-belief case is an out-of-distribution observation for a checkpoint trained with the population prior. It should not be interpreted as a different true student population.
