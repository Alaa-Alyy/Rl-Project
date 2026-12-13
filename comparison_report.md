# DQN vs MaskablePPO - comparison (auto-generated from results/m4/comparison/*.csv)

Protocol: 5 independent training seeds per agent; DQN = Member 3 final checkpoints (200,000 steps, unchanged); PPO = `experiments/train_ppo` default config (~200,704 steps, rollout-aligned). Both evaluated with `evaluate_policy` on the same 200 TEST students (seed base 30000). ± = 95% t-interval across seeds.

## Final policy quality

| Metric | Double DQN | MaskablePPO | PPO-DQN | Welch p |
|---|---|---|---|---|
| cumulative_reward | 24.20 ± 2.65 (SD 2.13) | 21.23 ± 4.38 (SD 3.53) | -2.974 | 0.153 |
| learning_gain | 0.155 ± 0.011 (SD 0.009) | 0.140 ± 0.017 (SD 0.014) | -0.015 | 0.081 |
| steps_to_mastery | 60.000 ± 0.000 (SD 0.000) | 60.000 ± 0.000 (SD 0.000) | +0.000 | nan |
| prereq_violation_rate | 0.000 ± 0.000 (SD 0.000) | 0.000 ± 0.000 (SD 0.000) | +0.000 | nan |
| frustration_rate | 0.298 ± 0.007 (SD 0.005) | 0.375 ± 0.164 (SD 0.132) | +0.077 | 0.261 |
| mastery_reach_rate | 0.000 ± 0.000 (SD 0.000) | 0.000 ± 0.000 (SD 0.000) | +0.000 | nan |

Baselines on the same test students: fixed_path: reward 3.39, gain 0.048; random: reward 21.32, gain 0.142; greedy: reward 13.67, gain 0.100; rule_based: reward 26.65, gain 0.182.

## Sample efficiency (PPO evaluated on test students at each budget)

| Budget | actual PPO steps | reward | learning gain | frustration |
|---|---|---|---|---|
| 10,000 | 10,240 | 3.35 ± 3.26 | 0.058 ± 0.012 | 0.150 |
| 25,000 | 25,600 | 3.64 ± 2.56 | 0.068 ± 0.014 | 0.264 |
| 50,000 | 50,176 | 5.00 ± 5.97 | 0.070 ± 0.031 | 0.191 |
| 100,000 | 100,352 | 9.25 ± 3.79 | 0.090 ± 0.015 | 0.291 |
| 150,000 | 150,528 | 16.25 ± 3.43 | 0.118 ± 0.019 | 0.339 |
| 200,000 | 200,704 | 21.23 ± 4.38 | 0.140 ± 0.017 | 0.375 |

DQN intermediate-budget checkpoints were not saved by Member 3 (and retraining costs ~35 min/seed on one CPU), so DQN is compared at 200k evaluation steps only; the training-reward panel of `sample_efficiency.png` compares both agents at every budget from their training logs (same train-student sequence; DQN includes epsilon exploration, PPO samples from its policy).

## Reading the results

- Reward difference PPO-DQN = -2.97 (Welch p = 0.153, n = 5 seeds); the 95% intervals overlap, so the data do not support claiming either agent is better on reward.
- With 5 seeds per agent, power is low; absence of significance is not evidence of equivalence.
- `steps_to_mastery` equals the horizon (60) and `mastery_reach_rate` is 0 for every agent: no policy brings the mean true mastery to 0.8 within 60 steps in this environment, so these two metrics do not discriminate between agents here.

## Supplementary: sampled (stochastic) PPO actions
The deterministic arg-max policy used above under-performs PPO's own stochastic policy. Evaluating the same five final checkpoints with
`deterministic=False` on the same 200 test students gives reward 27.53 ± 2.87,
learning gain 0.171 ± 0.015, frustration 0.350, violations 0.
(`results/m4/comparison/ppo_stochastic_eval.json`.) This was run after seeing the deterministic result and on the test students, so treat it as an exploratory
finding, not a pre-planned comparison; DQN was only evaluated greedily (Member 3's protocol), so the fair reading is "PPO's deployed mode matters a lot,
and with sampling PPO is at least on par with DQN". Per-seed rewards: 26.9, 27.4, 24.9, 27.2, 31.3.
