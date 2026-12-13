# Member 3: Double DQN hyperparameter notes

Agent: Double DQN with action masking and three reward-decomposed Q-heads (mastery gain, challenge fit, time cost).
Code: `src/agents/dqn/`. Training script: `experiments/train_dqn.py`.

## 1. Final configuration (used for all main results)

| Hyperparameter | Code default | Final run | Role |
|---|---|---|---|
| Training steps | 150,000 | 200,000 | Training budget (about 3,300 episodes) |
| Learning rate (Adam) | 5e-4 | 1e-4 | Step size |
| Batch size | 128 | 256 | Samples per update |
| Replay buffer | 100,000 (agent) / 300,000 (script) | 300,000 | Experience memory |
| Warm start | 0 episodes | 300 rule-based episodes (18,000 transitions) | Fills the buffer with sensible data first |
| Epsilon start | 1.0 | 0.3 | Initial exploration rate |
| Epsilon end | 0.05 | 0.05 | Final exploration rate |
| Epsilon decay fraction | 0.4 | 0.5 | Share of training spent decaying epsilon |
| Target update (tau) | 0.005 | 0.005 | Soft (Polyak) update every step |
| N-step return | 3 | 3 | Reward propagation length |
| Gamma | 0.95 | 0.95 | Discount factor (matches the proposal) |
| Trunk layers | 256, 256 | 256, 256 | Shared network body |
| Head hidden layer | 128 | 128 | One small network per reward part |
| Learning starts | 2,000 | 2,000 | Minimum buffer size before updates |
| Train frequency | 1 | 1 | One gradient update per env step |
| Reward scale | 0.1 | 0.1 | Scales targets for stable learning |
| Gradient clip | 1.0 | 1.0 | Limits large gradient steps |
| Loss | Smooth L1 | Smooth L1 | Robust to outliers |
| Training students | 500 seeds | 500 seeds | Cycled per episode |

The "code default" column is the starting value in the code. Only the final column was used for the reported results.

Command used for the final runs:

    python -m experiments.train_dqn --steps 200000 --lr 0.0001 --batch 256 --demo-episodes 300 --eps-start 0.3 --eps-fraction 0.5 --seed N

## 2. Main results: mixed population, 5 seeds (256x256, final)

| Seed | Reward | Learning gain | Frustration |
|---|---|---|---|
| 0 | 24.40 | 0.155 | 0.300 |
| 1 | 26.25 | 0.165 | 0.290 |
| 2 | 21.33 | 0.144 | 0.302 |
| 3 | 26.18 | 0.163 | 0.303 |
| 4 | 22.87 | 0.148 | 0.295 |
| **Mean, 95% CI over seeds** | **24.20 ± 2.65** | **0.155 ± 0.011** | **0.298 ± 0.007** |

Seed 0 values are rounded to two decimals. The summary script (`aggregate_seeds`) gives the exact mean 24.20.

Rule-based baseline on the same setup: reward 26.65 ± 4.86, gain 0.182 ± 0.018, frustration 0.618 ± 0.049 (CI over students, not seeds).

## 3. Per-profile checkpoints (seed 0 only, CI over students)

| Profile | DQN reward | Rule-based reward | Random reward | Fixed path reward | DQN gain | Rule gain | DQN frustration | Rule frustration |
|---|---|---|---|---|---|---|---|---|
| Fast | 62.02 ± 2.86 | 63.64 ± 3.29 | 36.89 | -2.82 | 0.309 | 0.313 | 0.112 | 0.172 |
| Slow | 1.42 ± 1.40 | -16.20 ± 1.54 | -2.63 | 3.32 | 0.059 | 0.039 | 0.258 | 0.985 |
| Forgetful | 19.89 ± 1.87 | 20.54 ± 2.34 | 16.86 | 4.05 | 0.136 | 0.158 | 0.348 | 0.696 |
| Careless | 24.10 ± 1.99 | 25.42 ± 2.87 | 19.94 | 7.76 | 0.152 | 0.177 | 0.417 | 0.769 |

Limitation: each profile is a single seed. Treat these as indicative only.

## 4. Tuning checks (mixed population, seed 0, one change at a time)

| Setting changed | Reward (CI over students) | Learning gain | Frustration | Compared with baseline seeds |
|---|---|---|---|---|
| Baseline (256x256, buffer 300k, tau 0.005, eps fraction 0.5) | 24.4 ± 3.6 | 0.155 | 0.30 | Reference |
| Network 128x128 | 28.59 ± 3.95 | 0.173 | 0.330 | Above all 5 baseline seeds |
| Buffer 50k | 19.82 ± 3.06 | 0.135 | 0.239 | Below all 5 baseline seeds |
| Hard target update every 1000 steps (tau 0) | 24.32 ± 3.76 | 0.158 | 0.352 | Within baseline range |
| Epsilon fraction 0.2 | 24.51 ± 3.73 | 0.154 | 0.269 | Within baseline range |

These are single-seed checks. The 5 baseline seeds ranged from 21.3 to 26.3, so differences of a few points may be noise. The 128x128 network (28.59) and the 50k buffer (19.82) fall outside that range. The 128x128 result was then checked on 5 seeds in section 5, and the buffer result was not followed up.

## 5. Network size check (mixed population, 5 seeds, same training settings)

| Network | Reward (95% CI over seeds) | Learning gain | Frustration |
|---|---|---|---|
| 256x256 (final) | 24.20 ± 2.65 | 0.155 ± 0.011 | 0.298 ± 0.007 |
| 128x128 | 26.90 ± 1.71 | 0.168 ± 0.008 | 0.337 ± 0.040 |

Interpretation: 128x128 scored higher on reward and learning gain, but the reward intervals overlap and frustration is higher (0.337 vs 0.298). The gain is not clear enough to justify switching.

Decision: 256x256 stays as the final network. Reasons:
1. The intervals overlap, so the improvement is not established.
2. Switching would mean rerunning the profile checkpoints, plots and Q-logs, which the deadline does not allow.
3. Frustration is worse with 128x128.

The 128x128 result is reported as a tuning check. It is not used in any other table.

## 6. Observations to use in the report

- On the mixed population, DQN's mean reward is slightly below rule-based (24.20 vs 26.65), but the intervals overlap and rule-based has much higher frustration (0.618 vs 0.298).
- DQN has lower frustration than rule-based on mixed, fast, forgetful and careless. The "rule-based frustration" column shows the baseline is much more frustrating.
- On the slow profile, DQN is far better than rule-based (1.42 vs -16.20), but below fixed path (1.42 vs 3.32).
- Learning gain is below rule-based on the mixed, fast, forgetful and careless profiles. It is above rule-based only on the slow profile (0.059 vs 0.039).
- Steps to 80% mastery is about 60 (the episode limit) for every policy, so this metric does not separate the policies. Say so in the report.
- Training curves show reward and gain rising early, then levelling off. Waves are likely from cycling through the same 500 training students. Do not claim continued improvement.
- Violation rate is zero for every policy because action masking blocks invalid actions.

## 7. Known issues and caveats (read before submitting)

- "Mastery gain per episode" in the training plots is a summed per-episode value. The "learning gain" in the tables is a normalised evaluation metric. Do not compare their numbers.
- The per-profile results and the tuning checks are single-seed. Do not present them as 5-seed results.
- The 128x128 network was not used for profiles, plots or Q-logs.
- The Q-log export assumes `student_seeds("test")` exists in the environment code. If the export fails, check the split name in Member 1's code.
- Some earlier sweep output files may have been overwritten where the output folder and tag were the same. The sweep folders (`sweep_net`, `sweep_buffer`, `sweep_target`, `sweep_eps`) were created separately to avoid this.

## 8. Remaining work (for the report's "remaining work" section)

1. Rerun the four profile checkpoints with 128x128 and 5 seeds, if the team wants a better network.
2. Run 5 seeds for each profile instead of 1, for stronger per-profile claims.
3. Replace the single-seed tuning checks with multi-seed checks.
4. Integrate the agent with Member 5 (multi-agent loop) and Member 6 (explanations), using the shared `predict` / `train` / `save` / `load` interface.
5. Confirm the Q-log format with Member 6 before the final demo.

## 9. Interface reference

- `DoubleDQNAgent.train(steps)` is an alias for `learn(steps)`.
- `predict(obs, action_masks=mask)` returns `(action, None)`.
- `q_values(obs, mask)` returns total Q per action (masked actions are -inf).
- `q_head_values(obs)` returns a dict of Q per head, used by the Explanation Agent.
- `save(path)` / `DoubleDQNAgent.load(path)` store and restore the Q-network and config.