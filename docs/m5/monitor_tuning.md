# Progress Monitor tuning

The sweep used 20 validation students with seeds `20000`–`20019`. It compared the mixed DQN seed-0 checkpoint and mixed PPO seed-0/seed-1 checkpoints. Each checkpoint used the same validation students with the monitor disabled and enabled. Stagnation was measured on the practiced topic (or the largest topic change when the topic was absent); hidden mastery was not used. These are validation results, not test-set estimates.

| Policy checkpoint | Setting | Threshold | Stagnation steps | Forgetting threshold | Cooldown | Gain without monitor | Gain with monitor | Gain difference | Forced revisions / episode | Forced-step fraction | Reward with monitor |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DQN seed 0 | Existing values | 0.001 | 5 | 0.05 | 5 | 0.142583 | 0.142583 | +0.000000 | 0.000 | 0.0000 | 21.691254 |
| DQN seed 0 | Moderate | 0.005 | 8 | 0.08 | 8 | 0.142583 | 0.142583 | +0.000000 | 0.000 | 0.0000 | 21.691254 |
| DQN seed 0 | Conservative | 0.010 | 10 | 0.15 | 10 | 0.142583 | 0.142583 | +0.000000 | 0.000 | 0.0000 | 21.691254 |
| DQN seed 0 | Low alert | 0.020 | 10 | 0.20 | 10 | 0.142583 | 0.143747 | +0.001164 | 0.100 | 0.0017 | 21.930390 |
| PPO seed 0 | Existing values | 0.001 | 5 | 0.05 | 5 | 0.115520 | 0.116159 | +0.000639 | 0.300 | 0.0050 | 16.024543 |
| PPO seed 0 | Moderate | 0.005 | 8 | 0.08 | 8 | 0.115520 | 0.116741 | +0.001222 | 0.100 | 0.0017 | 16.061411 |
| PPO seed 0 | Conservative | 0.010 | 10 | 0.15 | 10 | 0.115520 | 0.115520 | +0.000000 | 0.000 | 0.0000 | 15.737841 |
| PPO seed 0 | Low alert | 0.020 | 10 | 0.20 | 10 | 0.115520 | 0.113898 | -0.001621 | 0.400 | 0.0067 | 15.407389 |
| PPO seed 1 | Existing values | 0.001 | 5 | 0.05 | 5 | 0.129790 | 0.130385 | +0.000595 | 0.100 | 0.0017 | 17.681106 |
| PPO seed 1 | Moderate | 0.005 | 8 | 0.08 | 8 | 0.129790 | 0.129811 | +0.000021 | 0.150 | 0.0025 | 17.411355 |
| PPO seed 1 | Conservative | 0.010 | 10 | 0.15 | 10 | 0.129790 | 0.130017 | +0.000227 | 0.200 | 0.0033 | 17.430426 |
| PPO seed 1 | Low alert | 0.020 | 10 | 0.20 | 10 | 0.129790 | 0.129436 | -0.000354 | 0.450 | 0.0075 | 17.400993 |

## Chosen defaults

`src/multiagent/config.py` now uses `stagnation_gain_threshold=0.01`, `stagnation_steps=10`, `forgetting_threshold=0.15`, and `revision_cooldown_steps=10`. The conservative setting produced between 0.000 and 0.200 forced revisions per episode in this 20-student sweep, and none of the three checkpoints had lower mean normalized learning gain than its no-monitor run. The sweep is small and only covers the available DQN seed 0 and PPO seeds 0–1; it is not evidence that the effect generalizes to other training seeds or test students.
