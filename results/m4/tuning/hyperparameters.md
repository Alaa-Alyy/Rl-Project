# PPO hyper-parameters (Member 4)

Configuration used for all main results (`PPOConfig` defaults): learning rate 3e-4, rollout 1024 steps, minibatch 128, 10 epochs, gamma 0.95 (= the
environment's documented discount), GAE lambda 0.95, clip 0.2, entropy coefficient 0.01, value coefficient 0.5, gradient clip 0.5, separate actor/critic MLPs [128, 128].
This configuration was chosen a priori; the search below did not replace it.

# PPO hyper-parameter study (validation students)

One-factor-at-a-time sweep around the default (lr 3e-4, rollout 1024, batch 128, entropy 0.01, gamma 0.95, lambda 0.95, clip 0.2); 30,000 steps, seeds [0, 1], 100 validation students (seed base 20000). ± = 95% t-interval over seeds (n=2, so intervals are very wide).

| Config | val reward | val gain | val frustration | train reward (last 20%) |
|---|---|---|---|---|
| batch_size=64 | 5.41 ± 83.58 | 0.068 ± 0.241 | 0.236 | 24.15 |
| lr=0.0005 | 4.66 ± 34.68 | 0.065 ± 0.232 | 0.193 | 23.07 |
| clip_range=0.3 | 3.35 ± 2.39 | 0.043 ± 0.002 | 0.062 | 22.48 |
| gamma=0.99 | 3.11 ± 7.65 | 0.051 ± 0.136 | 0.149 | 21.30 |
| n_steps=2048 | 2.91 ± 7.93 | 0.048 ± 0.054 | 0.151 | 22.33 |
| lr=0.0001 | 2.87 ± 8.40 | 0.052 ± 0.105 | 0.157 | 23.92 |
| ent_coef=0.02 | 2.80 ± 9.31 | 0.053 ± 0.125 | 0.175 | 22.35 |
| ent_coef=0 | 2.07 ± 54.74 | 0.061 ± 0.207 | 0.299 | 21.88 |
| gae_lambda=0.9 | 1.79 ± 22.15 | 0.048 ± 0.063 | 0.181 | 24.19 |
| clip_range=0.1 | 1.60 ± 24.55 | 0.047 ± 0.046 | 0.173 | 21.76 |
| gae_lambda=0.98 | 1.32 ± 28.15 | 0.043 ± 0.002 | 0.139 | 23.22 |
| base | 0.22 ± 14.19 | 0.049 ± 0.075 | 0.264 | 23.63 |
| batch_size=256 | -1.07 ± 2.21 | 0.046 ± 0.028 | 0.272 | 23.46 |
| n_steps=512 | -2.66 ± 5.30 | 0.044 ± 0.009 | 0.330 | 25.80 |

Highest mean validation reward: **batch_size=64** (5.41) vs default 0.22.
The difference to the default is NOT larger than the combined 95% intervals, so it is not statistically distinguishable from the default with this budget.


## Recommendation
* **Keep the default configuration.** In the one-factor-at-a-time search (30k steps, 2 seeds, 100 validation students) no setting was distinguishable from the default:
  the best mean (batch 64) lies inside the default's very wide interval. Picking it would be fitting noise.
* gamma 0.95 is kept because it equals the environment's discount factor (the reward is defined for it); 0.99 was not better on validation.
* Every training run of 30-200k steps ends at a stochastic training reward of ~22-26, whereas the deterministic validation reward at 30k steps is 0-5. The value of
  the hyper-parameters is therefore hidden by the *greedy-vs-sampled* gap; for deployment either sample from the policy or train longer.
* Members 5/6: use 200k steps, 5 seeds, and report both modes. Tune with >=5 seeds and >=100k steps before changing anything. Not investigated: network size, value coefficient, learning-rate schedules,
  interactions between parameters, reward normalisation.
