# Ablation results (auto-generated; reduced budget)

50,000-step PPO runs, seeds [0, 1, 2], 200 TEST students (seed base 30000); mean ± 95% t-interval over seeds. Same students for every condition. Small budget and 3 seeds: treat as a pilot.

| Condition | reward | gain | violation | frustration | reach | retention | forget events | revision freq |
|---|---|---|---|---|---|---|---|---|
| A1 masked | forgetting on | 7.562 ± 11.250 | 0.085 ± 0.051 | 0.000 ± 0.000 | 0.254 ± 0.086 | 0.000 ± 0.000 | 0.998 ± 0.001 | 1.640 ± 2.575 | 0.000 ± 0.000 |
| A2 NO MASK | forgetting on | 9.895 ± 8.107 | 0.093 ± 0.032 | 0.000 ± 0.000 | 0.251 ± 0.334 | 0.000 ± 0.000 | 0.998 ± 0.001 | 0.515 ± 0.663 | 0.000 ± 0.000 |
| C1 forgetting on (trained on, tested on) | 7.562 ± 11.250 | 0.085 ± 0.051 | 0.000 ± 0.000 | 0.254 ± 0.086 | 0.000 ± 0.000 | 0.998 ± 0.001 | 1.640 ± 2.575 | 0.000 ± 0.000 |
| C2 forgetting OFF (trained off, tested off) | 6.424 ± 11.371 | 0.076 ± 0.053 | 0.000 ± 0.000 | 0.221 ± 0.169 | 0.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| C3 trained ON, tested OFF | 8.123 ± 12.984 | 0.088 ± 0.057 | 0.000 ± 0.000 | 0.254 ± 0.077 | 0.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| C4 trained OFF, tested ON | 5.908 ± 12.176 | 0.074 ± 0.050 | 0.000 ± 0.000 | 0.225 ± 0.195 | 0.000 ± 0.000 | 0.998 ± 0.001 | 1.695 ± 2.753 | 0.000 ± 0.000 |
| B without forced revisions | BLOCKED/PENDING | | | | | | | |

**A: removing the mask (A2 - A1)** (paired by seed): cumulative_reward +2.333 ± 17.094; learning_gain +0.008 ± 0.080; prereq_violation_rate +0.000 ± 0.000; frustration_rate -0.003 ± 0.387; revision_frequency +0.000 ± 0.000

**C: removing forgetting, retrained agent (C2 - C1)** (paired by seed): cumulative_reward -1.138 ± 14.784; learning_gain -0.009 ± 0.050; prereq_violation_rate +0.000 ± 0.000; frustration_rate -0.033 ± 0.091; revision_frequency +0.000 ± 0.000

## Training-time effect of masking (episode logs, stochastic policy, mean over seeds)

| Window (env steps) | violation rate masked | violation rate no mask | train reward masked | train reward no mask |
|---|---|---|---|---|
| 0-10,000 | 0.000 | 0.641 | 16.29 | -24.66 |
| 10,000-25,000 | 0.000 | 0.308 | 19.56 | 0.14 |
| 25,000-50,200 | 0.000 | 0.126 | 21.27 | 12.29 |

Note: steps_to_mastery is 60 and mastery_reach_rate 0 in every condition (no policy reaches mean true mastery 0.8 in 60 steps).
Retention ratio = final true mastery / peak true mastery summed over topics (1.0 = nothing lost); forgetting events = topics forgotten during the episode.

## Experiment B

Experiment B is BLOCKED/PENDING: the repository contains no Progress Monitor and no forced-revision mechanism.
Revision exists only as ordinary activity 3 chosen by the policy; `info["alerts"]` (stagnation / forgetting-risk / frustration)
and `interface.ProgressMessage` are passive reporting structures that never change the action.
Member 5 must provide (see docs/m4/PROGRESS_MONITOR_HANDOFF.md):
  1. a monitor object with  override(obs, info, proposed_action) -> action  that may REPLACE the agent's action with a Revision
     (activity 3) on a topic, using only observable quantities (estimated mastery, retention estimate, alerts) - never info["hidden"];
  2. an on/off switch (e.g. MainLearningEnv(progress_monitor=...) or a policy wrapper) so the identical agent can be evaluated with
     forced revisions enabled and disabled;
  3. a log of how many revisions were forced per episode (for the 'revision frequency' metric).
Once this exists, add its factory to `PROGRESS_MONITOR_FACTORY` below and re-run: the evaluation code path is ready.
