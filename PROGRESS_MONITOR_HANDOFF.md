# Handoff to Member 5: Progress Monitor forced revisions (Ablation B)

Status: **DONE**.

`src/multiagent/progress_monitor.py` provides `ProgressMonitorAdapter` with the requested `override(obs, info, proposed_action) -> action` interface, an `update(reward, info)` transition hook, default-off behavior, and a per-episode forced-revision counter. It only uses estimated mastery, action mask, and visible transition fields; `info["hidden"]` is filtered out before monitor updates. A forced revision must be valid in the current action mask.

## Integration note

The handoff originally referred to `experiments/run_ablations.py` and a `PROGRESS_MONITOR_FACTORY` plug-in point. The checked-out script is the repository-root `run_ablations.py`; it now sets `PROGRESS_MONITOR_FACTORY = ProgressMonitorAdapter` and exposes `--monitor-only`. The B-only path constructs the adapter, calls `override` before each action, calls `update` after each transition, and records the forced count. The existing A/C ablation path still depends on the absent `src.agents.ppo` package; this did not block B, which uses root-level `policy.PPOPolicy` and `sb3_contrib.MaskablePPO`.

Two final mixed PPO checkpoints were available (seeds 0 and 1), rather than five. Both were evaluated on the same 200 students (seeds 30000–30199) with monitor off and on. Values are mean ± 95% CI over evaluation episodes:

| PPO seed | Monitor | Learning gain | Reward | Frustration | Retention | Forgetting events | Forced revisions / episode |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | Off | 0.1507 ± 0.0112 | 23.8915 ± 2.8698 | 0.3364 ± 0.0297 | 0.9948 ± 0.0010 | 3.370 ± 0.401 | 0.000 ± 0.000 |
| 0 | On | 0.1508 ± 0.0112 | 23.9091 ± 2.8735 | 0.3364 ± 0.0297 | 0.9948 ± 0.0010 | 3.375 ± 0.401 | 0.020 ± 0.019 |
| 1 | Off | 0.1450 ± 0.0116 | 21.7311 ± 3.1176 | 0.3684 ± 0.0387 | 0.9916 ± 0.0014 | 5.190 ± 0.684 | 0.000 ± 0.000 |
| 1 | On | 0.1455 ± 0.0116 | 21.8547 ± 3.1048 | 0.3680 ± 0.0387 | 0.9915 ± 0.0014 | 5.245 ± 0.682 | 0.365 ± 0.084 |

The selected conservative monitor settings are a 0.01 practised-topic gain threshold, 10 stagnation steps, a 0.15 forgetting threshold, and a 10-step cooldown. On these paired PPO runs, learning gain and reward were essentially unchanged; monitor-on forced-revision means were 0.020 and 0.365 per episode for seeds 0 and 1, respectively. These results do not establish an improvement in retention. Full episode and summary data are in `results/m5/monitor_ablation_episodes.csv` and `results/m5/monitor_ablation_summary.csv`; the population-wide comparison is in [docs/m5/population_results.md](docs/m5/population_results.md).
