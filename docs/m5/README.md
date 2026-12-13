# Member 5: Multi-Agent Pipeline

Run commands from the repository root.

## Files and responsibilities

- `src/multiagent/blackboard.py` implements the six-kind typed message contract, per-step messages, episode trace, and JSON/CSV saving.
- `src/multiagent/config.py` contains the progress-monitor thresholds.
- `src/multiagent/progress_monitor.py` packages the reward returned by the environment, detects stagnation and forgetting from estimated mastery, and may replace a recommendation with a valid revision.
- `src/multiagent/pipeline.py` runs one complete environment/policy episode, records the message trace, and provides a placeholder explanation hook for Member 6.
- `src/multiagent/population/run_population.py` evaluates available DQN/PPO checkpoints and Member 2's four baselines across five test populations. It writes raw episode rows and summary mean/95% CI CSVs under `results/m5/`, plus per-profile bar charts and a generalization heatmap under `results/m5/plots/`.
- `src/multiagent/population/cold_start.py` compares the default knowledge-tracer prior with a zero initial belief and writes `docs/m5/cold_start.md`.
- `src/multiagent/progress_monitor.py` also provides `ProgressMonitorAdapter` for the Member 4 PPO monitor ablation.
- `tests/m5/` contains the focused blackboard, progress-monitor, and pipeline tests.

## Run and test

Run the Member 5 tests:

```powershell
python -m pytest --confcutdir=tests/m5 tests/m5 -q
```

The repository root `conftest.py` currently skips test collection when `sb3-contrib` is missing, so `--confcutdir=tests/m5` lets the tests that do not need PPO run independently.

Run the population study (10 students per profile and each of the five fixed test-seed groups by default):

```powershell
python -m src.multiagent.population.run_population
```

Choose a smaller run, a different checkpoint folder, or an ablation output location:

```powershell
python -m src.multiagent.population.run_population --students 20 --test-seeds 0 1 2 3 4
python -m src.multiagent.population.run_population --students 10 --without-monitor --output-dir results/m5/without_monitor
```

The test seeds are derived from `TEST_SEED_BASE` and each seed-group number. By default the runner searches the repository root for PPO checkpoints; `--ppo-dir` can override that location. It only accepts final `.zip` names matching `ppo_{mixed|fast|slow|forgetful|careless}_seedN_..._final.zip`, avoiding hyperparameter and ablation runs. This checkout has five mixed DQN training seeds, per-profile DQN seed-zero checkpoints, and two mixed PPO final checkpoints (seeds 0 and 1); there are no per-profile PPO checkpoints. The runner prints the DQN and PPO checkpoints it found.

The population report and plots are linked in [population_results.md](./population_results.md). The saved full-size study uses 10 students in each of five fixed test-seed groups. The validation-only threshold sweep and selected monitor configuration are in [monitor_tuning.md](./monitor_tuning.md).

Run Ablation B on the two final mixed PPO checkpoints and 200 paired test students:

```powershell
python run_ablations.py --monitor-only --episodes 200
```

It saves paired episode and summary CSVs under `results/m5/`. The monitor adapter defaults off; the ablation explicitly enables it for the on condition.

Run the paired cold-start study using the default mixed DQN seed-zero checkpoint:

```powershell
python -m src.multiagent.population.cold_start
```

The command defaults to 200 paired test students, the first 10 steps for early performance, and a 95% CI report at `docs/m5/cold_start.md`. Change those values or the checkpoint with:

```powershell
python -m src.multiagent.population.cold_start --students 200 --seed-base 30000 --early-steps 10
```

## Interface and behavior notes

The environment remains responsible for reward calculation. `ProgressMonitor.update` receives the scalar reward returned by `env.step` and forwards it together with the environment's reward components; it does not recreate the reward formula or read `info["hidden"]`. Stagnation uses the estimated mastery change for the topic practised on that transition, falling back to the largest topic change when the topic is unknown. The defaults are a 0.01 topic-gain threshold for 10 steps, a 0.15 forgetting threshold, and a 10-step forced-revision cooldown; a forced revision resets the stagnation streak. Its learning and forgetting checks use estimated mastery. A detected alert can force a revision only on a subsequent decision, after the alert-producing transition has occurred. The monitor uses the current observation and action mask, and leaves the proposed action unchanged if no relevant revision is valid. Pass `use_monitor=False` to `run_episode` or `--without-monitor` to run the ablation.

The pipeline uses `env.blackboard(...)` for the environment's existing assessment/curriculum snapshot. That snapshot wraps the environment's knowledge tracer, prerequisite graph, and action mask; there are no separate Member 1 Curriculum Agent or Member 2 Assessment Agent modules in this checkout. `run_episode` accepts any object implementing `predict(obs, mask) -> action`. Q-values are optional: DQN values are recorded when available, while policies without Q-values record `null`. The explanation stage currently returns placeholder text. Member 6 can inject an `explanation_agent(action_description, alerts)` callable into `run_episode`.

The population script uses Member 2's metric definitions and `confidence_interval_95`. The CI is calculated across evaluation episodes in the corresponding CSV group. Mixed DQN includes five training checkpoints; the per-profile DQN checkpoints available here have only training seed zero. Summary rows retain their `training_seeds` field so a one-seed profile result is not described as a multi-seed training result. The two available PPO checkpoints are mixed-trained (seeds 0 and 1); PPO loading uses the project's root-level `PPOPolicy` adapter and requires `sb3-contrib`.

## Cold-start result currently recorded

The checked-in report was generated from 200 paired mixed-population students using the mixed DQN seed-zero checkpoint. The default tracer prior (0.55) had early normalized learning gain `0.035 +/- 0.005`; the all-zero belief had `0.030 +/- 0.004`. Full-episode normalized learning gain was `0.155 +/- 0.015` and `0.130 +/- 0.010`, respectively. This is a single trained DQN checkpoint evaluated over many student seeds, not a five-training-seed agent result. See [cold_start.md](./cold_start.md) for all metrics and the limitation that zero belief is out-of-distribution for this checkpoint.

## Multi-Agent Pipeline — chapter draft

The personalized learning-path system is modeled as a sequence of cooperating agents around one Gymnasium learning environment. Each simulated learner has an estimated mastery value for each of twenty topics. Topics form a prerequisite graph, and each topic has four possible activities: a lesson, easy practice, hard practice, or revision. The environment returns an observation and a valid-action mask. The mask prevents a recommendation from selecting a topic before its prerequisites are ready.

The first stage is the Student Environment. It receives the action selected for the learner and simulates the activity. It updates its hidden student state and returns an observation, reward, termination flags, and an information dictionary. The policy never receives hidden mastery or the hidden assessment. Those values are reserved for evaluation. In the message trace, the environment sends an `answer` message to the Assessment Agent, containing the visible outcome and current step.

The Assessment Agent represents the environment's existing knowledge tracer rather than a second estimator. It reads estimated mastery, recent accuracy, and attempts from the observation information. It can also use the existing environment blackboard snapshot to identify knowledge gaps that block downstream topics. Its `knowledge_state` message provides those estimates to the Curriculum Agent. Keeping this stage as a wrapper avoids duplicating Member 1's BKT/IRT logic.

The Curriculum Agent represents the existing curriculum and action-mask logic. It reads the prerequisite graph and current mastery estimates, then passes the valid-action mask and candidate topics to the Recommendation Agent. This preserves a single source of truth for prerequisite rules. The same mask is also checked after policy selection and again after any progress-monitor override, so a failed mask check is reported instead of silently permitting an invalid action.

The Recommendation Agent can be a DQN policy, a MaskablePPO policy, or any baseline implementing `predict(observation, mask)`. DQN supplies total Q-values and its decomposed heads; policies that do not expose Q-values still work and send a null Q-value field. The recommendation message records the proposed action and the mask used for that decision.

The Progress Monitor receives the environment's returned reward and estimated mastery change. The reward is computed by the environment from the hidden mini-assessment, and the Progress Monitor receives and forwards it (plus reward components), so the formula isn't duplicated. A configurable run of small gains on the practised topic creates a stagnation alert; when the topic is unknown, the largest per-topic change is used. A topic drop greater than the configured forgetting threshold creates a forgetting alert. When enabled, the monitor can replace a recommendation with a revision action for the weakest or forgotten topic, but only if that revision is valid in the current mask. If no suitable revision is valid, it keeps the original recommendation. After a forced revision, the monitor clears the stagnation streak and waits for the configured cooldown before forcing another. Because the alert is only known after the transition is observed, a forced revision can affect the next decision, not the action that already produced the alert. Turning off forced revision supports a same-policy ablation.

Finally, the Explanation Agent receives the action description and active alerts. Its current implementation is a placeholder hook that emits dummy text; Member 6 can connect the real explanation module without changing the environment or policy interface. Each episode writes the six messages in a shared trace, with their `step` numbers in their payloads. The trace can be saved as JSON or CSV for analysis.

Population evaluation runs fixed test-seed groups over fast, slow, forgetful, careless, and mixed student populations. It reports normalized learning gain, steps to 80% mean true mastery, cumulative reward, prerequisite-violation rate, and frustration rate with mean and 95% confidence intervals. The runner compares available mixed and per-profile DQN checkpoints, the two mixed PPO final checkpoints, and Member 2's four baselines. Cross-profile results show how a policy trained on mixed students or one profile performs on the other profiles. Per-profile checkpoints currently represent one training seed each and are labeled as such. See [population_results.md](./population_results.md) for the computed tables, monitor-on/off comparison, and plots. The validation-only monitor sweep is recorded in [monitor_tuning.md](./monitor_tuning.md). The cold-start experiment separately tests whether starting the belief state at the calibrated population prior helps a new learner during the first ten decisions and over the full episode. Its paired runs hold the hidden student and trained policy fixed, changing only the tracer's initial belief.
