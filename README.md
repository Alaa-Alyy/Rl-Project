# Adaptive Learning Path Recommendation System

A reinforcement-learning-based, multi-agent system that recommends what a
student should study next. A simulated student model (Bayesian Knowledge
Tracing + IRT) provides noisy, partial observations of a learner's mastery
across 20 topics; a pipeline of cooperating agents turns those observations
into a personalised, explainable lesson/quiz recommendation at every step.

## Architecture

```
StudentEnv (simulator)
      |
      v
Assessment Agent      -> estimates mastery per topic, flags knowledge gaps
      |
      v
Curriculum Agent      -> resolves prerequisites, builds the valid-action mask
      |
      v
Recommendation Agent  -> RL policy (Double DQN or MaskablePPO) picks the action
      |
      v
Progress Monitor      -> tracks learning gain / frustration / mastery over time
      |
      v
Explanation Agent     -> reward decomposition, SHAP, counterfactuals
```

The environment is a partially observable MDP: the policy only ever sees a
63-dim belief-state observation (never the student's true hidden mastery),
so evaluation metrics that need ground truth are computed separately, from
`info["hidden"]`, and never fed back into the policy.

Every trained or baseline policy shares one interface, so any of them can be
dropped into the evaluation framework, the dashboard, or the pipeline:

```python
action = policy.predict(obs, mask)   # int, respects the action mask
policy.reset()                       # clears any episode-local state
```

## Repository structure

```
src/
  environment/     student simulator, BKT/IRT tracer, curriculum, Gymnasium env
  evaluation/      baseline policies + the 5-metric evaluation framework
  algorithms/      tabular Q-learning and value iteration (DP sanity check)
  agents/dqn/      Double DQN agent, network, replay buffer, policy adapter
  multiagent/      blackboard, pipeline wiring, progress monitor
  xai/             reward decomposition, SHAP, counterfactual explainers

tests/
  m1/ m2/ m3/ m5/ m6/   pytest suites per area (environment, evaluation,
                        DQN, multi-agent/progress monitor, XAI)

app/        streamlit_app.py — interactive DQN/PPO dashboard
demo/       standalone usage examples for the environment
docs/       per-area design notes and MDP specification
reports/    Word/PDF/notebook deliverables (environment report, evaluation report)
scripts/    run_member6.py — dependency check + test + dashboard launcher
experiments/  training/evaluation scripts for the DQN side (train_dqn.py, etc.)
configs/    environment configuration notes
results/    saved metrics, logs and checkpoints (DQN side)
```

PPO's own code, experiment scripts and results currently live at the
**repository root** instead of `src/agents/ppo/`, `experiments/` and
`results/m4/` (see Known issues below) — `agent.py`, `policy.py`, `envs.py`,
`train_ppo.py`, `tune_ppo.py`, `compare_dqn_ppo.py`, `run_ablations.py`,
`robustness_study.py`, `m4_common.py` and their `ppo_*` / `state_*` /
`config_*` output files.

## Setup

```bash
pip install -r requirements.txt
```

## Running things

```bash
# full test suite (all areas)
python -m pytest tests/m1 tests/m2 tests/m3 tests/m5 tests/m6

# PPO-side tests (documented as tests/m4, but that folder does not exist yet —
# the PPO tests currently run from test_ppo.py at the repo root)
python -m pytest test_ppo.py

# train / evaluate DQN
python -m experiments.train_dqn

# train / evaluate PPO (run from the repo root)
python train_ppo.py --steps 200000 --seeds 0 1 2 3 4
python compare_dqn_ppo.py
python run_ablations.py --steps 50000 --seeds 0 1 2

# interactive dashboard (DQN + PPO, explanations)
python scripts/run_member6.py --dashboard --port 8501
# then open http://localhost:8501
```

## Reports

- `docs/`, `reports/Environment_Report_M1.docx`, `reports/MDP_Specification_M1.pdf` — environment & MDP design
- `reports/Baselines_Evaluation_Report_M2.docx` — baselines, evaluation framework, tabular Q-learning vs DP
- `PPO_METHODOLOGY.md`, `comparison_report.md`, `ablation_report.md`, `ROBUSTNESS_REPORT.md`, `hyperparameters.md` — PPO methodology, DQN-vs-PPO comparison, ablations, robustness, tuning
- `PROGRESS_MONITOR_HANDOFF.md` — progress monitor interface

## Known issues

- PPO's code, experiment scripts and result files sit at the repository root
  instead of the documented `src/agents/ppo/`, `experiments/` and
  `results/m4/` locations.
- `tests/m4/` does not exist; the PPO tests live in `test_ppo.py` at the root.
- There is no single consolidated implementation report; the written
  deliverables are split across the files listed above.
- A few report files exist twice under different casing (e.g.
  `ABLATION_REPORT.md` / `ablation_report.md`) with identical content.
