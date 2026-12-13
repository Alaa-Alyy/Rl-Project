# Member 4 - MaskablePPO, comparison, ablations, robustness

Code: `src/agents/ppo/{agent,policy,envs}.py`; scripts `experiments/{train_ppo,compare_dqn_ppo,run_ablations,robustness_study,tune_ppo}.py` (+ `m4_common.py`); tests `tests/m4/`.
Results: `results/m4/{checkpoints,logs,comparison,ablations,robustness,hyperparameters}` (Member 3's `results/m3` is only read).

## Run (single CPU; every long script is resumable with `--time-budget SECONDS`, just re-run it)
```bash
pip install -r requirements.txt
python -m experiments.train_ppo --steps 200000 --seeds 0 1 2 3 4            # main runs (~4.5 min each)
python -m experiments.compare_dqn_ppo                                       # DQN (M3 checkpoints) vs PPO, test students
python -m experiments.run_ablations --steps 50000 --seeds 0 1 2             # A mask, C forgetting (B blocked)
python -m experiments.robustness_study --part hacking                       # reward hacking diagnostics
python -m experiments.robustness_study --part sparse --steps 50000 --seeds 0 1 2
python -m experiments.robustness_study --part bkt --seeds 0 1 2             # needs the 200k PPO runs
python -m experiments.tune_ppo --steps 30000 --seeds 0 1                    # validation-set sweep
python -m pytest tests/m1 tests/m2 tests/m3 tests/m4
```
Interface: `PPOPolicy(model).predict(obs, mask) -> int` (same as Member 2's baselines and Member 3's `DQNPolicy`).

## Documents
`PPO_METHODOLOGY.md` (report Section 1) - `COMPARISON_REPORT.md`, `ABLATION_REPORT.md`, `ROBUSTNESS_REPORT.md`, `hyperparameters.md` (report Section 2) - `PROGRESS_MONITOR_HANDOFF.md` (what Member 5 must supply).

## Known limitations / open items
* Budgets are reduced for ablations (50k steps, 3 seeds), sparse reward (50k, 3 seeds), BKT sweep (3 seeds, 100 students) and tuning (30k, 2 seeds): treat as pilots.
* DQN has no intermediate-budget evaluation (not saved by Member 3, ~35 min/seed to retrain).
* PPO "200k" runs stop at 200,704 steps (updates every 1024 steps). Resumed runs restore weights and optimiser but not the RNG stream.
* Ablation B is blocked on Member 5. `mastery_reach_rate` is 0 and `steps_to_mastery` is 60 for all policies.
---
# Member 6 - Explainable AI (XAI) and Interactive Dashboard

## Implementation

Member 6 adds explainability to the multi-agent personalized learning system.

Implemented components:
- `src/xai/explanation_agent.py`: combines explanation methods.
- `src/xai/q_head_explainer.py`: decomposes DQN Q-values into mastery gain, challenge fit, and time cost.
- `src/xai/shap_explainer.py`: identifies influential state features using SHAP.
- `src/xai/counterfactual_explainer.py`: generates alternative scenarios that may change the selected action.
- `src/multiagent/pipeline.py`: records explanation evidence in the episode trace.
- `app/streamlit_app.py`: interactive DQN/PPO dashboard.
- `tests/m6/`: automated Member 6 tests.
- `scripts/run_member6.py`: reproducibility and dashboard launch script.

## Installation

Run `pip install -r requirements.txt`.

## Reproduce Member 6 checks

Run:

`python scripts/run_member6.py`

To run the tests and launch the dashboard:

`python scripts/run_member6.py --dashboard --port 8501`

Open `http://localhost:8501`.

The script checks dependencies and runs Member 6 tests. It does not retrain model checkpoints.

## Dashboard features

1. Select DQN or PPO and a checkpoint.
2. Select a simulated student profile and seed.
3. Run a learning episode.
4. Inspect recommendations and executed actions.
5. Inspect DQN Q-head contributions.
6. Inspect SHAP feature attributions when supported.
7. Inspect counterfactual and feature-ablation explanations when supported.
8. View mastery over the episode.

## Explanation limitations

- DQN-specific explanations depend on the DQN model interface.
- PPO does not expose the DQN Q-head values used by these explainers.
- Counterfactual and deletion methods evaluate model behavior under perturbed inputs; they do not establish causal relationships.
- An unchanged action after deletion does not prove that the removed features are irrelevant.

## Validation status

- Member 6 automated tests: 12 passed in the development environment.
- DQN dashboard: manually tested.
- PPO dashboard: manually tested.
- Student clarity survey (15-20 participants): pending data collection.
