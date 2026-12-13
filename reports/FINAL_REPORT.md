# Personalized Learning Path Recommendation — Final Consolidated Report

## 1. Problem Statement & Motivation
Fixed lesson sequences treat every learner identically, wasting time on mastered topics and causing frustration on topics whose prerequisites are not yet met. This project models adaptive tutoring as a sequential decision-making problem using Reinforcement Learning (RL), Multi-Agent Systems (MAS), and Explainable AI (XAI) so that each student receives a personalized sequence of `(topic, activity)` recommendations.

## 2. Project Objectives & Expected Outcomes
- **Adaptive Curriculum Navigation:** Respect prerequisite dependencies across a 20-topic mathematics curriculum (`MainLearningEnv`, 80 discrete actions) and a 5-topic tabular sanity-check environment (`StudentEnv`, 243 states, 15 actions).
- **Measurable Success Criteria:** Maximize cumulative reward and normalized learning gain while keeping prerequisite violation rate at `0.0%` and minimizing student frustration.
- **Baselines & Reference:** Compare learned RL agents against four baselines (`FixedPathPolicy`, `RandomValidPolicy`, `GreedyWeakestPolicy`, `RuleBasedPolicy`) and an exact Dynamic Programming (`value_iteration`) reference in the tabular setting.

## 3. Environment & MDP Formulation
- **Main Environment (`src/environment/gymnasium_env.py`):** 20 ASSISTments skills calibrated with Bayesian Knowledge Tracing (BKT) and Item Response Theory (IRT), 63-dimensional observation vector (estimated mastery, recency, response signals), and 80 actions (20 topics × 4 activities: Lesson, Easy Practice, Hard Practice, Revision).
- **Student Profiles (`src/environment/profiles.py`):** `fast`, `slow`, `forgetful`, `careless`, and `average`.
- **Tabular Environment (`src/environment/tabular_env.py`):** 5 topics × 3 mastery levels (243 states), 15 actions, with exact `(P, R)` transition/reward export via `get_model()`.

## 4. Multi-Agent System Architecture (`src/multiagent/`)
The tutoring pipeline (`src/multiagent/pipeline.py`) coordinates specialized agents over a shared `Blackboard`:
1. **Student Simulator (`MainLearningEnv`):** Simulates stochastic student responses, learning, and forgetting.
2. **Assessment Agent:** Updates per-topic mastery estimates from observed answers and response times.
3. **Curriculum Agent:** Enforces prerequisite DAG constraints and provides the valid `action_mask`.
4. **Recommendation Agent:** Selects the next `(topic, activity)` using Masked Double DQN or MaskablePPO.
5. **Progress Monitor Agent (`progress_monitor.py`):** Detects stalling, repeated failure, or forgetting and overrides the recommendation with a targeted revision when needed.
6. **Explanation Agent (`src/xai/explanation_agent.py`):** Synthesizes human-readable explanations for every executed decision.

## 5. Reinforcement Learning Algorithms & Comparison
- **RL Algorithm #1 — Masked Double DQN (`src/agents/dqn/`):** Decomposed multi-head Q-network with target network soft updates (`tau=0.005`), n-step returns (`n=3`), and action-masking so invalid prerequisites receive `-inf` Q-values.
- **RL Algorithm #2 — MaskablePPO (`src/agents/ppo/`):** On-policy actor-critic with clipped surrogate objective and invalid action masking (`sb3_contrib.MaskablePPO`).
- **Comparative Results (200 test students, 5 seeds, from `comparison_report.md`):**
  - **Double DQN (greedy):** Reward `24.20 ± 2.65`, Learning Gain `0.155 ± 0.011`, Prerequisite Violations `0.000`.
  - **MaskablePPO (deterministic):** Reward `21.23 ± 4.38`, Learning Gain `0.140 ± 0.017`, Prerequisite Violations `0.000`.
  - **MaskablePPO (stochastic):** Reward `27.53 ± 2.87`, Learning Gain `0.171 ± 0.015`, Prerequisite Violations `0.000`.
  - **Baselines:** Rule-Based (`26.65`), Random Valid (`21.32`), Greedy Weakest (`13.67`), Fixed Path (`3.39`).

## 6. Explainable AI (XAI) Methods (`src/xai/`)
1. **Q-Head Reward Decomposition (`q_head_explainer.py`):** Decomposes DQN Q-values into per-reward-head contributions.
2. **SHAP Feature Attribution (`shap_explainer.py`):** Computes feature-level SHAP values explaining why the chosen action was preferred.
3. **Counterfactual & Deletion Analysis (`counterfactual_explainer.py`):** Identifies minimal feature perturbations that change the recommended action and verifies feature importance via deletion tests.
4. **Natural-Language Explanation Agent (`explanation_agent.py`):** Translates state features, monitor overrides, and Q-values into clear tutor justifications.

## 7. Tabular Sanity Check (`src/environment/tabular_env.py`, `src/algorithms/`)
As a validation sanity check (not counted as one of the two Deep RL techniques), a 5-topic, 243-state, 15-action `StudentEnv` exports exact `(P, R)` transition and reward tensors via `get_model()` to verify that model-free tabular Q-learning (`tabular_q_learning.py`) converges toward the exact Dynamic Programming `value_iteration` reference (`dynamic_programming.py`).

## 8. Interactive GUI & Reproducibility
- **Web GUI (`gui/`):** Launch with `python -m gui` (`http://localhost:8000`) for an offline-capable FastAPI + SPA dashboard with 5 screens: Home, Live Tutor (20-topic SVG skill map, playback, monitor alerts), Why this choice? (Q-head decomposition, SHAP, Counterfactuals), Compare (side-by-side policies), and Results (saved 200-student benchmarks & figures).
- **Tests:** Run `python -m pytest tests/m1 tests/m2 tests/m3 tests/m5 tests/m6 tests/gui --confcutdir=tests` and `python -m pytest test_ppo.py`.
