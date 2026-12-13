# Personalized Learning Path Recommendation — Final Consolidated Report

## 1. Problem Statement & Motivation
Fixed lesson sequences treat every learner identically, wasting time on mastered topics and causing frustration on topics whose prerequisites are not yet met. This project models adaptive tutoring as a sequential decision-making problem using Reinforcement Learning (RL), Multi-Agent Systems (MAS), and Explainable AI (XAI) so that each student receives a personalized sequence of `(topic, activity)` recommendations.

## 2. Project Objectives & Expected Outcomes
- **Adaptive Curriculum Navigation:** Respect prerequisite dependencies across a 20-topic mathematics curriculum (`MainLearningEnv`, 80 discrete actions) and a 5-topic tabular sanity-check environment (`StudentEnv`, 243 states, 15 actions).
- **Measurable Success Criteria:** Maximize cumulative reward and normalized learning gain while keeping prerequisite violation rate at `0.0%` and minimizing student frustration.
- **Baselines & Reference:** Compare learned RL agents against four baselines (`FixedPathPolicy`, `RandomValidPolicy`, `GreedyWeakestPolicy`, `RuleBasedPolicy`) and an exact Dynamic Programming (`value_iteration`) reference in the tabular setting.

## 3. Environment & MDP Formulation
- **Main Environment (`src/environment/gymnasium_env.py`):** 20 ASSISTments skills calibrated with Bayesian Knowledge Tracing (BKT) and Item Response Theory (IRT), 63-dimensional observation vector (estimated mastery, recency, response signals), and 80 actions (20 topics × 4 activities: Lesson, Easy Practice, Hard Practice, Revision).
- **Student Profiles (`src/environment/profiles.py`):** Four training/evaluation profiles (`fast`, `slow`, `forgetful`, `careless`), plus `average` as a neutral reference profile.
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
- **Comparative Results (200 test students, 5 seeds, from [`comparison_report.md`](../results/m4/comparison/comparison_report.md)):**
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
- **Tests:** Run `python -m pytest tests -q` from the repository root (160 tests, including `tests/m4/test_ppo.py`).

## 9. Key Figures

| Figure | Caption |
| --- | --- |
| ![Learning curves by student profile](../results/m1/figures/fig_learning_curves.png) | Simulated learning trajectories across student profiles. |
| ![Mixed-profile DQN learning curve](../results/m3/plots/curves_mixed_lr0.0001_eps0.5_tau0.005_n3_demo300_b256.png) | Mixed-profile Double DQN training curve. |
| ![Learning-gain comparison](../results/m4/comparison/learning_gain_comparison.png) | Normalized learning gain across evaluated policies. |
| ![Sample efficiency](../results/m4/comparison/sample_efficiency.png) | PPO evaluation quality by training budget. |
| ![Five-seed stability](../results/m4/comparison/five_seed_stability.png) | Reward variability across five independent training seeds. |
| ![Ablation comparison](../results/m4/ablations/ablation_comparison.png) | Effects of action masking and forgetting ablations. |

## 10. Results Analysis and Interpretation

### DQN versus PPO

On the shared 200-student test population, deterministic Double DQN achieved mean cumulative reward **24.20 ± 2.65**, compared with **21.23 ± 4.38** for deterministic MaskablePPO. The Welch test gives **p = 0.153** and their 95% confidence intervals overlap, so the results do not establish a statistically significant winner. PPO's stochastic policy scored **27.53 ± 2.87**, showing that the choice to sample or act greedily materially changes PPO performance. PPO was less stable across seeds (a wider reward interval than DQN) and its measured reward continued increasing through the evaluated budget up to **200,000 steps**.

### Why the rule-based baseline scores higher

The Rule-Based baseline scores **26.65**, above either deterministic RL mean, because it encodes expert rules tailored to this simulator while RL must infer useful choices from reward feedback alone. RL nevertheless exceeds Fixed Path (**3.39**) and Greedy (**13.67**), adapts to student profiles, and provides learned-value explanations rather than relying only on a fixed sequence or a hand-coded heuristic.

### Mastery metrics and evaluation horizon

Across the 200 TEST students, mean initial true mastery is **0.505 (50.51%)** over 20 topics, versus the **0.8** target. A 60-step horizon provides only about **3 activities per topic**; as a result, every agent has `mastery_reach_rate = 0` and `steps_to_mastery = 60`, so these metrics do not discriminate among agents in this evaluation. Evaluating with a longer horizon is future work.

### Ablations and prerequisite safety

The ablation results compare action masking and forgetting conditions; prerequisite violations remain **0%** in the reported conditions.

## 11. Explainable AI on Actual Agent Decisions

The following examples were produced from 600 decisions across 10 episodes using the saved mixed seed-zero DQN and the first 32 observations in its Q-log as the SHAP background.

### Monitor-forced revision — episode 8, step 32

![SHAP attributions for the monitor-forced revision](../results/m6/fig_shap_example_2.png)

The Progress Monitor replaced the recommendation with action **47**, Revision on Multiplication Fractions. The executed action's Q-head contributions were mastery gain **+2.852365**, challenge fit **−0.150999**, and time cost **−0.195601**. The highest SHAP contributions were retention on Ordering Fractions (**+0.332594**), recent accuracy on Ordering Fractions (**+0.328304**), and estimated mastery on Addition and Subtraction Integers (**+0.275320**). The feature counterfactual says changing recent accuracy on Addition Whole Numbers from **0.545** to **0.500** changes the DQN's greedy action to **23**. Replacing five top SHAP features with background means changed the DQN greedy action from **58** to **37**; the corresponding Q-value changed from **2.566376** to **1.883549**. These counterfactual/deletion values describe the model's masked greedy recommendation, distinct from the monitor-forced executed action 47.

### First decision — episode 1, step 1

![SHAP attributions for the first decision](../results/m6/fig_shap_example_1.png)

The DQN executed action **2**, Hard practice on Addition Whole Numbers. The Q-head contributions were mastery gain **+1.747295**, challenge fit **−0.174853**, and time cost **−0.216101**. `session_step` was the largest SHAP feature (**0.000000** observed value, **+0.553535** SHAP); recent accuracy on Addition and Subtraction Integers contributed **−0.225619**. The counterfactual reports that changing `session_step` from **0.000** to **0.129** changes the greedy action to **0**. Ablating five features did not change the greedy action; its Q-value changed from **1.356342** to **1.547409**.

Across all decisions, a single-feature counterfactual was found in **600/600 (100.0%)** of the tested DQN decision states. Five-feature deletion changed the masked greedy action in **523/600 (87.2%)**. These percentages summarize how often the implemented search found an alternative and how often the specified perturbation changed the greedy recommendation; they are not measures of predictive accuracy or causal fidelity. The complete decision-level data and additional contrast are in [`xai_examples.md`](../results/m6/xai_examples.md), with structured data in [`xai_examples.json`](../results/m6/xai_examples.json).

**Limitations.** The Q-head, SHAP, and counterfactual/deletion explainers require DQN Q-values, so they explain DQN decisions only. PPO decisions are explained through Progress Monitor alerts and the Explanation Agent, not these Q-value methods. Counterfactual and deletion results are model behavior under feature perturbations, not causal effects; for monitor-forced actions, their action comparison is against the DQN's masked greedy recommendation rather than the forced action.
