![Adaptive Learning Path. Estimate mastery, choose an activity, and measure learning.](docs/media/learning-path.svg)

[Run locally](#quick-start) · [Environments](#environments-and-architecture) · [Validation](#validation-and-results) · [Team plan](#phases-and-team-plan)

## How it works

A fixed sequence gives every student the same lesson. This tutor uses evidence from answers,
prerequisites, and forgetting to decide what each student should study next.

| What the tutor tracks | What the tutor decides |
| --- | --- |
| **Mastery.** Estimate knowledge across the curriculum as responses come in. | **Next activity.** Choose a lesson, easy practice, hard practice, or revision. |
| **Retention.** Simulate forgetting and track how recently skills were practised. | **Valid topics.** Keep recommendations within the set unlocked by prerequisites. |

**Available now:** the simulated student, curriculum, action masks, reward, and validation tools, a masked Double DQN and a MaskablePPO recommendation agent, multi-agent coordination (assessment, curriculum, progress monitor), and XAI (reward decomposition, SHAP, counterfactuals) over an interactive dashboard.

## Environments and architecture

```mermaid
flowchart LR
    SIM["Student environment<br/>BKT / IRT simulator"] -->|Answer and time| KT["Assessment<br/>Mastery estimate"]
    KT --> CUR["Curriculum<br/>Prerequisite mask"]
    CUR --> REC["Recommendation<br/>Double DQN / MaskablePPO"]
    REC -->|Topic and activity| SIM
    SIM -->|Reward and progress signals| MON["Progress monitor"]
    REC -->|Action and model evidence| XAI["Explanation"]
    MON -->|Alerts and revision requests| REC

    classDef environment fill:#eee5fa,stroke:#79529e,color:#322040;
    classDef planning fill:#f9ddea,stroke:#b53a68,color:#40192a;
    classDef feedback fill:#ebe7fa,stroke:#7161a8,color:#30234f;
    class SIM,KT,CUR environment;
    class REC planning;
    class MON,XAI feedback;
```

This is the implemented team pipeline, wired end to end in [`src/multiagent/pipeline.py`](src/multiagent/pipeline.py). The environment exposes mastery estimates, action masks, decomposed reward, and a typed Blackboard snapshot for integration; see the [interface contract](docs/m1/INTERFACE_CONTRACT.md). Every recommendation agent, trained or baseline, shares one interface so it can be dropped into the pipeline, the evaluation framework, or the dashboard:

```python
action = policy.predict(obs, mask)   # int, respects the action mask
policy.reset()                       # clears any episode-local state
```

| Environment | State or observation | Actions | Role |
| --- | --- | --- | --- |
| `MainLearningEnv` | 63 observation features by default across 20 topics | 80 topic–activity pairs: lesson, easy practice, hard practice, revision | Main environment for masked Double DQN and MaskablePPO |
| `StudentEnv` | 243 tabular states across 5 topics | 15 topic–difficulty pairs | Tabular Q-learning sanity check, with exact `get_model()` export for a DP reference |

<details>
<summary>See the five-topic prerequisite graph</summary>

![Five-topic prerequisite graph with arrows from prerequisites to dependent skills](results/m1/figures/fig_prerequisite_dag_5.png)

[View the full 20-topic graph](results/m1/figures/fig_prerequisite_dag_20.png).

</details>

## Quick start

From the repository root, using Python 3.10 or later:

```bash
python -m pip install -r requirements.txt
python -m demo.m1_usage_example
python -m demo.m1_team_integration_example
python -m pytest tests/m1 tests/m2 tests/m3 tests/m5 tests/m6 -q
```

Use the mask returned at reset and after every step. Only valid actions should enter the recommendation policy.

```python
import numpy as np
from src.environment import MainLearningEnv

env = MainLearningEnv(profile="fast")
obs, info = env.reset(seed=42)
action = int(np.flatnonzero(info["action_mask"])[0])
obs, reward, terminated, truncated, info = env.step(action)
```

The environment runs with the fitted ASSISTments parameters. The [original raw CSV](data/m1/raw/as.csv) is also included for refitting:

```bash
python -m src.environment.calibration.calibrate_assistments --data data/m1/raw/as.csv
```

To train or evaluate the recommendation agents and explore the dashboard:

```bash
python -m experiments.train_dqn                               # Double DQN
python train_ppo.py --steps 200000 --seeds 0 1 2 3 4          # MaskablePPO (repo root, see Known issues)
python compare_dqn_ppo.py                                     # DQN vs PPO on the same 200 test students
python scripts/run_member6.py --dashboard --port 8501         # interactive dashboard, then open http://localhost:8501
```

## Validation and results

![Simulated student learning curves across the four profiles](results/m1/figures/fig_learning_curves.png)

| Check | Recorded result |
| --- | --- |
| Repository test suite (`tests/m1,m2,m3,m5,m6`) | **139 passed** |
| Exact transition model | Tabular `step()` is checked against the exported `P` and `R` tensors |
| Hidden reward diagnostic | Heuristic tutor mean return **24.818** vs. random-valid **19.232** on 200 paired test seeds |
| Knowledge Tracer | Endpoint **MAE 0.105**, correlation **0.697** on the independent simulated test set |
| Double DQN vs MaskablePPO, 200 test students, 5 seeds | reward 24.20 ± 2.65 vs 21.23 ± 4.38 (Welch p = 0.153 — intervals overlap, no agent is clearly better on reward) |

These are environment diagnostics on simulated students, plus the trained-agent comparison. See the [validation summary](results/m1/validation_summary.json), [test record](results/m1/test_suite_latest.txt), and [DQN-vs-PPO comparison report](comparison_report.md) for the full metrics, ablations, and caveats.

## Phases and team plan

| Phase | Scope |
| --- | --- |
| **Phase 1 · Design** | Define the learning problem, simulator, RL formulation, agent roles, and evaluation criteria. |
| **Phase 2 · Prototype** | Integrate a functional prototype and assemble the source code, implementation report, experimental evidence, and demonstration. |
| **Phase 3 · Final system** | Complete the integrated implementation, comparative experiments, XAI evaluation, and final report. |

| Owner | Contribution |
| --- | --- |
| **M1** | Environment, curriculum, ASSISTments calibration, reward and masks |
| **M2** | Assessment integration, baselines, evaluation and tabular sanity check |
| **M3** | Masked Double DQN and Q-value evidence for explanations |
| **M4** | MaskablePPO, comparative evaluation and ablations |
| **M5** | Progress monitoring and multi-agent coordination |
| **M6** | Explainability, demo and final integration |

## Repository map

| Path | Contents |
| --- | --- |
| [`src/environment/`](src/environment/) | Simulators, curriculum, reward and integration interfaces |
| [`src/evaluation/`](src/evaluation/) · [`src/algorithms/`](src/algorithms/) | Baseline policies, the 5-metric evaluation framework, tabular Q-learning and value iteration |
| [`src/agents/dqn/`](src/agents/dqn/) | Double DQN agent, network, replay buffer and policy adapter |
| [`src/multiagent/`](src/multiagent/) | Blackboard, pipeline wiring, progress monitor |
| [`src/xai/`](src/xai/) | Reward decomposition, SHAP and counterfactual explainers |
| [`app/`](app/) | Streamlit dashboard (DQN/PPO, explanations) |
| [`configs/`](configs/) · [`data/m1/calibration/`](data/m1/calibration/) | Configuration guide and fitted parameters |
| [`demo/`](demo/) · [`tests/`](tests/) | Runnable examples and tests (`m1`, `m2`, `m3`, `m5`, `m6`) |
| [`experiments/`](experiments/) · [`results/`](results/) | Experiment scripts, saved metrics and figures |
| [`docs/`](docs/) · [`reports/`](reports/) | Contracts, traceability, [MDP specification](reports/MDP_Specification_M1.pdf), [environment report](reports/Environment_Report_M1.docx), [evaluation report](reports/Baselines_Evaluation_Report_M2.docx), [PPO methodology](PPO_METHODOLOGY.md), [ablations](ablation_report.md), [robustness study](ROBUSTNESS_REPORT.md) |

## Known issues

- PPO's own code (`agent.py`, `policy.py`, `envs.py`, `train_ppo.py`, ...), its experiment scripts and its result files currently live at the **repository root** instead of the documented `src/agents/ppo/`, `experiments/` and `results/m4/`. `test_ppo.py` imports `src.agents.ppo`, which does not exist, so it cannot currently be collected by pytest — only `tests/m1 m2 m3 m5 m6` run as-is.
- There is no single consolidated implementation report; the written deliverables are split across the files listed above.
- A few report files exist twice under different casing (e.g. `ABLATION_REPORT.md` / `ablation_report.md`) with identical content.
