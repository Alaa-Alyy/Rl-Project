<a id="top"></a>

<p align="center">
  <img src="assets/readme/header.svg" alt="Adaptive Learning Path multi-agent pipeline" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/Stable--Baselines3-2.9.2-4f8cff?style=for-the-badge&logo=stablebaselines3&logoColor=white" alt="Stable-Baselines3 2.9.2">
  <img src="https://img.shields.io/badge/sb3--contrib-2.9.2-4f8cff?style=for-the-badge&logo=stablebaselines3&logoColor=white" alt="sb3-contrib 2.9.2">
  <img src="https://img.shields.io/badge/Gymnasium-0.29.1%2B-f97316?style=for-the-badge&logo=gymnasium&logoColor=white" alt="Gymnasium 0.29.1+">
  <img src="https://img.shields.io/badge/SHAP-0.54.1%2B-22d3ee?style=for-the-badge&logoColor=white" alt="SHAP 0.54.1+">
  <img src="https://img.shields.io/badge/Streamlit-1.40%2B-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit 1.40+">
  <img src="https://img.shields.io/badge/pytest-139%20passed-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white" alt="pytest 139 passed">
  <img src="https://img.shields.io/badge/Mermaid-diagram-22d3ee?style=for-the-badge&logo=mermaid&logoColor=white" alt="Mermaid">
</p>

<div align="center">
  <strong>A fixed sequence gives every student the same lesson.</strong>
</div>
This tutor uses evidence from answers, prerequisites, and forgetting to decide what each student should study next.

| [01 How It Works](#how-it-works) | [02 Architecture](#environments-and-architecture) | [03 Quick Start](#quick-start) |
| --- | --- | --- |
| [04 Validation & Results](#validation-and-results) | [05 Team Plan](#phases-and-team-plan) | [06 Repository Map](#repository-map) |
| [07 Known Issues](#known-issues) | &nbsp; | &nbsp; |

<p align="right"><a href="#top">↑ Back to top</a></p>

<p align="center"><img src="assets/readme/section-01.svg" alt="Section 01: How it works" width="100%"></p>

## How it works

| What the tutor tracks | What the tutor decides |
| --- | --- |
| **Mastery.** Estimate knowledge across the curriculum as responses come in. | **Next activity.** Choose a lesson, easy practice, hard practice, or revision. |
| **Retention.** Simulate forgetting and track how recently skills were practised. | **Valid topics.** Keep recommendations within the set unlocked by prerequisites. |

**Available now:** the simulated student, curriculum, action masks, reward, and validation tools, a masked Double DQN and a MaskablePPO recommendation agent, multi-agent coordination (assessment, curriculum, progress monitor), and XAI (reward decomposition, SHAP, counterfactuals) over an interactive dashboard.

<p align="right"><a href="#top">↑ Back to top</a></p>

<p align="center"><img src="assets/readme/section-02.svg" alt="Section 02: Environments and architecture" width="100%"></p>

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

<p align="right"><a href="#top">↑ Back to top</a></p>

<p align="center"><img src="assets/readme/section-03.svg" alt="Section 03: Quick start" width="100%"></p>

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
python -m gui                                                 # Web GUI (FastAPI + offline SPA), open http://localhost:8000
python -m experiments.train_dqn                               # Double DQN
python experiments/m4/train_ppo.py --steps 200000 --seeds 0 1 2 3 4  # MaskablePPO
python experiments/m4/compare_dqn_ppo.py                      # DQN vs PPO on the same 200 test students
python scripts/run_member6.py --dashboard --port 8501         # Streamlit dashboard, then open http://localhost:8501
```

### Interactive Web GUI

Launch the local FastAPI + offline SPA dashboard in one command from the repository root:

```bash
python -m gui
```

Then open **http://localhost:8000** in your browser (opens automatically). It includes five screens:
1. **Home** — Closed-loop multi-agent overview and one-click simulation launch.
2. **Live Tutor** — Interactive 20-topic prerequisite skill map (SVG), playback controls (`Space` play/pause, `→` step, `R` reset), progress-monitor override alerts, and mastery/reward trajectories.
3. **Why this choice?** — DQN Q-head reward decomposition, top alternative actions, and on-demand SHAP + counterfactual explanations.
4. **Compare** — Side-by-side comparison of 2–4 policies (Double DQN, MaskablePPO, baselines) on the same student profile and seed.
5. **Results** — Saved 200-student benchmark metrics, ablation/robustness summaries, and figures from `results/`.

See [`gui/README.md`](gui/README.md) for the API reference and architecture details.

<p align="right"><a href="#top">↑ Back to top</a></p>

<p align="center"><img src="assets/readme/section-04.svg" alt="Section 04: Validation and results" width="100%"></p>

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

<p align="right"><a href="#top">↑ Back to top</a></p>

<p align="center"><img src="assets/readme/section-05.svg" alt="Section 05: Phases and team plan" width="100%"></p>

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

<p align="right"><a href="#top">↑ Back to top</a></p>

<p align="center"><img src="assets/readme/section-06.svg" alt="Section 06: Repository map" width="100%"></p>

## Repository map

| Path | Contents |
| --- | --- |
| [`src/environment/`](src/environment/) | Simulators, curriculum, reward and integration interfaces |
| [`src/evaluation/`](src/evaluation/) · [`src/algorithms/`](src/algorithms/) | Baseline policies, the 5-metric evaluation framework, tabular Q-learning and value iteration |
| [`src/agents/dqn/`](src/agents/dqn/) · [`src/agents/ppo/`](src/agents/ppo/) | Double DQN and MaskablePPO agents, networks, replay buffer, and policy adapters |
| [`src/multiagent/`](src/multiagent/) | Blackboard, pipeline wiring, progress monitor |
| [`src/xai/`](src/xai/) | Reward decomposition, SHAP and counterfactual explainers |
| [`gui/`](gui/) · [`app/`](app/) | FastAPI + offline SPA Web GUI (`http://localhost:8000`) and Streamlit dashboard (`http://localhost:8501`) |
| [`configs/`](configs/) · [`data/m1/calibration/`](data/m1/calibration/) | Configuration guide and fitted parameters |
| [`demo/`](demo/) · [`tests/`](tests/) | Runnable examples and tests (`m1`–`m6`, `gui`) |
| [`experiments/`](experiments/) · [`results/`](results/) | Experiment scripts, saved metrics and figures |
| [`docs/`](docs/) · [`reports/`](reports/) | Contracts, GUI screenshots ([`docs/gui/`](docs/gui/)), [final consolidated report](reports/FINAL_REPORT.md), [MDP specification](reports/MDP_Specification_M1.pdf), [environment report](reports/Environment_Report_M1.docx), [evaluation report](reports/Baselines_Evaluation_Report_M2.docx), [comparison](results/m4/comparison/comparison_report.md), [ablations](results/m4/ablations/ablation_report.md), [robustness study](reports/ROBUSTNESS_REPORT_M4.md) |

<p align="right"><a href="#top">↑ Back to top</a></p>

<p align="center"><img src="assets/readme/section-07.svg" alt="Section 07: Known issues" width="100%"></p>

## Known issues

- A few historical report files in `results/m4/ablations/` exist under different casing (e.g. `ABLATION_REPORT.md` / `ablation_report.md`) with identical content.

<p align="right"><a href="#top">↑ Back to top</a></p>
