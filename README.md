# Adaptive Learning Path Recommendation

**A reinforcement learning tutor that adapts the next lesson, practice task, or revision to a simulated student's progress.**

![Phase 2 and 3](https://img.shields.io/badge/Phase-2%20%26%203-4338CA?style=flat-square)
![Gymnasium](https://img.shields.io/badge/Environment-Gymnasium-0F766E?style=flat-square)
![Member 1 validation](https://img.shields.io/badge/M1%20validation-82%20tests%20passed-15803D?style=flat-square)

[Quick start](#quick-start) · [Architecture](#architecture) · [Results](#member-1-validation) · [Team plan](#phases-and-team-plan)

## What the project does

A fixed curriculum gives every student the same sequence. This project uses an estimate of each student's mastery and a prerequisite graph to choose the next topic and activity. The simulator models learning, guessing, slipping, and forgetting. An independent hidden assessment supplies the learning signal for the reward.

The **environment and curriculum are implemented** in this repository. The team plan adds masked Double DQN, MaskablePPO, agent coordination, and explanations around that environment.

## Quick start

From the repository root, using Python 3.10 or later:

```bash
python -m pip install -r requirements.txt
python -m demo.m1_usage_example
python -m demo.m1_team_integration_example
python -m pytest tests/m1 -q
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

The fitted ASSISTments parameters are included, so running the environment does not require downloading the raw dataset. See [environment configuration](configs/m1_environment.md) for profiles and settings.

## Architecture

```mermaid
flowchart LR
    SIM["Student environment<br/>BKT / IRT simulator"] -->|Answer and time| KT["Assessment<br/>Mastery estimate"]
    KT --> CUR["Curriculum<br/>Prerequisite mask"]
    CUR --> REC["Recommendation<br/>Double DQN / MaskablePPO"]
    REC -->|Topic and activity| SIM
    SIM -->|Reward and progress signals| MON["Progress monitor"]
    REC -->|Action and model evidence| XAI["Explanation"]
    MON -->|Alerts and revision requests| REC

    classDef environment fill:#dbeafe,stroke:#2563eb,color:#172554;
    classDef planning fill:#ede9fe,stroke:#7c3aed,color:#2e1065;
    classDef feedback fill:#ccfbf1,stroke:#0f766e,color:#134e4a;
    class SIM,KT,CUR environment;
    class REC planning;
    class MON,XAI feedback;
```

The diagram shows the planned team pipeline. The M1 environment already exposes mastery estimates, action masks, decomposed reward, and a typed Blackboard snapshot for integration. See the [interface contract](docs/m1/INTERFACE_CONTRACT.md).

| Environment | State or observation | Actions | Role |
| --- | --- | --- | --- |
| `MainLearningEnv` | 63 observation features by default across 20 topics | 80 topic–activity pairs: lesson, easy practice, hard practice, revision | Main environment for masked Double DQN and MaskablePPO |
| `StudentEnv` | 243 tabular states across 5 topics | 15 topic–difficulty pairs | Tabular Q-learning sanity check, with exact `get_model()` export for a DP reference |

<details>
<summary>See the five-topic prerequisite graph</summary>

![Five-topic prerequisite graph with arrows from prerequisites to dependent skills](results/m1/figures/fig_prerequisite_dag_5.png)

[View the full 20-topic graph](results/m1/figures/fig_prerequisite_dag_20.png).

</details>

## Member 1 validation

| Check | Recorded result |
| --- | --- |
| Repository test suite | **82 passed** |
| Exact transition model | Tabular `step()` is checked against the exported `P` and `R` tensors |
| Hidden reward diagnostic | Heuristic tutor mean return **24.818** vs. random-valid **19.232** on 200 paired test seeds |
| Knowledge Tracer | Endpoint **MAE 0.105**, correlation **0.697** on the independent simulated test set |

These are environment diagnostics on simulated students. Trained Double DQN and MaskablePPO comparisons are team deliverables. See the [validation summary](results/m1/validation_summary.json) and [test record](results/m1/test_suite_latest.txt).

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
| [`configs/`](configs/) · [`data/m1/calibration/`](data/m1/calibration/) | Configuration guide and fitted parameters |
| [`demo/`](demo/) · [`tests/m1/`](tests/m1/) | Runnable examples and tests |
| [`experiments/`](experiments/) · [`results/m1/`](results/m1/) | Experiment scripts, saved metrics and figures |
| [`docs/m1/`](docs/m1/) · [`reports/`](reports/) | Contracts, traceability, [MDP specification](reports/MDP_Specification_M1.pdf), [environment report](reports/Environment_Report_M1.docx), and [notebook](reports/Environment_Notebook_M1.ipynb) |
