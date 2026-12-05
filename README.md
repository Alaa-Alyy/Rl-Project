![Adaptive Learning Path. Estimate mastery, choose an activity, and measure learning.](docs/media/learning-path.svg)

[Run locally](#quick-start) · [Environments](#environments-and-architecture) · [Validation](#validation-and-results) · [Team plan](#phases-and-team-plan)

## How it works

A fixed sequence gives every student the same lesson. This tutor uses evidence from answers,
prerequisites, and forgetting to decide what each student should study next.

| What the tutor tracks | What the tutor decides |
| --- | --- |
| **Mastery.** Estimate knowledge across the curriculum as responses come in. | **Next activity.** Choose a lesson, easy practice, hard practice, or revision. |
| **Retention.** Simulate forgetting and track how recently skills were practised. | **Valid topics.** Keep recommendations within the set unlocked by prerequisites. |

**Available now:** the simulated student, curriculum, action masks, reward, and validation tools.
**Team integration:** masked Double DQN, MaskablePPO, multi-agent coordination, and XAI.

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

The environment runs with the fitted ASSISTments parameters. The [original raw CSV](data/m1/raw/as.csv) is also included for refitting:

```bash
python -m src.environment.calibration.calibrate_assistments --data data/m1/raw/as.csv
```

The [original handoff logs](results/m1/logs/) preserve historical runs. The [standalone archive files](docs/m1/standalone/) belong to the original delivery ZIP layout. Its manifest describes the original archive paths and hashes. See [environment configuration](configs/m1_environment.md) for profiles and settings.

## Validation and results

![Simulated student learning curves across the four profiles](results/m1/figures/fig_learning_curves.png)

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
