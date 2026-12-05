<div align="center">

<img width="100%" alt="Adaptive Learning Path: reinforcement learning for personalized tutoring" src="https://capsule-render.vercel.app/api?type=waving&color=0:08182C,40:143D52,75:126C69,100:D4A853&height=290&section=header&text=Adaptive+Learning+Path&fontSize=65&fontColor=F4FAFF&fontAlignY=39&animation=fadeIn&desc=REINFORCEMENT+LEARNING++%7C++PERSONALIZED+TUTORING&descSize=17&descAlignY=62&descColor=FFE6A7" />

<img alt="PYTHON" src="https://img.shields.io/badge/PYTHON-3776AB?style=for-the-badge&logo=python&logoColor=white" />
<img alt="GYMNASIUM" src="https://img.shields.io/badge/GYMNASIUM-126C69?style=for-the-badge" />
<img alt="MULTI AGENT RL" src="https://img.shields.io/badge/MULTI%20AGENT%20RL-143D52?style=for-the-badge" />
<img alt="EXPLAINABLE AI" src="https://img.shields.io/badge/EXPLAINABLE%20AI-9B6B26?style=for-the-badge" />

<img width="710" alt="Estimate mastery, select a valid activity, and learn from assessment" src="https://readme-typing-svg.demolab.com/?font=Fira+Code&weight=600&size=20&duration=2600&pause=900&color=208B82&center=true&vCenter=true&width=710&height=48&lines=Estimate+mastery+from+each+answer%3BChoose+within+the+prerequisite+graph%3BLearn+from+a+hidden+assessment" />

<a href="#01-overview">Overview</a> &nbsp; | &nbsp; <a href="#02-architecture">Architecture</a> &nbsp; | &nbsp; <a href="#03-quick-start">Quick start</a> &nbsp; | &nbsp; <a href="#04-member-1-validation">Validation</a> &nbsp; | &nbsp; <a href="#05-phases-and-team">Team plan</a> &nbsp; | &nbsp; <a href="#06-repository-map">Repository</a>

</div>

<img width="100%" alt="" src="https://capsule-render.vercel.app/api?type=rect&color=0:08182C,40:143D52,75:126C69,100:D4A853&height=3&section=header" />

## 01. Overview

A fixed sequence gives every student the same lesson. This tutor uses evidence from answers,
prerequisites, and forgetting to decide what each student should study next.

| What the tutor tracks | What the tutor decides |
| --- | --- |
| **Mastery.** Estimate knowledge across the curriculum as responses come in. | **Next activity.** Choose a lesson, easy practice, hard practice, or revision. |
| **Retention.** Simulate forgetting and track how recently skills were practised. | **Valid topics.** Keep recommendations within the set unlocked by prerequisites. |

**Available now:** the simulated student, curriculum, action masks, reward, and validation tools.
**Team integration:** masked Double DQN, MaskablePPO, multi-agent coordination, and XAI.

<img width="100%" alt="" src="https://capsule-render.vercel.app/api?type=rect&color=0:08182C,40:143D52,75:126C69,100:D4A853&height=3&section=header" />

## 02. Architecture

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

<img width="100%" alt="" src="https://capsule-render.vercel.app/api?type=rect&color=0:08182C,40:143D52,75:126C69,100:D4A853&height=3&section=header" />

## 03. Quick start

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

<img width="100%" alt="" src="https://capsule-render.vercel.app/api?type=rect&color=0:08182C,40:143D52,75:126C69,100:D4A853&height=3&section=header" />

## 04. Member 1 validation

| Check | Recorded result |
| --- | --- |
| Repository test suite | **82 passed** |
| Exact transition model | Tabular `step()` is checked against the exported `P` and `R` tensors |
| Hidden reward diagnostic | Heuristic tutor mean return **24.818** vs. random-valid **19.232** on 200 paired test seeds |
| Knowledge Tracer | Endpoint **MAE 0.105**, correlation **0.697** on the independent simulated test set |

These are environment diagnostics on simulated students. Trained Double DQN and MaskablePPO comparisons are team deliverables. See the [validation summary](results/m1/validation_summary.json) and [test record](results/m1/test_suite_latest.txt).

<img width="100%" alt="" src="https://capsule-render.vercel.app/api?type=rect&color=0:08182C,40:143D52,75:126C69,100:D4A853&height=3&section=header" />

## 05. Phases and team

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

<img width="100%" alt="" src="https://capsule-render.vercel.app/api?type=rect&color=0:08182C,40:143D52,75:126C69,100:D4A853&height=3&section=header" />

## 06. Repository map

| Path | Contents |
| --- | --- |
| [`src/environment/`](src/environment/) | Simulators, curriculum, reward and integration interfaces |
| [`configs/`](configs/) · [`data/m1/calibration/`](data/m1/calibration/) | Configuration guide and fitted parameters |
| [`demo/`](demo/) · [`tests/m1/`](tests/m1/) | Runnable examples and tests |
| [`experiments/`](experiments/) · [`results/m1/`](results/m1/) | Experiment scripts, saved metrics and figures |
| [`docs/m1/`](docs/m1/) · [`reports/`](reports/) | Contracts, traceability, [MDP specification](reports/MDP_Specification_M1.pdf), [environment report](reports/Environment_Report_M1.docx), and [notebook](reports/Environment_Notebook_M1.ipynb) |

<div align="center">
<img width="100%" alt="" src="https://capsule-render.vercel.app/api?type=waving&color=0:D4A853,45:126C69,100:08182C&height=130&section=footer" />
</div>
