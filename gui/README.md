# Adaptive Learning XAI Web GUI

A local, offline-capable web interface for the Personalized Learning Path RL project, built with **FastAPI** (`gui/backend/`) and a **zero-build ES-module SPA** (`gui/frontend/`) using vendored Chart.js.

## Architecture

```
Browser (gui/frontend/: HTML/CSS/JS + vendored Chart.js)
        │  HTTP / JSON
        ▼
FastAPI Server (gui/backend/app.py)
        │  In-memory checkpoint cache + threadpool for SHAP/CF/Compare
        ▼
Existing Project Modules (read-only imports)
  ├── src/environment/MainLearningEnv (20 topics, 80 actions, action masks)
  ├── src/multiagent/pipeline.py (run_episode, Blackboard, ProgressMonitor)
  ├── src/agents/dqn/ & root PPO (DoubleDQNAgent, MaskablePPO)
  ├── src/evaluation/baselines.py (RuleBased, Greedy, Random, FixedPath)
  └── src/xai/ (QHeadExplainer, ShapActionExplainer, CounterfactualExplainer)
```

## API Endpoints

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Service health check (`status`, `topics`, `actions`) |
| `GET` | `/api/metadata` | 20-topic DAG coordinates, edges, profiles, and available checkpoints |
| `POST` | `/api/episode` | Run one simulated episode and return step-by-step decisions & metrics |
| `POST` | `/api/explain/shap` | Compute on-demand SHAP feature attributions for a cached episode step |
| `POST` | `/api/explain/counterfactual` | Find minimal counterfactual feature change for a cached episode step |
| `POST` | `/api/compare` | Run 2–4 policies on the same student profile & seed side by side |
| `GET` | `/api/results` | Load saved benchmark numbers and figure URLs from `results/` & reports |

## How to Run

From the repository root:

```bash
python -m gui
```

This starts uvicorn on `http://127.0.0.1:8000` and opens your default browser automatically. Press `Ctrl+C` in the terminal to stop the server.

## How to Add a New Agent

1. Implement a policy class following the shared interface:
   ```python
   action = policy.predict(obs, mask)  # int, respects boolean action mask
   policy.reset()
   ```
2. Add a branch in `build_policy()` inside `gui/backend/loaders.py`.
3. Register the agent entry in `metadata()` inside `gui/backend/app.py`.
4. Add a checkbox option for it on the Compare page in `gui/frontend/index.html`.
