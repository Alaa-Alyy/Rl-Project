## Interactive Web GUI

Launch the local FastAPI + offline SPA dashboard in one command from the repository root:

```bash
python -m gui
```

This opens `http://localhost:8000` with five screens:

1. **Home** — Closed-loop multi-agent overview and one-click simulation launch.
2. **Live Tutor** — Interactive 20-topic prerequisite skill map (SVG), playback controls (`Space` play/pause, `→` step, `R` reset), progress-monitor override alerts, and mastery/reward trajectories.
3. **Why this choice?** — DQN Q-head reward decomposition, top alternative actions, and on-demand SHAP + counterfactual explanations.
4. **Compare** — Side-by-side comparison of 2–4 policies (Double DQN, MaskablePPO, baselines) on the same student profile and seed.
5. **Results** — Saved 200-student benchmark metrics, ablation/robustness summaries, and figures from `results/`.

See [`gui/README.md`](gui/README.md) for the API reference and architecture details.
