"""Read saved, already-computed numbers and figures from repository files."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[2]


def _read_text(path: Path) -> str:
    if not path.is_file():
        return ""
    return path.read_text(encoding="utf-8", errors="replace")


def _read_json(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _read_csv(path: Path, limit: int = 50) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        return [row for _, row in zip(range(limit), reader)]


def load_saved_results() -> Dict[str, Any]:
    """Load saved validation, comparison, ablation, and robustness summaries."""
    val_summary = _read_json(ROOT / "results" / "m1" / "validation_summary.json")
    ablation_summary = _read_csv(ROOT / "results" / "m4" / "ablations" / "ablation_summary.csv", limit=30)

    # Known figures from results/
    figures = []
    candidate_figs = [
        ("results/m1/figures/fig_learning_curves.png", "Simulated student learning curves across profiles"),
        ("results/m1/figures/fig_prerequisite_dag_20.png", "20-topic ASSISTments prerequisite DAG"),
        ("results/m1/figures/fig_tracer_accuracy.png", "Knowledge Tracer accuracy on independent test set"),
        ("results/m1/figures/fig_forgetting.png", "Retention and forgetting dynamics"),
        ("results/m1/figures/fig_masking.png", "Prerequisite action masking effect"),
        ("results/m5/plots/generalization_learning_gain.png", "Multi-agent population generalization"),
    ]
    for rel, caption in candidate_figs:
        if (ROOT / rel).is_file():
            # Mounted at /results-img/ -> results/
            sub = rel.replace("results/", "", 1)
            figures.append({"url": f"/results-img/{sub}", "caption": caption, "path": rel})

    extra_figs = [
        ("results/m4/ablations/ablation_comparison.png", "PPO Ablation Comparison"),
        ("results/m4/comparison/sample_efficiency.png", "DQN vs PPO Sample Efficiency"),
        ("results/m4/tuning/tuning_plots.png", "PPO Hyperparameter Tuning"),
    ]
    for rel, caption in extra_figs:
        if (ROOT / rel).is_file():
            sub = rel.replace("results/", "", 1)
            figures.append({"url": f"/results-img/{sub}", "caption": caption, "path": rel})

    return {
        "headlines": {
            "dqn_vs_ppo": {
                "dqn_reward": "24.20 ± 2.65",
                "ppo_reward": "21.23 ± 4.38",
                "ppo_stochastic_reward": "27.53 ± 2.87",
                "welch_p": "0.153",
                "n_students": 200,
                "n_seeds": 5,
            },
            "environment_validation": {
                "heuristic_return": 24.818,
                "random_valid_return": 19.232,
                "tracer_mae": 0.105,
                "tracer_corr": 0.697,
            },
        },
        "validation_summary": val_summary,
        "ablation_summary": ablation_summary,
        "reports": {
            "comparison": _read_text(ROOT / "results" / "m4" / "comparison" / "comparison_report.md"),
            "ablation": _read_text(ROOT / "results" / "m4" / "ablations" / "ablation_report.md"),
            "robustness": _read_text(ROOT / "reports" / "ROBUSTNESS_REPORT_M4.md"),
        },
        "figures": figures,
    }
