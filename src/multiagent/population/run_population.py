"""Evaluate available policies across student profiles and write CSV/plot summaries."""
from __future__ import annotations

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.agents.dqn.agent import DoubleDQNAgent
from src.agents.dqn.policy import DQNPolicy
from src.environment import MainLearningEnv
from src.environment.config import RUN_SEEDS, TEST_SEED_BASE
from src.evaluation.baselines import BASELINE_POLICIES
from src.evaluation.metrics import confidence_interval_95
from src.multiagent.pipeline import run_episode


ROOT = Path(__file__).resolve().parents[3]
TEST_PROFILES = ("fast", "slow", "forgetful", "careless", "mixed")
METRICS = (
    "learning_gain",
    "steps_to_mastery",
    "cumulative_reward",
    "prereq_violation_rate",
    "frustration_rate",
    "forced_revisions",
    "forced_revision_frequency",
)


def _dqn_checkpoints(directory: Path) -> List[Tuple[str, str, int, Path]]:
    """Find named DQN checkpoints and their training profile and seed."""
    found = []
    pattern = re.compile(r"dqn_(mixed|fast|slow|forgetful|careless)_seed(\d+)_")
    for path in sorted(directory.glob("*.pt")):
        match = pattern.search(path.name)
        if match:
            found.append(("dqn", match.group(1), int(match.group(2)), path))
    return found


def _ppo_checkpoints(directory: Path) -> List[Tuple[str, str, int, Path]]:
    """Find only named final PPO checkpoints, excluding hyperparameter and ablation runs."""
    found = []
    pattern = re.compile(r"^ppo_(mixed|fast|slow|forgetful|careless)_seed(\d+)_.*_final\.zip$")
    for path in sorted(directory.glob("*.zip")):
        match = pattern.match(path.name)
        if match:
            found.append(("ppo", match.group(1), int(match.group(2)), path))
    return found


def _load_checkpoint(model: str, path: Path) -> Any:
    """Load one DQN or PPO checkpoint using the project's policy adapters."""
    if model == "dqn":
        return DQNPolicy(DoubleDQNAgent.load(str(path)))
    try:
        from sb3_contrib import MaskablePPO
    except ImportError as exc:
        raise RuntimeError(f"cannot load PPO checkpoint {path}: sb3-contrib is unavailable") from exc
    from policy import PPOPolicy

    return PPOPolicy(MaskablePPO.load(str(path)), deterministic=True, use_mask=True)


def _new_baseline(name: str, seed: int) -> Any:
    """Create one of Member 2's baseline policy objects."""
    policy_class = BASELINE_POLICIES[name]
    return policy_class(seed=seed) if name == "random" else policy_class()


def _evaluate_model(
    model: str,
    trained_profile: str,
    policy_seed: Optional[int],
    checkpoint: Optional[Path],
    students: int,
    test_seeds: Sequence[int],
    use_monitor: bool,
) -> List[Dict[str, Any]]:
    """Evaluate one checkpoint or baseline over all requested test profiles."""
    rows = []
    loaded_policy = _load_checkpoint(model, checkpoint) if checkpoint is not None else None
    for test_profile in TEST_PROFILES:
        profile_arg = None if test_profile == "mixed" else test_profile
        for test_seed_group in test_seeds:
            for student_index in range(students):
                student_seed = TEST_SEED_BASE + int(test_seed_group) * students + student_index
                policy = (
                    _new_baseline(model.removeprefix("baseline_"), student_seed)
                    if checkpoint is None
                    else loaded_policy
                )
                result = run_episode(
                    MainLearningEnv(),
                    policy,
                    profile_arg,
                    student_seed,
                    use_monitor=use_monitor,
                )
                rows.append(
                    {
                        "model": model,
                        "trained_profile": trained_profile,
                        "policy_seed": policy_seed,
                        "test_profile": test_profile,
                        "test_seed_group": int(test_seed_group),
                        "student_seed": student_seed,
                        "use_monitor": use_monitor,
                        "learning_gain": result["learning_gain"],
                        "steps_to_mastery": result["steps_to_80_mastery"],
                        "cumulative_reward": result["cumulative_reward"],
                        "prereq_violation_rate": result["prereq_violation_rate"],
                        "frustration_rate": result["frustration_rate"],
                        "forced_revisions": result["forced_revisions"],
                        "forced_revision_frequency": (
                            result["forced_revisions"] / max(result["steps"], 1)
                        ),
                    }
                )
    return rows


def _summarize(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Calculate Member 2's mean and 95% CI metrics by policy and test profile."""
    groups: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = (
            row["model"],
            row["trained_profile"],
            row["test_profile"],
            row["use_monitor"],
        )
        groups[key].append(row)

    summaries = []
    for key, group in sorted(groups.items()):
        summary = {
            "model": key[0],
            "trained_profile": key[1],
            "test_profile": key[2],
            "use_monitor": key[3],
            "n_episodes": len(group),
            "training_seeds": ",".join(
                str(seed) for seed in sorted({row["policy_seed"] for row in group if row["policy_seed"] is not None})
            )
            or "not_applicable",
        }
        for metric in METRICS:
            values = np.asarray([row[metric] for row in group], dtype=float)
            summary[f"{metric}_mean"] = float(values.mean())
            summary[f"{metric}_ci95"] = confidence_interval_95(values)
        summaries.append(summary)
    return summaries


def _write_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    """Write dictionaries to a CSV file with a stable header."""
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(rows[0]) if rows else []
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        if columns:
            writer.writeheader()
            writer.writerows(rows)


def _plot_results(summary: Sequence[Dict[str, Any]], output_dir: Path) -> None:
    """Save profile-specific bars and a training-to-test generalization heatmap."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    for profile in TEST_PROFILES:
        selected = [row for row in summary if row["test_profile"] == profile]
        if not selected:
            continue
        labels = [f"{row['model']}:{row['trained_profile']}" for row in selected]
        means = [row["learning_gain_mean"] for row in selected]
        errors = [row["learning_gain_ci95"] for row in selected]
        fig, axis = plt.subplots(figsize=(max(8, len(labels) * 0.7), 5))
        axis.bar(range(len(labels)), means, yerr=errors, capsize=3)
        axis.set_xticks(range(len(labels)), labels, rotation=70, ha="right")
        axis.set_ylabel("Normalized learning gain")
        axis.set_title(f"Learning gain on {profile} students (mean +/- 95% CI)")
        fig.tight_layout()
        fig.savefig(output_dir / f"profile_{profile}_learning_gain.png", dpi=150)
        plt.close(fig)

    model_groups = sorted({(row["model"], row["trained_profile"]) for row in summary})
    if not model_groups:
        return
    matrix = np.full((len(model_groups), len(TEST_PROFILES)), np.nan)
    labels = [f"{model}:{profile}" for model, profile in model_groups]
    for row in summary:
        model_index = model_groups.index((row["model"], row["trained_profile"]))
        profile_index = TEST_PROFILES.index(row["test_profile"])
        matrix[model_index, profile_index] = row["learning_gain_mean"]
    fig, axis = plt.subplots(figsize=(8, max(4, len(labels) * 0.45)))
    image = axis.imshow(matrix, aspect="auto", interpolation="nearest")
    axis.set_xticks(range(len(TEST_PROFILES)), TEST_PROFILES, rotation=30, ha="right")
    axis.set_yticks(range(len(labels)), labels)
    axis.set_title("Train-profile to test-profile generalization")
    fig.colorbar(image, ax=axis, label="Normalized learning gain")
    fig.tight_layout()
    fig.savefig(output_dir / "generalization_learning_gain.png", dpi=150)
    plt.close(fig)


def run_population(
    students: int = 10,
    test_seeds: Sequence[int] = RUN_SEEDS,
    dqn_dir: Optional[Path] = None,
    ppo_dir: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    use_monitor: bool = True,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Run all available policy evaluations and save episode and summary CSVs."""
    if students < 1:
        raise ValueError("students must be at least one")
    dqn_dir = dqn_dir or ROOT / "results" / "m3" / "checkpoints"
    ppo_dir = ppo_dir or ROOT
    output_dir = output_dir or ROOT / "results" / "m5"

    models = _dqn_checkpoints(dqn_dir) + _ppo_checkpoints(ppo_dir)
    dqn_checkpoints = [checkpoint for model, _, _, checkpoint in models if model == "dqn"]
    ppo_checkpoints = [checkpoint for model, _, _, checkpoint in models if model == "ppo"]
    print("DQN checkpoints found:")
    for checkpoint in dqn_checkpoints:
        print(f"  {checkpoint}")
    print("PPO checkpoints found:")
    for checkpoint in ppo_checkpoints:
        print(f"  {checkpoint}")
    if not ppo_checkpoints:
        print("No matching PPO final checkpoints found; PPO evaluation skipped.")

    episode_rows = []
    for model, trained_profile, policy_seed, checkpoint in models:
        print(f"Evaluating {model} checkpoint: {checkpoint.name}")
        episode_rows.extend(
            _evaluate_model(
                model,
                trained_profile,
                policy_seed,
                checkpoint,
                students,
                test_seeds,
                use_monitor,
            )
        )
    for baseline_name in BASELINE_POLICIES:
        model_name = f"baseline_{baseline_name}"
        print(f"Evaluating baseline: {baseline_name}")
        episode_rows.extend(
            _evaluate_model(
                model_name,
                "baseline",
                None,
                None,
                students,
                test_seeds,
                use_monitor,
            )
        )

    summary_rows = _summarize(episode_rows)
    _write_csv(output_dir / "population_episodes.csv", episode_rows)
    _write_csv(output_dir / "population_summary.csv", summary_rows)
    _plot_results(summary_rows, output_dir / "plots")
    return episode_rows, summary_rows


def main() -> None:
    """Parse command-line options and run the population experiment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--students", type=int, default=10, help="students per profile and test seed")
    parser.add_argument("--test-seeds", type=int, nargs="+", default=list(RUN_SEEDS))
    parser.add_argument("--dqn-dir", type=Path)
    parser.add_argument("--ppo-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--without-monitor", action="store_true")
    args = parser.parse_args()
    run_population(
        students=args.students,
        test_seeds=args.test_seeds,
        dqn_dir=args.dqn_dir,
        ppo_dir=args.ppo_dir,
        output_dir=args.output_dir,
        use_monitor=not args.without_monitor,
    )


if __name__ == "__main__":
    main()
