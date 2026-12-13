"""Compare the calibrated mastery prior with an uninformed zero belief."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np

from src.agents.dqn.agent import DoubleDQNAgent
from src.agents.dqn.policy import DQNPolicy
from src.environment import MainLearningEnv
from src.environment.config import MainEnvConfig, TEST_SEED_BASE
from src.evaluation.metrics import confidence_interval_95


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CHECKPOINT = (
    ROOT
    / "results"
    / "m3"
    / "checkpoints"
    / "dqn_mixed_seed0_lr0.0001_eps0.5_tau0.005_n3_demo300_b256.pt"
)


def _run_student(
    policy: Any,
    seed: int,
    prior: float,
    early_steps: int,
) -> Dict[str, Any]:
    """Measure early and full-episode performance for one student seed."""
    config = MainEnvConfig(tracer_initial_mastery_prior=prior)
    env = MainLearningEnv(config=config)
    obs, info = env.reset(seed=seed, options={"profile": None})
    policy.reset()
    initial_true = np.asarray(env.initial_true_mastery, dtype=float).copy()
    initial_estimated = np.asarray(info["estimated_mastery"], dtype=float)
    initial_mean = float(initial_true.mean())
    early_reward = 0.0
    total_reward = 0.0
    early_mastery = initial_true.copy()
    final_mastery = initial_true.copy()
    steps_to_80 = 0 if initial_mean >= 0.8 else int(env.horizon)
    steps = 0

    while steps < env.horizon:
        mask = np.asarray(info["action_mask"], dtype=bool)
        action = int(policy.predict(obs, mask))
        if not 0 <= action < mask.size or not mask[action]:
            raise ValueError(f"policy selected masked or out-of-range action {action}")
        obs, reward, terminated, truncated, info = env.step(action)
        steps += 1
        total_reward += float(reward)
        if steps <= early_steps:
            early_reward += float(reward)
            early_mastery = np.asarray(info["hidden"]["true_mastery"], dtype=float).copy()
        final_mastery = np.asarray(info["hidden"]["true_mastery"], dtype=float).copy()
        if steps_to_80 == int(env.horizon) and float(final_mastery.mean()) >= 0.8:
            steps_to_80 = steps
        if terminated or truncated:
            break

    denominator = max(1e-6, 1.0 - initial_mean)
    return {
        "_initial_true_mastery": initial_true.tolist(),
        "initial_belief_mean": float(initial_estimated.mean()),
        "early_reward": float(early_reward),
        "early_learning_gain": float((early_mastery.mean() - initial_mean) / denominator),
        "cumulative_reward": float(total_reward),
        "learning_gain": float((final_mastery.mean() - initial_mean) / denominator),
        "steps_to_mastery": float(steps_to_80),
        "final_mastery": float(final_mastery.mean()),
    }


def _summarize(rows: Sequence[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    """Calculate metric means and 95% confidence-interval half-widths."""
    summary = {}
    for metric in rows[0]:
        values = np.asarray([row[metric] for row in rows], dtype=float)
        summary[metric] = {
            "mean": float(values.mean()),
            "ci95": confidence_interval_95(values),
        }
    return summary


def _format_interval(summary: Dict[str, float], digits: int = 3) -> str:
    """Format a mean and confidence interval for the Markdown report."""
    return f"{summary['mean']:.{digits}f} +/- {summary['ci95']:.{digits}f}"


def run_cold_start(
    students: int = 200,
    seed_base: int = TEST_SEED_BASE,
    early_steps: int = 10,
    checkpoint: Path = DEFAULT_CHECKPOINT,
    report_path: Path = ROOT / "docs" / "m5" / "cold_start.md",
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Run paired prior/zero-belief episodes and write the requested report."""
    if students < 2:
        raise ValueError("at least two students are needed for a confidence interval")
    if early_steps < 1:
        raise ValueError("early_steps must be at least one")
    if not checkpoint.exists():
        raise FileNotFoundError(f"DQN checkpoint not found: {checkpoint}")

    agent = DoubleDQNAgent.load(str(checkpoint))
    policy = DQNPolicy(agent)
    prior_value = MainEnvConfig().tracer_initial_mastery_prior
    results: Dict[str, List[Dict[str, float]]] = {"population_prior": [], "zero_belief": []}
    for index in range(students):
        seed = seed_base + index
        prior_row = _run_student(policy, seed, prior_value, early_steps)
        zero_row = _run_student(policy, seed, 0.0, early_steps)
        prior_true = prior_row.pop("_initial_true_mastery")
        zero_true = zero_row.pop("_initial_true_mastery")
        if not np.allclose(prior_true, zero_true):
            raise RuntimeError("paired cold-start conditions produced different true students")
        if not np.isclose(prior_row["initial_belief_mean"], prior_value):
            raise RuntimeError("population-prior episode did not start at the configured belief")
        if not np.isclose(zero_row["initial_belief_mean"], 0.0):
            raise RuntimeError("zero-belief episode did not start at zero estimated mastery")
        results["population_prior"].append(prior_row)
        results["zero_belief"].append(zero_row)

    summaries = {name: _summarize(rows) for name, rows in results.items()}
    _write_report(report_path, summaries, students, early_steps, prior_value, checkpoint)
    return summaries


def _write_report(
    path: Path,
    summaries: Dict[str, Dict[str, Dict[str, float]]],
    students: int,
    early_steps: int,
    prior_value: float,
    checkpoint: Path,
) -> None:
    """Write a Markdown comparison table and a plain-language conclusion."""
    path.parent.mkdir(parents=True, exist_ok=True)
    metrics = (
        ("initial_belief_mean", "Initial estimated mastery"),
        ("early_reward", f"Reward, first {early_steps} steps"),
        ("early_learning_gain", f"Normalized gain, first {early_steps} steps"),
        ("cumulative_reward", "Full-episode cumulative reward"),
        ("learning_gain", "Full-episode normalized gain"),
        ("steps_to_mastery", "Steps to 80% mastery (horizon if not reached)"),
        ("final_mastery", "Final mean true mastery"),
    )
    prior_gain = summaries["population_prior"]["early_learning_gain"]["mean"]
    zero_gain = summaries["zero_belief"]["early_learning_gain"]["mean"]
    if prior_gain > zero_gain:
        conclusion = "The population-prior condition had higher early normalized learning gain in this run."
    elif zero_gain > prior_gain:
        conclusion = "The zero-belief condition had higher early normalized learning gain in this run."
    else:
        conclusion = "The two conditions had equal mean early normalized learning gain in this run."

    lines = [
        "# Cold-start comparison",
        "",
        f"Paired evaluation of {students} mixed-population students using fixed seeds, "
        f"the mixed DQN checkpoint `{checkpoint.name}`, and {early_steps} early steps. "
        "Both conditions use the same student seed and policy; only the observable "
        "knowledge-tracer starting belief changes.",
        "",
        f"The population prior is the configured tracer prior ({prior_value:.2f}); "
        "the uninformed condition sets the tracer prior to 0. The simulator's hidden "
        "student mastery is unchanged between paired runs. Values are mean +/- 95% CI.",
        "",
        "| Metric | Population prior | Zero belief |",
        "|---|---:|---:|",
    ]
    for metric, label in metrics:
        prior_text = _format_interval(summaries["population_prior"][metric])
        zero_text = _format_interval(summaries["zero_belief"][metric])
        lines.append(f"| {label} | {prior_text} | {zero_text} |")
    lines.extend(
        [
            "",
            "## Conclusion",
            "",
            conclusion,
            "This comparison isolates the initial belief supplied to the DQN; the zero-belief "
            "case is an out-of-distribution observation for a checkpoint trained with the "
            "population prior. It should not be interpreted as a different true student population.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    """Parse options and run the paired cold-start evaluation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--students", type=int, default=200)
    parser.add_argument("--seed-base", type=int, default=TEST_SEED_BASE)
    parser.add_argument("--early-steps", type=int, default=10)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--report", type=Path, default=ROOT / "docs" / "m5" / "cold_start.md")
    args = parser.parse_args()
    summaries = run_cold_start(
        students=args.students,
        seed_base=args.seed_base,
        early_steps=args.early_steps,
        checkpoint=args.checkpoint,
        report_path=args.report,
    )
    for condition, summary in summaries.items():
        print(
            f"{condition}: early gain={_format_interval(summary['early_learning_gain'])}, "
            f"full gain={_format_interval(summary['learning_gain'])}"
        )


if __name__ == "__main__":
    main()
