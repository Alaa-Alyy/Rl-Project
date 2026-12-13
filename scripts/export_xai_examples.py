"""Export explainability evidence for real decisions from the mixed DQN policy."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from src.agents.dqn.agent import DoubleDQNAgent
from src.agents.dqn.policy import DQNPolicy
from src.environment import MainLearningEnv
from src.environment.config import TEST_SEED_BASE
from src.multiagent.pipeline import run_episode
from src.xai.counterfactual_explainer import CounterfactualExplainer
from src.xai.shap_explainer import ShapActionExplainer


CHECKPOINT_NAME = (
    "dqn_mixed_seed0_lr0.0001_eps0.5_tau0.005_n3_demo300_b256.pt"
)


def _select_examples(decisions: list[dict[str, Any]]) -> list[tuple[str, dict[str, Any]]]:
    if not decisions:
        raise RuntimeError("No explanation decisions were produced.")

    first = decisions[0]
    forced = next(
        (item for item in decisions if item["forced_revision"]),
        None,
    )
    if forced is None:
        raise RuntimeError(
            "No Progress Monitor forced revision occurred in the requested episodes."
        )

    selected = [("First decision", first), ("Forced revision", forced)]
    selected_ids = {id(first), id(forced)}
    contrasting = next(
        (
            item
            for item in decisions
            if id(item) not in selected_ids
            and (
                bool(item["counterfactual_explanation"]["found"])
                != bool(first["counterfactual_explanation"]["found"])
                or bool(item["deletion_test"]["action_changed"])
                != bool(first["deletion_test"]["action_changed"])
            )
        ),
        None,
    )
    if contrasting is None:
        contrasting = next(
            (item for item in decisions if id(item) not in selected_ids),
            None,
        )
    if contrasting is None:
        raise RuntimeError(
            "At least three explanation decisions are required for the report."
        )
    selected.append(("Contrasting decision", contrasting))
    return selected


def _write_example_chart(
    output_path: Path,
    decision: dict[str, Any],
    title: str,
) -> None:
    top_features = decision["shap_explanation"]["top_features"][:8]
    labels = [item["feature"] for item in top_features][::-1]
    values = [item["shap_value"] for item in top_features][::-1]
    colors = ["#2b8cbe" if value >= 0 else "#d7301f" for value in values]

    figure, axis = plt.subplots(figsize=(10, 5))
    axis.barh(labels, values, color=colors)
    axis.axvline(0, color="black", linewidth=0.8)
    axis.set_xlabel("SHAP value (impact on selected action Q-value)")
    axis.set_title(title)
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def _write_markdown(
    path: Path,
    selected: list[tuple[str, dict[str, Any]]],
    decisions: list[dict[str, Any]],
) -> tuple[int, int]:
    counterfactual_found = sum(
        bool(item["counterfactual_explanation"]["found"]) for item in decisions
    )
    deletion_changed = sum(
        bool(item["deletion_test"]["action_changed"]) for item in decisions
    )
    total = len(decisions)
    lines = [
        "# Explainability Examples from Real DQN Decisions",
        "",
        f"Evaluated {total} decisions over {len({item['episode'] for item in decisions})} episodes "
        "using the mixed seed-zero Double DQN checkpoint.",
        "",
    ]

    for chart_index, (label, item) in enumerate(selected, start=1):
        q_head = item["q_head_explanation"]
        shap = item["shap_explanation"]
        counterfactual = item["counterfactual_explanation"]
        deletion = item["deletion_test"]
        lines.extend(
            [
                f"## {chart_index}. {label}",
                "",
                f"Episode {item['episode']}, step {item['step']}; "
                f"executed action {item['executed_action']} "
                f"({item['action_description']}); "
                f"Progress Monitor forced revision: {item['forced_revision']}.",
                "",
                f"![Top eight SHAP features for example {chart_index}]"
                f"(fig_shap_example_{chart_index}.png)",
                "",
                "### Q-head contributions",
                "",
                "| Q head | Q-value |",
                "| --- | ---: |",
            ]
        )
        for head, values in q_head["head_contributions"].items():
            lines.append(f"| {head} | {values['q_value']:.6f} |")

        lines.extend(
            [
                "",
                "### Top five SHAP features",
                "",
                "| Feature | Observation value | SHAP value |",
                "| --- | ---: | ---: |",
            ]
        )
        for feature in shap["top_features"][:5]:
            lines.append(
                f"| {feature['feature']} | {feature['observation_value']:.6f} "
                f"| {feature['shap_value']:+.6f} |"
            )

        lines.extend(
            [
                "",
                "### Counterfactual",
                "",
                counterfactual["message"],
                "",
                "### Deletion result",
                "",
                "| Result | Value |",
                "| --- | --- |",
                f"| action_changed | {deletion['action_changed']} |",
                f"| features_ablated | {deletion['features_ablated']} |",
                f"| original_q_value | {deletion['original_q_value']:.6f} |",
                f"| ablated_q_value | {deletion['ablated_q_value']:.6f} |",
                "",
                "### Natural-language explanation",
                "",
                item["text"],
                "",
            ]
        )
        _write_example_chart(
            path.parent / f"fig_shap_example_{chart_index}.png",
            item,
            f"Example {chart_index}: {item['action_description']}",
        )

    lines.extend(
        [
            "## Aggregate results",
            "",
            f"Counterfactual found in **{counterfactual_found}/{total} decisions "
            f"({counterfactual_found / total * 100:.1f}%)**.",
            f"Deletion changed the action in **{deletion_changed}/{total} decisions "
            f"({deletion_changed / total * 100:.1f}%)**.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")
    return counterfactual_found, deletion_changed


def export_examples(episodes: int) -> Path:
    repository_root = Path(__file__).resolve().parents[1]
    checkpoint_path = (
        repository_root / "results" / "m3" / "checkpoints" / CHECKPOINT_NAME
    )
    qlog_path = (
        repository_root
        / "results"
        / "m3"
        / "q_logs"
        / f"{Path(CHECKPOINT_NAME).stem}.npz"
    )
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"DQN checkpoint not found: {checkpoint_path}")
    if not qlog_path.is_file():
        raise FileNotFoundError(f"DQN Q-log not found: {qlog_path}")

    env = MainLearningEnv()
    agent = DoubleDQNAgent.load(str(checkpoint_path), env=env, device="cpu")
    policy = DQNPolicy(agent)
    with np.load(qlog_path) as data:
        if "obs" not in data.files:
            raise ValueError(f"Q-log does not contain 'obs': {qlog_path}")
        background = data["obs"][:32].astype(np.float32, copy=True)

    shap_explainer = ShapActionExplainer(
        agent,
        env.feature_names,
        background,
    )
    counterfactual_explainer = CounterfactualExplainer(
        agent,
        env.feature_names,
        background,
    )
    decisions: list[dict[str, Any]] = []

    for episode_index in range(episodes):
        result = run_episode(
            MainLearningEnv(),
            policy,
            None,
            seed=TEST_SEED_BASE + episode_index,
            shap_explainer=shap_explainer,
            counterfactual_explainer=counterfactual_explainer,
            run_deletion_test=True,
        )
        for message in result["blackboard_trace"]:
            if message["kind"] != "explanation":
                continue
            payload = dict(message["payload"])
            payload.pop("decision_observation", None)
            payload.pop("action_mask", None)
            required = (
                "q_head_explanation",
                "shap_explanation",
                "counterfactual_explanation",
                "deletion_test",
            )
            if any(payload.get(key) is None for key in required):
                raise RuntimeError(
                    f"Decision explanation is incomplete in episode {episode_index + 1}, "
                    f"step {payload.get('step')}."
                )
            payload["episode"] = episode_index + 1
            decisions.append(payload)

    shap_explainer.close()
    output_dir = repository_root / "results" / "m6"
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "xai_examples.json"
    json_path.write_text(json.dumps(decisions, indent=2), encoding="utf-8")

    summary_path = output_dir / "xai_deletion_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "episode",
                "step",
                "action",
                "forced_revision",
                "counterfactual_found",
                "deletion_action_changed",
            ],
        )
        writer.writeheader()
        for item in decisions:
            writer.writerow(
                {
                    "episode": item["episode"],
                    "step": item["step"],
                    "action": item["executed_action"],
                    "forced_revision": item["forced_revision"],
                    "counterfactual_found": item["counterfactual_explanation"]["found"],
                    "deletion_action_changed": item["deletion_test"]["action_changed"],
                }
            )

    selected = _select_examples(decisions)
    _write_markdown(output_dir / "xai_examples.md", selected, decisions)
    return output_dir


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=10)
    args = parser.parse_args(argv)
    if args.episodes < 1:
        parser.error("--episodes must be at least 1")
    output_dir = export_examples(args.episodes)
    print(f"XAI examples written to {output_dir}")


if __name__ == "__main__":
    main()
