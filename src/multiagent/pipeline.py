
"""Connect the environment, assessment, curriculum, policy, monitor, and XAI stages."""
from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Sequence

import numpy as np

from src.multiagent.blackboard import Blackboard
from src.multiagent.config import DEFAULT_MULTIAGENT_CONFIG, MultiAgentConfig
from src.multiagent.progress_monitor import ProgressMonitor
from src.xai.explanation_agent import ExplanationAgent


def _read_q_values(policy: Any, observation: np.ndarray, mask: np.ndarray) -> Any:
    """Return policy Q-values when the selected policy exposes them."""
    q_method = getattr(policy, "q_values", None)
    if callable(q_method):
        return q_method(observation, mask)

    agent = getattr(policy, "agent", None)
    q_method = getattr(agent, "q_values", None)
    if callable(q_method):
        return q_method(observation, mask)

    return None


def _read_q_heads(policy: Any, observation: np.ndarray) -> Any:
    """Return reward-head Q-values when the selected policy exposes them."""
    method = getattr(policy, "q_head_values", None)
    if not callable(method):
        method = getattr(getattr(policy, "agent", None), "q_head_values", None)

    return method(observation) if callable(method) else None


def _json_values(values: Any) -> Any:
    """Convert optional array-like values to finite JSON-safe values."""
    if values is None:
        return None

    array = np.asarray(values)

    if array.ndim == 0:
        value = float(array)
        return value if np.isfinite(value) else None

    return [
        float(value) if np.isfinite(value) else None
        for value in array.reshape(-1)
    ]


def _get_policy_agent(policy: Any) -> Any:
    """Return the underlying agent when a policy wrapper exposes one."""
    return getattr(policy, "agent", policy)


def run_episode(
    env: Any,
    policy: Any,
    profile: Optional[str],
    seed: int,
    use_monitor: bool = True,
    explanation_agent: Optional[Callable[[str, Sequence[str]], str]] = None,
    monitor_config: MultiAgentConfig = DEFAULT_MULTIAGENT_CONFIG,
    q_head_explainer: Any = None,
    shap_explainer: Any = None,
    counterfactual_explainer: Any = None,
    run_deletion_test: bool = False,
) -> Dict[str, Any]:
    """Run one student episode and return metrics plus the shared blackboard trace.

    The legacy explanation_agent callback remains supported.
    Q-head explanations are enabled automatically for compatible DQN policies.
    SHAP and counterfactual explanations are optional.
    Deletion testing can be enabled separately for evaluation.
    """
    obs, info = env.reset(seed=seed, options={"profile": profile})

    policy_reset = getattr(policy, "reset", None)
    if callable(policy_reset):
        policy_reset()

    # Create a Q-head explainer automatically when the policy supports DQN heads.
    if q_head_explainer is None:
        agent = _get_policy_agent(policy)

        if callable(getattr(agent, "q_head_values", None)) and callable(
            getattr(agent, "q_values", None)
        ):
            from src.xai.q_head_explainer import QHeadExplainer

            q_head_explainer = QHeadExplainer(agent)

    default_explainer = ExplanationAgent()

    blackboard = Blackboard()

    monitor = ProgressMonitor(
        config=monitor_config,
        enable_forced_revision=use_monitor,
    )
    monitor.reset(info["estimated_mastery"])

    initial_mastery = np.asarray(
        env.initial_true_mastery,
        dtype=float,
    ).copy()

    initial_mean = float(initial_mastery.mean())
    steps_to_80 = 0 if initial_mean >= 0.8 else int(env.horizon)

    total_reward = 0.0
    violations = 0
    frustrations = 0
    forced_revisions = 0
    steps = 0

    final_mastery = initial_mastery.copy()

    # Observable mastery estimates only; used for the dashboard timeline.
    mastery_history = [
        np.asarray(info["estimated_mastery"], dtype=float).copy().tolist()
    ]

    done = False

    while not done:
        blackboard.begin_step()
        step_number = steps + 1

        # 1. Assessment: receive the student's previous answer.
        blackboard.post(
            "student_environment",
            "assessment_agent",
            "answer",
            {
                "step": step_number,
                "correct": info.get("correct"),
                "topic": info.get("topic"),
                "activity": info.get("activity"),
                "initial_state": steps == 0,
            },
        )

        snapshot = env.blackboard(info, total_reward)

        estimated_mastery = np.asarray(
            info["estimated_mastery"],
            dtype=float,
        )

        # 2. Assessment -> Curriculum: publish the observable knowledge state.
        blackboard.post(
            "assessment_agent",
            "curriculum_agent",
            "knowledge_state",
            {
                "step": step_number,
                "estimated_mastery": estimated_mastery.tolist(),
                "recent_accuracy": np.asarray(
                    info["recent_accuracy"]
                ).tolist(),
                "attempts": np.asarray(info["attempts"]).tolist(),
                "knowledge_gaps": snapshot.assessment.knowledge_gaps,
            },
        )

        # 3. Curriculum -> Recommendation: publish valid actions.
        mask = np.asarray(info["action_mask"], dtype=bool)

        blackboard.post(
            "curriculum_agent",
            "recommendation_agent",
            "action_mask",
            {
                "step": step_number,
                "mask": mask.tolist(),
                "candidate_topics": snapshot.curriculum.candidate_topics,
            },
        )

        # 4. Policy recommends an action.
        proposed_action = int(policy.predict(obs, mask))

        if not 0 <= proposed_action < mask.size or not mask[proposed_action]:
            raise ValueError(
                f"policy selected masked or out-of-range action {proposed_action}"
            )

        q_values = _read_q_values(policy, obs, mask)
        q_heads = _read_q_heads(policy, obs)

        # 5. Recommendation -> Progress Monitor.
        blackboard.post(
            "recommendation_agent",
            "progress_monitor",
            "action_and_q_values",
            {
                "step": step_number,
                "recommended_action": proposed_action,
                "q_values": _json_values(q_values),
                "q_heads": {
                    key: _json_values(value)
                    for key, value in q_heads.items()
                } if q_heads is not None else None,
                "action_mask": mask.tolist(),
            },
        )

        # The monitor may replace the policy recommendation.
        action, was_forced = monitor.override_action(
            proposed_action,
            obs,
            mask,
            env,
        )

        if not 0 <= action < mask.size or not mask[action]:
            raise ValueError(
                f"progress monitor selected masked or out-of-range action {action}"
            )

        if was_forced:
            monitor.mark_forced_revision()

        # Save the observable state BEFORE executing the selected action.
        # This is the state that SHAP must explain.
        decision_observation = np.asarray(
            obs,
            dtype=np.float32,
        ).copy()

        # 6. Execute the action in the environment.
        next_obs, reward, terminated, truncated, next_info = env.step(action)

        # Keep the estimated mastery trajectory separate from hidden evaluation state.
        mastery_history.append(
            np.asarray(next_info["estimated_mastery"], dtype=float).copy().tolist()
        )

        steps += 1
        total_reward += float(reward)

        violations += int(next_info["prereq_violation"])
        frustrations += int(next_info["frustrated"])
        forced_revisions += int(was_forced)

        # Hidden state is used only for final evaluation metrics, never for XAI.
        final_mastery = np.asarray(
            next_info["hidden"]["true_mastery"],
            dtype=float,
        ).copy()

        if (
            steps_to_80 == int(env.horizon)
            and float(final_mastery.mean()) >= 0.8
        ):
            steps_to_80 = steps

        monitor_info = {
            key: next_info[key]
            for key in (
                "alerts",
                "topic",
                "action_id",
                "reward_components",
                "weighted_components",
            )
            if key in next_info
        }

        progress = monitor.update(
            reward,
            monitor_info,
            next_info["estimated_mastery"],
        )

        # 7. Progress Monitor -> Explanation Agent.
        blackboard.post(
            "progress_monitor",
            "explanation_agent",
            "reward_and_alerts",
            {
                "step": step_number,
                **progress,
                "recommended_action": proposed_action,
                "executed_action": action,
                "forced_revision": was_forced,
                "decision_mask": mask.tolist(),
            },
        )

        description = next_info["action_description"]

        q_head_result = None
        shap_result = None
        counterfactual_result = None
        deletion_result = None

        # Explain the action that was ACTUALLY executed.
        if q_head_explainer is not None:
            q_head_result = q_head_explainer.explain(
                decision_observation,
                action,
            )

        # SHAP is optional and should normally be triggered on demand.
        if shap_explainer is not None:
            shap_result = shap_explainer.explain(
                decision_observation,
                action,
            )

        # Counterfactual analysis uses the same pre-action observation
        # and the same valid-action mask used for the original decision.
        if counterfactual_explainer is not None and shap_result is not None:
            top_features = shap_result.get("top_features", [])
            if top_features:
                counterfactual_result = counterfactual_explainer.explain(
                    decision_observation,
                    mask,
                    top_features,
                )

                # Deletion testing is optional because it is an evaluation
                # step, not required for every normal episode.
                if run_deletion_test:
                    deletion_result = counterfactual_explainer.deletion_test(
                        decision_observation,
                        mask,
                        top_features,
                    )

        # Preserve the original Member 5 callback API.
        if explanation_agent is not None:
            explanation = explanation_agent(
                description,
                progress["alerts"],
            )
        else:
            explanation = default_explainer.explain(
                description,
                progress["alerts"],
                recommended_action=proposed_action,
                executed_action=action,
                forced_revision=was_forced,
                q_head_explanation=q_head_result,
                shap_explanation=shap_result,
                counterfactual_explanation=counterfactual_result,
                deletion_test=deletion_result,
            )

        # 8. Explanation Agent -> Student Environment.
        blackboard.post(
            "explanation_agent",
            "student_environment",
            "explanation",
            {
                "step": step_number,
                "text": explanation,
                "action_description": description,
                "recommended_action": proposed_action,
                "executed_action": action,
                "forced_revision": was_forced,

                # Observable pre-action state used later by the UI for SHAP.
                "decision_observation": decision_observation.tolist(),
                "action_mask": mask.tolist(),

                "q_head_explanation": q_head_result,
                "shap_explanation": shap_result,
                "counterfactual_explanation": counterfactual_result,
                "deletion_test": deletion_result,
            },
        )

        obs, info = next_obs, next_info
        done = bool(terminated or truncated)

    denom = max(1e-6, 1.0 - initial_mean)

    return {
        "total_reward": float(total_reward),
        "cumulative_reward": float(total_reward),
        "steps_to_80_mastery": int(steps_to_80),
        "final_mastery": final_mastery.tolist(),
        "final_mastery_mean": float(final_mastery.mean()),
        "mastery_history": mastery_history,
        "learning_gain": float(
            (final_mastery.mean() - initial_mean) / denom
        ),
        "prereq_violation_rate": violations / max(steps, 1),
        "frustration_rate": frustrations / max(steps, 1),
        "forced_revisions": forced_revisions,
        "steps": steps,
        "blackboard_trace": blackboard.trace.copy(),
    }
