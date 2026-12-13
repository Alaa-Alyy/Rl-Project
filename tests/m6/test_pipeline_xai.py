from pathlib import Path
import math

import pytest

from src.agents.dqn.agent import DoubleDQNAgent
from src.agents.dqn.policy import DQNPolicy
from src.environment import MainLearningEnv
from src.multiagent.pipeline import run_episode


def test_dqn_pipeline_includes_explanation_for_executed_action():
    checkpoint = (
        Path(__file__).resolve().parents[2]
        / "results"
        / "m3"
        / "checkpoints"
        / "dqn_mixed_seed0_lr0.0001_eps0.5_tau0.005_n3_demo300_b256.pt"
    )
    if not checkpoint.exists():
        pytest.skip("Member 3 mixed seed-zero checkpoint is not available")

    env = MainLearningEnv()
    agent = DoubleDQNAgent.load(str(checkpoint), device="cpu")
    policy = DQNPolicy(agent)

    result = run_episode(
        env,
        policy,
        "slow",
        seed=11,
        use_monitor=True,
    )

    assert result["steps"] == 60

    trace = result["blackboard_trace"]
    assert len(trace) == result["steps"] * 6

    for offset in range(0, len(trace), 6):
        messages = trace[offset:offset + 6]

        explanation_message = messages[5]
        assert explanation_message["kind"] == "explanation"

        payload = explanation_message["payload"]

        executed_action = payload["executed_action"]
        recommended_action = payload["recommended_action"]

        q_explanation = payload["q_head_explanation"]
        assert q_explanation is not None
        assert q_explanation["action_id"] == executed_action
        assert q_explanation["head_contributions"]

        assert isinstance(payload["text"], str)
        assert "value decomposition" in payload["text"]

        assert isinstance(recommended_action, int)
        assert isinstance(executed_action, int)

        decision_observation = payload["decision_observation"]
        assert isinstance(decision_observation, list)
        assert len(decision_observation) == 63
        assert all(
            isinstance(value, (int, float))
            and math.isfinite(value)
            for value in decision_observation
        )

        decision_mask = messages[4]["payload"]["decision_mask"]
        assert decision_mask[executed_action] is True

def test_dqn_pipeline_explains_monitor_overridden_action(monkeypatch):
    """The XAI explanation must target the action executed by the monitor."""
    checkpoint = (
        Path(__file__).resolve().parents[2]
        / "results"
        / "m3"
        / "checkpoints"
        / "dqn_mixed_seed0_lr0.0001_eps0.5_tau0.005_n3_demo300_b256.pt"
    )
    if not checkpoint.exists():
        pytest.skip("Member 3 mixed seed-zero checkpoint is not available")

    forced_steps = []

    def force_alternative_action(
        monitor,
        proposed_action,
        observation,
        mask,
        env,
    ):
        valid_actions = [
            index
            for index, is_valid in enumerate(mask)
            if is_valid
        ]

        alternative = next(
            (
                action
                for action in valid_actions
                if action != proposed_action
            ),
            None,
        )

        if alternative is None:
            return proposed_action, False

        forced_steps.append((proposed_action, alternative))
        return alternative, True

    monkeypatch.setattr(
        "src.multiagent.pipeline.ProgressMonitor.override_action",
        force_alternative_action,
    )

    env = MainLearningEnv()
    agent = DoubleDQNAgent.load(str(checkpoint), device="cpu")
    policy = DQNPolicy(agent)

    result = run_episode(
        env,
        policy,
        "slow",
        seed=11,
        use_monitor=True,
    )

    trace = result["blackboard_trace"]
    explanations = [
        message
        for message in trace
        if message["kind"] == "explanation"
    ]

    assert forced_steps, "The test did not trigger any monitor override."
    assert result["forced_revisions"] == len(forced_steps)

    overridden_payloads = [
        message["payload"]
        for message in explanations
        if message["payload"]["forced_revision"]
    ]

    assert len(overridden_payloads) == len(forced_steps)

    for payload in overridden_payloads:
        recommended = payload["recommended_action"]
        executed = payload["executed_action"]
        q_explanation = payload["q_head_explanation"]

        assert recommended != executed
        assert payload["forced_revision"] is True

        # The Q-head explanation must describe the executed action,
        # not the original policy recommendation.
        assert q_explanation["action_id"] == executed

        # The executed action must remain valid.
        assert payload["action_mask"][executed] is True
