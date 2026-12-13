"""Integration tests for the Member 5 end-to-end episode loop."""
from pathlib import Path

import pytest

from src.agents.dqn.agent import DoubleDQNAgent
from src.agents.dqn.policy import DQNPolicy
from src.environment import MainLearningEnv
from src.evaluation.baselines import RandomValidPolicy
from src.multiagent.pipeline import run_episode


EXPECTED_KINDS = [
    "answer",
    "knowledge_state",
    "action_mask",
    "action_and_q_values",
    "reward_and_alerts",
    "explanation",
]


def _check_trace(result):
    """Check message order and that recommendations and executions obey each mask."""
    trace = result["blackboard_trace"]
    assert len(trace) == result["steps"] * len(EXPECTED_KINDS)
    for offset in range(0, len(trace), len(EXPECTED_KINDS)):
        messages = trace[offset : offset + len(EXPECTED_KINDS)]
        assert [message["kind"] for message in messages] == EXPECTED_KINDS
        mask = messages[2]["payload"]["mask"]
        recommendation = messages[3]["payload"]["recommended_action"]
        progress = messages[4]["payload"]
        assert mask[recommendation]
        assert mask[progress["executed_action"]]
        assert set(messages[0]) == {"from", "to", "kind", "payload"}


def test_random_valid_policy_runs_full_episode():
    """Run a complete 60-step episode with the Member 2 random valid policy."""
    env = MainLearningEnv()
    policy = RandomValidPolicy(seed=10)

    result = run_episode(env, policy, "fast", seed=10, use_monitor=False)

    assert result["steps"] == 60
    _check_trace(result)


def test_mixed_dqn_checkpoint_runs_full_episode():
    """Load Member 3's mixed seed-zero checkpoint and run it through the pipeline."""
    checkpoint = (
        Path(__file__).resolve().parents[2]
        / "results"
        / "m3"
        / "checkpoints"
        / "dqn_mixed_seed0_lr0.0001_eps0.5_tau0.005_n3_demo300_b256.pt"
    )
    if not checkpoint.exists():
        pytest.skip("Member 3 mixed seed-zero checkpoint is not available")
    agent = DoubleDQNAgent.load(str(checkpoint))
    policy = DQNPolicy(agent)

    result = run_episode(MainLearningEnv(), policy, "slow", seed=11)

    assert result["steps"] == 60
    _check_trace(result)


def test_mixed_ppo_checkpoint_runs_full_episode():
    """Load Member 4's mixed seed-zero checkpoint and run it through the pipeline."""
    pytest.importorskip("sb3_contrib")
    from sb3_contrib import MaskablePPO

    from src.agents.ppo.policy import PPOPolicy

    repository_root = Path(__file__).resolve().parents[2]
    checkpoints = sorted(
        (repository_root / "results" / "m4" / "checkpoints").glob(
            "ppo_mixed_seed0_*_final.zip"
        )
    )
    if not checkpoints:
        pytest.skip("Member 4 mixed seed-zero PPO checkpoint is not available")
    model = MaskablePPO.load(str(checkpoints[0]), device="cpu")
    policy = PPOPolicy(model, deterministic=True, use_mask=True)

    result = run_episode(MainLearningEnv(), policy, None, seed=12, use_monitor=True)

    assert result["steps"] == 60
    _check_trace(result)


def test_pipeline_monitor_disabled_reports_no_forced_revisions():
    """Do not force any actions when the progress-monitor ablation is disabled."""
    result = run_episode(
        MainLearningEnv(),
        RandomValidPolicy(seed=12),
        "slow",
        seed=12,
        use_monitor=False,
    )

    assert result["forced_revisions"] == 0
