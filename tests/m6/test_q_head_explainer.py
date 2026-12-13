from pathlib import Path

import numpy as np

from src.agents.dqn.agent import DoubleDQNAgent
from src.environment.gymnasium_env import MainLearningEnv
from src.xai.q_head_explainer import QHeadExplainer


ROOT = Path(__file__).resolve().parents[2]

CHECKPOINT = (
    ROOT / "results" / "m3" / "checkpoints"
    / "dqn_mixed_seed0_lr0.0001_eps0.5_tau0.005_n3_demo300_b256.pt"
)

Q_LOG = (
    ROOT / "results" / "m3" / "q_logs"
    / "dqn_mixed_seed0_lr0.0001_eps0.5_tau0.005_n3_demo300_b256.npz"
)


def test_q_head_decomposition_on_trained_dqn():
    assert CHECKPOINT.exists()
    assert Q_LOG.exists()

    with np.load(Q_LOG) as data:
        observations = data["obs"].astype(np.float32)
        masks = data["mask"].astype(bool)

    env = MainLearningEnv()
    agent = DoubleDQNAgent.load(str(CHECKPOINT), env=env, device="cpu")

    observation = observations[0]
    action_mask = masks[0]

    assert action_mask.any()

    total_q_values = agent.q_values(observation, action_mask)
    action_id = int(np.argmax(total_q_values))

    explainer = QHeadExplainer(agent)
    result = explainer.explain(observation, action_id)

    assert result["action_id"] == action_id
    assert set(result["head_contributions"]) == {
        "mastery_gain",
        "challenge_fit",
        "time_cost",
    }

    assert np.isclose(
        result["total_q"],
        result["contribution_sum"],
        rtol=1e-4,
        atol=1e-5,
    )

    for contribution in result["head_contributions"].values():
        assert np.isfinite(contribution["q_value"])
        assert np.isfinite(contribution["reward_units"])

    print("\n========== Q-HEAD EXPLANATION ==========")
    print(f"Selected action: {action_id}")
    print(f"Total Q: {result['total_q']:.6f}")

    for name, values in result["head_contributions"].items():
        print(
            f"{name}: Q={values['q_value']:.6f}, "
            f"reward_units={values['reward_units']:.6f}, "
            f"impact={values['impact']}"
        )

    print(f"Sum of heads: {result['contribution_sum']:.6f}")
    print("========================================")


if __name__ == "__main__":
    test_q_head_decomposition_on_trained_dqn()
    print("Q-head integration test: PASSED")
