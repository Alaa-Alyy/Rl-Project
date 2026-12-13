from pathlib import Path

import numpy as np

from src.agents.dqn.agent import DoubleDQNAgent
from src.environment.gymnasium_env import MainLearningEnv
from src.xai.shap_explainer import ShapActionExplainer


ROOT = Path(__file__).resolve().parents[2]

CHECKPOINT = (
    ROOT / "results" / "m3" / "checkpoints" /
    "dqn_mixed_seed0_lr0.0001_eps0.5_tau0.005_n3_demo300_b256.pt"
)

Q_LOG = (
    ROOT / "results" / "m3" / "q_logs" /
    "dqn_mixed_seed0_lr0.0001_eps0.5_tau0.005_n3_demo300_b256.npz"
)


def test_shap_explainer_on_trained_dqn():
    assert CHECKPOINT.exists(), f"Missing checkpoint: {CHECKPOINT}"
    assert Q_LOG.exists(), f"Missing Q-log: {Q_LOG}"

    with np.load(Q_LOG) as data:
        observations = data["obs"].astype(np.float32)
        masks = data["mask"].astype(bool)

    assert observations.ndim == 2
    assert masks.ndim == 2
    assert observations.shape[0] == masks.shape[0]
    assert observations.shape[1] == 63
    assert masks.shape[1] == 80

    env = MainLearningEnv()
    feature_names = env.feature_names

    assert len(feature_names) == observations.shape[1]

    agent = DoubleDQNAgent.load(
        str(CHECKPOINT),
        env=env,
        device="cpu",
    )

    sample_index = 0
    observation = observations[sample_index]
    action_mask = masks[sample_index]

    assert action_mask.any(), "No valid actions in selected observation"

    masked_q_values = agent.q_values(observation, action_mask)
    action_id = int(np.argmax(masked_q_values))

    explainer = ShapActionExplainer(
        agent=agent,
        feature_names=feature_names,
        background_observations=observations[:32],
        max_background=32,
    )

    try:
        result = explainer.explain(
            observation=observation,
            action_id=action_id,
            top_k=10,
        )

        assert result["action_id"] == action_id
        assert result["feature_count"] == 63
        assert len(result["shap_values"]) == 63
        assert len(result["top_features"]) == 10

        assert np.isfinite(result["shap_values"]).all()
        assert np.isfinite(result["q_value"])
        assert np.isfinite(result["base_value"])

        expected_q = float(masked_q_values[action_id])

        assert np.isclose(
            result["q_value"],
            expected_q,
            rtol=1e-4,
            atol=1e-5,
        ), (
            f"SHAP model Q-value {result['q_value']} "
            f"does not match DQN Q-value {expected_q}"
        )

        print("\n========== SHAP SMOKE TEST ==========")
        print("Checkpoint:", CHECKPOINT.name)
        print("Observation shape:", observation.shape)
        print("Selected action:", action_id)
        print("Action description:", env.describe_action(action_id))
        print("Q-value:", result["q_value"])
        print("Base value:", result["base_value"])
        print("\nTop 10 influential features:")

        for item in result["top_features"]:
            print(
                f"{item['feature']}: "
                f"SHAP={item['shap_value']:.6f}, "
                f"impact={item['impact']}"
            )

        print("\nSHAP values count:", len(result["shap_values"]))
        print("====================================\n")

    finally:
        explainer.close()


if __name__ == "__main__":
    test_shap_explainer_on_trained_dqn()
    print("SHAP integration test: PASSED")
