import numpy as np
import pytest

from src.xai.counterfactual_explainer import CounterfactualExplainer


class DummyAgent:
    """Deterministic agent whose preferred action depends on feature_x."""

    def q_values(self, observation, action_mask):
        x = float(observation[0])
        values = np.array([x, 0.35, 100.0], dtype=np.float64)
        values[~np.asarray(action_mask, dtype=bool)] = -np.inf
        return values


@pytest.fixture
def setup_explainer():
    names = ["feature_x", "feature_y"]
    background = np.array(
        [
            [0.6, 0.4],
            [0.7, 0.5],
            [0.8, 0.6],
        ],
        dtype=np.float32,
    )
    explainer = CounterfactualExplainer(
        DummyAgent(),
        names,
        background,
    )
    observation = np.array([0.1, 0.5], dtype=np.float32)
    mask = np.array([True, True, False])
    top_features = [
        {"feature": "feature_x", "shap_value": -0.4},
        {"feature": "feature_y", "shap_value": 0.1},
    ]
    return explainer, observation, mask, top_features


def test_counterfactual_finds_action_change(setup_explainer):
    explainer, obs, mask, features = setup_explainer

    result = explainer.explain(obs, mask, features)

    assert result["found"] is True
    assert result["original_action"] == 1
    assert result["counterfactual_action"] == 0
    assert result["feature_change"]["feature"] == "feature_x"
    assert result["feature_change"]["counterfactual_value"] > obs[0]


def test_deletion_test_detects_action_change(setup_explainer):
    explainer, obs, mask, features = setup_explainer

    result = explainer.deletion_test(
        obs,
        mask,
        features,
        top_k=1,
    )

    assert result["original_action"] == 1
    assert result["ablated_action"] == 0
    assert result["action_changed"] is True
    assert result["features_ablated"] == 1


def test_masked_actions_are_never_selected(setup_explainer):
    explainer, obs, mask, features = setup_explainer

    result = explainer.explain(obs, mask, features)

    assert result["original_action"] in np.flatnonzero(mask)
    if result["found"]:
        assert result["counterfactual_action"] in np.flatnonzero(mask)


def test_invalid_observation_is_rejected(setup_explainer):
    explainer, obs, mask, features = setup_explainer
    invalid = np.array([1.5, 0.5], dtype=np.float32)

    with pytest.raises(ValueError):
        explainer.explain(invalid, mask, features)
