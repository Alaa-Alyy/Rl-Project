from src.xai.explanation_agent import ExplanationAgent


def test_explanation_includes_q_head_contributions():
    agent = ExplanationAgent()

    q_heads = {
        "head_contributions": {
            "mastery_gain": {"q_value": 1.2, "impact": "positive"},
            "challenge_fit": {"q_value": -0.2, "impact": "negative"},
            "time_cost": {"q_value": -0.1, "impact": "negative"},
        }
    }

    text = agent.explain(
        "Hard practice on Addition Whole Numbers",
        ["Low recent accuracy"],
        recommended_action=2,
        executed_action=2,
        q_head_explanation=q_heads,
    )

    assert "Hard practice" in text
    assert "mastery gain" in text
    assert "challenge fit" in text
    assert "time cost" in text
    assert "Low recent accuracy" in text


def test_explanation_reports_forced_revision():
    agent = ExplanationAgent()

    text = agent.explain(
        "Revision on Addition Whole Numbers",
        ["Student needs revision"],
        recommended_action=2,
        executed_action=3,
        forced_revision=True,
    )

    assert "executed learning activity" in text
    assert "overrode the policy recommendation" in text
    assert "forced a revision" in text


def test_explanation_supports_policies_without_q_heads():
    agent = ExplanationAgent()

    text = agent.explain(
        "Lesson on Fractions",
        [],
        recommended_action=4,
        executed_action=4,
    )

    assert "Lesson on Fractions" in text
    assert "Q-head decomposition was not available" in text


def test_explanation_does_not_require_hidden_state():
    agent = ExplanationAgent()

    text = agent.explain(
        "Easy practice on Integers",
        [],
    )

    assert "Easy practice" in text
    assert "true_mastery" not in text
