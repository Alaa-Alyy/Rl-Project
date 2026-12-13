"""Unit and integration tests for Idea 19 (81-state MDP, DP, On/Off-Policy MC, Two-Agent, XAI)."""
from __future__ import annotations

import numpy as np

from src.idea19 import (
    Idea19StudentEnv,
    OffPolicyMCAgent,
    OnPolicyMCAgent,
    TwoAgentMCTutor,
    decode_state,
    encode_state,
    evaluate_tabular_agent,
    explain_tabular_decision,
    mc_prediction,
    policy_iteration,
    value_iteration,
)


def test_env_model_and_encoding():
    env = Idea19StudentEnv(profile="average", seed=0)
    assert env.n_states == 81
    assert env.n_actions == 12
    for s in (0, 17, 42, 80):
        assert encode_state(decode_state(s)) == s

    P, R = env.get_model()
    assert P.shape == (81, 12, 81)
    assert R.shape == (81, 12, 81)
    assert np.allclose(P.sum(axis=2), 1.0)
    # Terminal state is absorbing with 0 reward
    assert np.allclose(P[80, :, 80], 1.0)
    assert np.allclose(R[80, :, 80], 0.0)


def test_dp_value_and_policy_iteration_agree():
    env = Idea19StudentEnv(profile="average", seed=0)
    P, R = env.get_model()
    V_vi, Q_vi, pi_vi = value_iteration(P, R, gamma=0.95)
    V_pi, Q_pi, pi_pi = policy_iteration(P, R, gamma=0.95)
    assert np.allclose(V_vi, V_pi, atol=1e-5)
    assert np.array_equal(pi_vi, pi_pi)


def test_mc_prediction_and_onpolicy_control():
    env = Idea19StudentEnv(profile="fast", seed=1)
    P, R = env.get_model()
    V_star, _, pi_star = value_iteration(P, R, gamma=0.95)

    V_mc = mc_prediction(env, pi_star, n_episodes=400, gamma=0.95, first_visit=True, seed=1)
    assert abs(V_mc[0] - V_star[0]) < 8.0

    agent = OnPolicyMCAgent(epsilon=0.3, epsilon_end=0.05, seed=2)
    agent.train(env, n_episodes=800)
    res = evaluate_tabular_agent(env, lambda s: agent.select_action(s, greedy=True), n_episodes=50, seed=3)
    assert res["mean_return"] > 0.0


def test_offpolicy_mc_and_two_agent_and_xai():
    env = Idea19StudentEnv(profile="average", seed=4)
    P, R = env.get_model()
    _, _, pi_star = value_iteration(P, R, gamma=0.95)

    for variant in ("weighted_is", "ordinary_is", "naive"):
        off_agent = OffPolicyMCAgent(variant=variant, epsilon=0.25, seed=5)
        off_agent.train(env, n_episodes=300)
        assert off_agent.Q.shape == (81, 12)
        assert off_agent.N.sum() > 0

    team = TwoAgentMCTutor(seed=6)
    team.train(env, n_episodes=400)
    res = evaluate_tabular_agent(env, lambda s: team.select_action(s, greedy=True), n_episodes=40, seed=7)
    assert res["mean_return"] > -40.0

    agent = OnPolicyMCAgent(seed=8)
    agent.train(env, n_episodes=200)
    exp = explain_tabular_decision(0, agent.Q, agent.N, pi_star=pi_star)
    assert "rule_based_explanation" in exp
    assert "counterfactual_explanation" in exp
    assert exp["q_margin"] >= 0.0
