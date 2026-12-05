"""Sanity-checks the DP solver on a tiny hand-worked MDP, then checks that
tabular Q-learning trained on StudentEnv's step() (no access to P/R) closes
most of the gap between a random policy and the exact DP-optimal policy."""

import numpy as np

from src.algorithms import evaluate_tabular_policy, train_q_learning, value_iteration
from src.environment import StudentEnv


def test_value_iteration_on_a_hand_worked_two_state_chain():
    # state 0 -> state 1 (reward 1), state 1 absorbing (reward 0). gamma=0.9.
    P = np.zeros((2, 1, 2))
    R = np.zeros((2, 1, 2))
    P[0, 0, 1] = 1.0
    R[0, 0, 1] = 1.0
    P[1, 0, 1] = 1.0
    V, policy = value_iteration(P, R, gamma=0.9)
    assert np.isclose(V[1], 0.0)
    assert np.isclose(V[0], 1.0)


def test_q_learning_closes_most_of_the_gap_to_dp_optimal():
    env = StudentEnv("average", seed=0)
    P, R = env.get_model()
    _, dp_policy = value_iteration(P, R, gamma=0.95)
    dp_return = evaluate_tabular_policy(env, dp_policy, n_episodes=300, seed=1)

    rng = np.random.default_rng(0)
    random_policy = rng.integers(0, env.n_actions, size=env.n_states)
    random_return = evaluate_tabular_policy(env, random_policy, n_episodes=300, seed=1)

    _, ql_policy = train_q_learning(env, episodes=8000, alpha=0.2, epsilon_end=0.02, seed=0)
    ql_return = evaluate_tabular_policy(env, ql_policy, n_episodes=300, seed=1)

    assert dp_return > random_return                      # DP is the best policy possible
    midpoint = (dp_return + random_return) / 2
    assert ql_return > midpoint                            # Q-learning is clearly better than chance
    assert abs(ql_return - dp_return) < 10                 # and in the same ballpark as optimal
