import numpy as np
import pytest

from src.environment import StudentEnv, aggregate_outcomes
from src.environment.discrete_env import Outcome


@pytest.fixture(params=["fast", "average", "slow_forgetful"])
def model(request):
    env = StudentEnv(request.param)
    return env, *env.get_model()


def test_shapes(model):
    env, P, R = model
    assert P.shape == R.shape == (env.n_states, env.n_actions, env.n_states)
    assert P.shape == (243, 15, 243)


def test_rows_sum_to_one_and_nonnegative(model):
    env, P, R = model
    assert np.all(P >= 0)
    assert np.allclose(P.sum(axis=2), 1.0, atol=1e-12)


def test_terminal_absorbing(model):
    env, P, R = model
    T = env.terminal_state
    assert np.all(P[T, :, T] == 1.0)
    assert np.all(R[T] == 0.0)


def test_completion_bonus_on_entering_terminal(model):
    env, P, R = model
    s = env.encode_state([2, 2, 2, 2, 1])
    a = env.encode_action(4, 2)
    if P[s, a, env.terminal_state] > 0:
        assert R[s, a, env.terminal_state] > 15


def test_step_consistent_with_model(model):
    """Every outcome step() can produce is listed in P with the same reward."""
    env, P, R = model
    rng = np.random.default_rng(0)
    for _ in range(300):
        s, a = int(rng.integers(env.n_states)), int(rng.integers(env.n_actions))
        env.reset(seed=int(rng.integers(1 << 30)), state=s)
        s2, r, _, _ = env.step(a)
        assert P[s, a, s2] > 0
        assert np.isclose(R[s, a, s2], r)


def test_aggregation_of_colliding_outcomes():
    outs = [Outcome(0.2, 5, 1.0, 0, 0, False, False), Outcome(0.3, 5, 3.0, 0, 0, False, False),
            Outcome(0.5, 7, -1.0, 0, 0, False, False)]
    agg = aggregate_outcomes(outs)
    assert np.isclose(agg[5][0], 0.5) and np.isclose(agg[5][1], (0.2 * 1 + 0.3 * 3) / 0.5)
    assert np.isclose(agg[7][0], 0.5) and np.isclose(agg[7][1], -1.0)


def test_get_model_returns_copies():
    env = StudentEnv()
    P, _ = env.get_model()
    P[:] = 0
    assert env.get_model()[0].sum() > 0


def test_optimal_policy_not_always_medium():
    """Diagnostic (not Member 2's DP): reward design must not make Medium optimal everywhere."""
    for prof in ("fast", "average", "slow_forgetful"):
        env = StudentEnv(prof)
        P, R = env.get_model()
        r = np.einsum("ijk,ijk->ij", P, R)
        V = np.zeros(env.n_states)
        for _ in range(2000):
            V = (r + 0.95 * P @ V).max(1)
        pi = (r + 0.95 * P @ V).argmax(1)
        diffs = {env.decode_action(a)[1] for s, a in enumerate(pi) if s != env.terminal_state}
        assert diffs != {1}, prof
