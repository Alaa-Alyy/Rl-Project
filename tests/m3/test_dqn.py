import numpy as np
import pytest

torch = pytest.importorskip("torch")
from src.agents.dqn import HEAD_NAMES, reward_vector
from src.agents.dqn.agent import DoubleDQNAgent
from src.agents.dqn.buffer import ReplayBuffer
from src.agents.dqn.network import DecomposedQNetwork
from src.agents.dqn.policy import DQNPolicy
from src.environment import MainLearningEnv


def test_reward_vector_sums_to_env_reward():
    env = MainLearningEnv()
    obs, info = env.reset(seed=1)
    rng = np.random.default_rng(0)
    for _ in range(15):
        obs, r, te, tr, info = env.step(int(rng.choice(np.flatnonzero(info["action_mask"]))))
        assert sum(reward_vector(info)) == pytest.approx(r, abs=1e-6)


def test_heads_sum_to_total_q():
    net = DecomposedQNetwork(63, 80)
    x = torch.rand(4, 63)
    assert net.head_q(x).shape == (4, len(HEAD_NAMES), 80)
    assert torch.allclose(net(x), net.head_q(x).sum(1), atol=1e-5)


def test_predict_never_returns_masked_action():
    agent = DoubleDQNAgent(obs_dim=63, n_actions=80)
    rng = np.random.default_rng(0)
    for _ in range(50):
        mask = rng.random(80) < 0.2
        mask[rng.integers(80)] = True
        a, _ = agent.predict(rng.random(63).astype(np.float32), action_masks=mask)
        assert mask[a]


def test_short_training_save_load(tmp_path):
    env = MainLearningEnv()
    agent = DoubleDQNAgent(env, learning_starts=64, batch_size=32, target_update_interval=50, buffer_size=2000)
    agent.learn(300, log_path=str(tmp_path / "log.csv"), verbose=0)
    assert (tmp_path / "log.csv").exists()
    obs, info = env.reset(seed=3)
    agent.save(str(tmp_path / "m.pt"))
    loaded = DoubleDQNAgent.load(str(tmp_path / "m.pt"))
    assert np.allclose(agent.q_values(obs), loaded.q_values(obs), atol=1e-6)
    assert isinstance(DQNPolicy(loaded).predict(obs, info["action_mask"]), int)


def test_buffer_ring():
    b = ReplayBuffer(5, 3, 4, 3)
    for i in range(8):
        b.add(np.ones(3) * i, i % 4, np.zeros(3), np.ones(3), False, np.ones(4, bool))
    assert len(b) == 5 and b.sample(2)["obs"].shape == (2, 3)


def test_nstep_accumulator():
    from src.agents.dqn.buffer import NStepAccumulator
    acc = NStepAccumulator(3, 0.5)
    m = np.ones(4, bool)
    outs = []
    for i in range(4):  # rewards 1,2,3,4 ; terminal at the 4th step
        outs += acc.push(np.array([i]), i, [float(i + 1), 0, 0], np.array([i + 1]), i == 3, m)
    # first emitted: steps 0..2 -> R = 1 + .5*2 + .25*3 = 2.75, not done, disc .125, next obs 3
    assert outs[0][2][0] == 2.75 and outs[0][4] is False and outs[0][6] == 0.125 and outs[0][3][0] == 3
    # on termination the rest flush: 1..3 -> 2+1.5+1=4.5? (R=2+.5*3+.25*4) and 2..3, 3..3, all done
    assert outs[1][2][0] == 2 + 1.5 + 1 and outs[1][4] is True
    assert len(outs) == 4 and outs[3][2][0] == 4.0 and outs[3][6] == 0.5
