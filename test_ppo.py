import inspect
import json
import os

import numpy as np
import pytest

from src.agents.ppo import agent as ppo_agent, envs as ppo_envs, policy as ppo_policy
from src.agents.ppo.agent import PPOConfig, load_model, make_env, make_model, train_ppo
from src.agents.ppo.envs import MiscalibratedEnv, PPOTrainingEnv, RecordingEnv
from src.agents.ppo.policy import PPOPolicy
from src.environment import MainLearningEnv
from src.evaluation import RandomValidPolicy, evaluate_policy
from src.evaluation.metrics import run_episode

TINY = PPOConfig(steps=1024, n_steps=512, batch_size=64, n_epochs=2)


@pytest.fixture(scope="module")
def model():
    return make_model(TINY, make_env(), seed=0)


def test_initialization_and_dimensions(model):
    assert model.observation_space.shape == (63,)
    assert model.action_space.n == 80
    assert model.__class__.__name__ == "MaskablePPO"


def test_training_env_exposes_true_mask():
    env = make_env()
    obs, info = env.reset()
    m = env.action_masks()
    assert m.dtype == bool and m.shape == (80,) and m.any()
    assert (m == info["action_mask"]).all()
    assert not m.all()          # prerequisites lock some topics at the start


def test_masked_prediction_never_invalid(model):
    env = MainLearningEnv()
    pol = PPOPolicy(model, deterministic=False)
    for seed in range(5):
        obs, info = env.reset(seed=seed)
        for _ in range(30):
            a = pol.predict(obs, info["action_mask"])
            assert info["action_mask"][a]
            obs, r, te, tr, info = env.step(a)
            assert not info["prereq_violation"]
            if te or tr:
                break


def test_deterministic_prediction_repeatable(model):
    env = MainLearningEnv()
    obs, info = env.reset(seed=3)
    pol = PPOPolicy(model, deterministic=True)
    assert len({pol.predict(obs, info["action_mask"]) for _ in range(5)}) == 1


def test_save_load_roundtrip(model, tmp_path):
    p = str(tmp_path / "m.zip")
    model.save(p)
    m2 = load_model(p)
    env = MainLearningEnv()
    obs, info = env.reset(seed=1)
    a1 = PPOPolicy(model).predict(obs, info["action_mask"])
    a2 = PPOPolicy(m2).predict(obs, info["action_mask"])
    assert a1 == a2


def test_policy_compatible_with_member2_evaluator(model):
    s = evaluate_policy(lambda: PPOPolicy(model), n_episodes=2)
    assert set(s) >= {"cumulative_reward", "learning_gain", "steps_to_mastery", "prereq_violation_rate",
                      "frustration_rate", "mastery_reach_rate"}
    assert s["prereq_violation_rate"][0] == 0.0


def test_recording_env_matches_member2_metrics(model):
    a = run_episode(PPOPolicy(model), seed=30001, env=MainLearningEnv())
    b = run_episode(PPOPolicy(model), seed=30001, env=RecordingEnv())
    assert a == b


def test_multi_seed_training_runs_and_resumes(tmp_path):
    out = str(tmp_path)
    for seed in (0, 1):
        st = train_ppo(TINY, seed, f"t{seed}", out_dir=out, milestones=[512])
        assert st["done"] and os.path.exists(f"{out}/checkpoints/ppo_t{seed}_final.zip")
        assert os.path.exists(f"{out}/checkpoints/ppo_t{seed}_step512.zip")
        assert os.path.getsize(f"{out}/logs/ppo_train_t{seed}.csv") > 50
    # time-budget stop + resume
    cfg = PPOConfig(steps=1536, n_steps=512, batch_size=64, n_epochs=1)
    st = train_ppo(cfg, 0, "r", out_dir=out, time_budget=0.0)
    assert not st["done"] and st["timesteps"] == 512
    assert train_ppo(cfg, 0, "r", out_dir=out)["done"]


def test_unmasked_condition_really_unmasked(model):
    pol = PPOPolicy(model, use_mask=False)
    seen = []
    class Spy:
        def predict(self, obs, action_masks=None, deterministic=True):
            seen.append(action_masks)
            return np.array([0]), None
    PPOPolicy(Spy(), use_mask=False).predict(np.zeros(63, np.float32), np.zeros(80, bool))
    assert seen == [None]                   # the mask is not forwarded
    env = MainLearningEnv()
    obs, info = env.reset(seed=0)
    locked = int(np.flatnonzero(~info["action_mask"])[0])
    _, r, _, _, info = env.step(locked)     # the environment itself is unchanged: invalid choice is penalised
    assert info["prereq_violation"] and info["weighted_components"]["prereq_penalty"] == -1.0


def test_unmasked_training_config_disables_masking(tmp_path):
    cfg = PPOConfig(steps=512, n_steps=512, batch_size=64, n_epochs=1, use_masking=False)
    st = train_ppo(cfg, 0, "nm", out_dir=str(tmp_path))
    assert st["done"]


def test_no_forgetting_configuration():
    env = MainLearningEnv(forgetting=False)
    env.reset(seed=0)
    assert env.forgetting is False and np.all(env.tracer.forget_k == 0.0)
    assert env.student.forgetting is False if hasattr(env.student, "forgetting") else True
    rng = np.random.default_rng(0)
    for _ in range(60):
        _, _, te, tr, info = env.step(int(rng.choice(np.flatnonzero(env.action_masks()))))
        assert not info["hidden"]["forgotten_topics"]
        if te or tr:
            break


def test_no_hidden_state_leakage():
    env = MainLearningEnv()
    obs, _ = env.reset(seed=5)
    env.student.mastery[:] = np.random.default_rng(1).random(env.n_topics)   # change ONLY hidden truth
    assert np.array_equal(env._observation(), obs)
    import ast
    for mod in (ppo_agent, ppo_policy):          # no CODE (docstrings excluded) in the PPO modules touches "hidden"
        tree = ast.parse(inspect.getsource(mod))
        docs = {id(n.body[0].value) for n in ast.walk(tree)
                if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef)) and n.body
                and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant)}
        used = [n for n in ast.walk(tree) if isinstance(n, ast.Constant) and n.value == "hidden" and id(n) not in docs]
        assert not used
    assert list(inspect.signature(PPOPolicy.predict).parameters) == ["self", "obs", "mask"]


def test_miscalibrated_env_separates_simulator_and_tracer():
    nominal = MainLearningEnv()
    sim = MiscalibratedEnv(sim_scale={"learn": 0.3})
    tr = MiscalibratedEnv(tracer_scale={"learn": 0.3})
    nominal.reset(seed=2), sim.reset(seed=2), tr.reset(seed=2)
    assert np.allclose(sim.tracer.learn_k, nominal.tracer.learn_k)                 # belief untouched
    assert sim.student.p.learn_rate > nominal.student.p.learn_rate if hasattr(sim.student, "p") else True
    assert np.all(tr.tracer.learn_k > nominal.tracer.learn_k)                      # belief changed
    assert np.isclose(tr.student.mastery, nominal.student.mastery).all()          # true student identical
    assert nominal.population == MainLearningEnv().population                      # no persistent mutation
