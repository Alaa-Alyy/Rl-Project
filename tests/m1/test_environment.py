"""Main 20-topic Gymnasium environment."""
import numpy as np
import pytest
import gymnasium as gym
from gymnasium.utils.env_checker import check_env

from src.environment import MainLearningEnv, MAIN_CURRICULUM
from src.environment.encoding import LESSON, EASY


def test_dimensions():
    env = MainLearningEnv()
    assert env.n_topics == 20 and MAIN_CURRICULUM.n_topics == 20
    assert env.action_space.n == 80
    assert env.observation_space.shape == (63,)          # 3N + 3
    assert len(env.feature_names) == 63
    assert env.horizon == 60 and env.gamma == 0.95
    full = MainLearningEnv(obs_mode="full")
    assert full.observation_space.shape == (106,)        # 5N + 6
    assert len(full.feature_names) == 106


@pytest.mark.parametrize("mode", ["compact", "full"])
def test_gymnasium_checker(mode):
    check_env(MainLearningEnv(obs_mode=mode), skip_render_check=True)


def test_registered():
    env = gym.make("AdaptiveLearningPath-v0")
    obs, _ = env.reset(seed=0)
    assert obs.shape == (63,)


@pytest.mark.parametrize("mode", ["compact", "full"])
def test_observation_normalised(mode):
    env = MainLearningEnv(obs_mode=mode)
    rng = np.random.default_rng(0)
    for seed in range(5):
        obs, info = env.reset(seed=seed)
        env.validate_observation(obs)
        done = False
        while not done:
            obs, r, te, tr, info = env.step(int(rng.choice(np.flatnonzero(info["action_mask"]))))
            env.validate_observation(obs)
            assert obs.dtype == np.float32
            done = te or tr


def test_observation_has_no_hidden_information():
    """Two students with identical observable history get identical observations
    even when their hidden mastery differs."""
    env = MainLearningEnv()
    obs_a, _ = env.reset(seed=1, options={"profile": "fast"})
    obs_b, _ = env.reset(seed=2, options={"profile": "slow"})
    assert np.allclose(obs_a, obs_b)            # same population prior, no answers yet


def test_horizon_truncation():
    env = MainLearningEnv()
    obs, info = env.reset(seed=0)
    for t in range(60):
        obs, r, te, tr, info = env.step(0)
    assert tr and not te and info["terminated_reason"] == "horizon"


def test_full_mastery_termination():
    env = MainLearningEnv(profile={"initial_mastery": 0.6, "randomize": False})
    env.reset(seed=0)
    env.student.mastery[:] = 0.99
    _, _, te, tr, info = env.step(0)
    assert te and not tr and info["terminated_reason"] == "all_mastered"


def test_reproducible_seeds():
    def roll(seed):
        env = MainLearningEnv()
        obs, info = env.reset(seed=seed)
        out = [obs]
        rng = np.random.default_rng(0)
        for _ in range(30):
            obs, r, *_ , info = env.step(int(rng.choice(np.flatnonzero(info["action_mask"]))))
            out.append(obs)
            out.append(np.array([r]))
        return np.concatenate(out)
    assert np.array_equal(roll(3), roll(3))
    assert not np.array_equal(roll(3), roll(4))


def test_info_contains_team_fields():
    env = MainLearningEnv()
    _, info = env.reset(seed=0)
    _, r, _, _, info = env.step(EASY)
    for key in ("action_mask", "reward_components", "weighted_components", "estimated_mastery",
                "action_description", "hidden", "alerts"):
        assert key in info
    bb = env.blackboard(info, r)
    import json
    assert json.loads(json.dumps(bb.as_dict()))["curriculum"]["candidate_topics"] == bb.curriculum.candidate_topics
    assert bb.recommendation.action_id == EASY
    assert bb.explanation.topic_name == "Addition Whole Numbers"
    assert abs(sum(bb.progress.weighted_components.values()) - r) < 1e-9


def test_mastery_updates_and_estimate_tracks_truth():
    env = MainLearningEnv(profile="average")
    errs = []
    for seed in range(5):
        _, info = env.reset(seed=seed)
        start = env.student.mastery[0]
        for _ in range(15):
            _, _, _, _, info = env.step(LESSON if env.tracer.p[0] < 0.3 else EASY)
        assert env.student.mastery[0] > start
        errs.append(abs(env.tracer.p[0] - env.student.mastery[0]))
    assert np.mean(errs) < 0.2


def test_tracer_initial_mastery_prior_is_validation_calibrated_default():
    env = MainLearningEnv()
    env.reset(seed=2026)
    assert env.cfg.tracer_initial_mastery_prior == pytest.approx(0.55)
    assert env.tracer.initial_mastery_prior == pytest.approx(0.55)
    assert np.allclose(env.tracer.p, 0.55)


def test_tracer_rejects_invalid_initial_mastery_prior():
    env = MainLearningEnv()
    env.cfg.tracer_initial_mastery_prior = 1.1
    with pytest.raises(ValueError, match="initial_mastery_prior"):
        env.reset(seed=0)


def test_no_forgetting_ablation_preserves_unpractised_tracer_belief():
    env = MainLearningEnv(profile="average", forgetting=False)
    env.reset(seed=8)
    tracer = env.tracer
    tracer.belief[0] = tracer._point_mass(1.0)
    tracer.last_practice[0] = 0
    tracer.t = 20
    tracer._refresh()
    tracer.update(1, LESSON, None)
    assert tracer.p[0] == 1.0
    assert not env.student.forgetting


def test_knowledge_tracer_forgetting_uses_per_topic_parameters():
    from src.environment.student_model import KnowledgeTracer
    pop = {"prior": 0.2, "learn": 0.1, "slip": 0.1, "guess": 0.1, "forget": 0.01,
           "ability_sd": 1.0}
    per_topic = {
        "a": {"prior": 0.2, "learn": 0.1, "slip": 0.1, "guess": 0.1, "forget": 0.0},
        "b": {"prior": 0.7, "learn": 0.1, "slip": 0.1, "guess": 0.1, "forget": 0.9},
    }
    tracer = KnowledgeTracer(2, pop, topic_names=["a", "b"], per_topic_params=per_topic,
                             initial_mastery_prior=0.5)
    tracer.belief[0] = tracer._point_mass(0.0)
    tracer.belief[1] = tracer._point_mass(0.9)
    tracer.last_practice[:] = [0, 0]
    tracer.t = 2
    before = tracer.belief[1].copy()
    grid = tracer.GRID
    prior = tracer.prior_k[1]
    mapped = np.where(grid > prior, prior + (grid - prior) * (1 - 0.20), grid)
    hazard = tracer.forget_k[1] * (1 - np.exp(-2 / tracer.stability[1]))
    expected = tracer._push(before, mapped, hazard)
    tracer.update(0, LESSON, None)
    assert np.allclose(tracer.belief[1], expected)
