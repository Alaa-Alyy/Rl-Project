import numpy as np
import pytest

from src.environment import MainLearningEnv, StudentEnv, make_main_profile, TABULAR_PROFILES
from src.environment.student_model import StudentSimulator, sample_student
from src.environment.encoding import EASY


def mean_gain(profile, n=30):
    env = MainLearningEnv(profile=profile)
    gains = []
    for s in range(n):
        env.reset(seed=s)
        m0 = env.student.mastery.sum()
        for _ in range(30):
            env.step(0 if env.tracer.p[0] < 0.3 else EASY)
        gains.append(env.student.mastery.sum() - m0)
    return np.mean(gains)


def test_phase_one_profiles_exist_and_differ():
    for name in ("fast", "slow", "forgetful", "careless"):
        p = make_main_profile(name)
        assert 0 < p["learn_rate"] < 1
    assert make_main_profile("fast")["learn_rate"] > make_main_profile("slow")["learn_rate"]
    assert make_main_profile("forgetful")["forget_rate"] > make_main_profile("average")["forget_rate"]
    assert make_main_profile("careless")["slip"] > make_main_profile("average")["slip"]
    assert mean_gain("fast") > mean_gain("slow")


def test_careless_answers_worse_on_known_topic():
    rng = np.random.default_rng(0)
    acc = {}
    for name in ("average", "careless"):
        params = sample_student(make_main_profile(name), 20, rng, randomize=False)
        sim = StudentSimulator(params, [0.0] * 20, [()] * 20)
        sim.mastery[:] = 1.0
        acc[name] = sim.p_correct(0, EASY)
    assert acc["careless"] < acc["average"]


def test_custom_profile_without_core_changes():
    custom = {"learn_rate": 0.5, "forget_rate": 0.0, "mismatch_sensitivity": 0.2, "initial_mastery": 0.3,
              "slip": 0.05, "guess": 0.2, "ability": 1.0, "response_time": 0.5, "randomize": False}
    env = MainLearningEnv(profile=custom)
    _, info = env.reset(seed=0)
    assert info["profile"]["learn_rate"] == 0.5
    _, info = env.reset(seed=0, options={"profile": "slow"})
    assert info["profile"]["profile_name"] == "slow"
    with pytest.raises(KeyError):
        MainLearningEnv(profile={"learning_speed": 1}).reset(seed=0)
    with pytest.raises(ValueError):
        MainLearningEnv(profile={"slip": 0.6, "guess": 0.5}).reset(seed=0)


def test_tabular_profiles():
    assert set(TABULAR_PROFILES) == {"fast", "average", "slow_forgetful"}
    fast, slow = StudentEnv("fast"), StudentEnv("slow_forgetful")
    levels = [0] * fast.n_topics
    state = fast.encode_state(levels)
    assert fast.n_topics == 5
    assert fast.decode_state(state) == levels
    assert fast.learn_probability(levels, 0, 0) > slow.learn_probability(levels, 0, 0)
    custom = StudentEnv({"learn_rate": 0.9, "forget_rate": 0.1})
    assert custom.profile["learn_rate"] == 0.9 and custom.profile["mismatch_sensitivity"] == 1.0
    with pytest.raises(KeyError):
        StudentEnv({"speed": 1})
