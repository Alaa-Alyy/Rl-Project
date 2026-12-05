import itertools

import numpy as np
import pytest

from src.environment import StudentEnv, MAIN_CURRICULUM, TABULAR_CURRICULUM, Curriculum, Topic
from src.environment.encoding import (decode_action, decode_state, encode_action, encode_state, encode_tabular_action,
                          decode_tabular_action, describe_action, validate_action_id)


def test_main_action_roundtrip():
    ids = [encode_action(k, a) for k in range(20) for a in range(4)]
    assert ids == list(range(80))
    for i in range(80):
        assert encode_action(*decode_action(i)) == i
    assert describe_action(5, MAIN_CURRICULUM.names) == "Easy practice on 'Subtraction Whole Numbers'"


@pytest.mark.parametrize("bad", [-1, 80, 3.5, "x", True, None])
def test_action_validation(bad):
    with pytest.raises(ValueError):
        validate_action_id(bad, 80)


def test_tabular_state_roundtrip():
    seen = set()
    for levels in itertools.product(range(3), repeat=TABULAR_CURRICULUM.n_topics):
        s = encode_state(levels)
        assert decode_state(s) == list(levels)
        seen.add(s)
    assert seen == set(range(3 ** TABULAR_CURRICULUM.n_topics))
    assert encode_state([1, 0, 0, 0, 0]) == 1
    assert encode_state([0, 0, 0, 0, 1]) == 81


def test_tabular_action_roundtrip():
    n_topics = TABULAR_CURRICULUM.n_topics
    n_actions = n_topics * 3
    assert [decode_tabular_action(a) for a in range(n_actions)] == [
        (k, d) for k in range(n_topics) for d in range(3)
    ]
    env = StudentEnv()
    for a in range(env.n_actions):
        assert env.encode_action(*env.decode_action(a)) == a == encode_tabular_action(*decode_tabular_action(a))


def test_env_state_space_sizes():
    env = StudentEnv()
    assert env.n_topics == 5
    assert (env.n_states, env.n_actions) == (243, 15)
    assert env.terminal_state == 242
    assert env.decode_state(env.terminal_state) == [2] * 5
    import src.environment as env_package
    exported_envs = {name for name in env_package.__all__ if name.endswith("Env")}
    assert exported_envs == {"StudentEnv", "MainLearningEnv"}


def test_fifth_topic_is_calibrated_and_follows_finding_percents():
    from src.environment import load_per_skill_params

    topic = TABULAR_CURRICULUM.topics[4]
    assert topic.name == "Proportion"
    assert topic.prerequisites == (3,)
    params = load_per_skill_params()[topic.name]
    assert 0 <= params["prior"] <= 1
    assert 0 < params["learn"] < 1
    expected_difficulty = (0.5 - params["prior"]) * 3
    assert np.isclose(topic.difficulty, expected_difficulty, atol=1e-12, rtol=0)


def test_every_curriculum_irt_difficulty_matches_calibrated_prior():
    from src.environment import load_per_skill_params

    params = load_per_skill_params()
    for curriculum in (MAIN_CURRICULUM, TABULAR_CURRICULUM):
        for topic in curriculum.topics:
            prior = params[topic.name]["prior"]
            expected = (0.5 - prior) * 3
            assert np.isclose(topic.difficulty, expected, atol=1e-12, rtol=0), topic.name


def test_tabular_curriculum_is_intentionally_compressed_chain():
    # The five-topic sanity-check curriculum is deliberately simpler than the
    # full MainLearningEnv DAG; this prevents the two graphs being conflated.
    assert TABULAR_CURRICULUM.edges() == [(0, 1), (1, 2), (2, 3), (3, 4)]


def test_dags_are_acyclic():
    for c in (MAIN_CURRICULUM, TABULAR_CURRICULUM):
        assert c.is_acyclic()
        order = c.topological_order()
        pos = {k: i for i, k in enumerate(order)}
        assert all(pos[p] < pos[t] for p, t in c.edges())


def test_cycle_detected():
    bad = Curriculum("bad", [Topic(0, "A", (), 0, "", ""), Topic(1, "B", (2,), 0, "", ""),
                             Topic(2, "C", (1,), 0, "", "")])
    with pytest.raises(ValueError, match="cycle"):
        bad.validate()


def test_tabular_state_encoder_rejects_wrong_length_and_fractional_levels():
    env = StudentEnv()
    for levels in ([0] * 4, [0] * 6, [0, 0, 0, 0, 1.5]):
        with pytest.raises(ValueError):
            env.encode_state(levels)
    with pytest.raises(ValueError):
        encode_state([1.5])


def test_action_encoders_and_cached_transition_reject_invalid_ids():
    env = StudentEnv()
    for encoder in (encode_action, encode_tabular_action, env.encode_action):
        with pytest.raises(ValueError):
            encoder(0, 1.5)
    with pytest.raises(ValueError):
        validate_action_id(np.array(True), 80)
    with pytest.raises(ValueError):
        validate_action_id(float('inf'), 80)
    env.transition_distribution(0, 0)
    with pytest.raises(ValueError):
        env.transition_distribution(0, 0.5)
