"""Checks that knowledge_gaps only flags topics that are both below mastery
and actually blocking other topics, not just weak leaf topics."""

from src.environment import MainLearningEnv
from src.environment.encoding import LESSON


def test_knowledge_gaps_flags_low_mastery_prerequisites_only():
    env = MainLearningEnv(prereq_threshold=0.6)
    env.reset(seed=0)
    _, _, _, _, info = env.step(LESSON)  # practice topic 0
    bb = env.blackboard(info, 0.0)
    gaps = bb.assessment.knowledge_gaps

    for k in gaps:
        assert env.tracer.p[k] < env._thresholds[k]
        assert env.curriculum.dependents(k)          # must unlock something

    leaves = [k for k in range(env.n_topics) if not env.curriculum.dependents(k)]
    assert not (set(gaps) & set(leaves))             # a leaf topic is never a "gap"


def test_knowledge_gaps_clears_once_mastery_crosses_threshold():
    env = MainLearningEnv(prereq_threshold=0.6)
    env.reset(seed=0)
    env.tracer.belief[0] = env.tracer._point_mass(1.0)
    env.tracer._refresh()
    _, _, _, _, info = env.step(LESSON)
    bb = env.blackboard(info, 0.0)
    assert 0 not in bb.assessment.knowledge_gaps
