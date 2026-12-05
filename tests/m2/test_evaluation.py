"""Checks the evaluation metrics on single episodes and the batch summary,
then runs the full 4-baseline comparison end to end."""
import numpy as np

from src.environment import MainLearningEnv
from src.evaluation import BASELINE_POLICIES, confidence_interval_95, evaluate_policy, run_episode, summarize


def test_run_episode_reports_consistent_rates():
    env = MainLearningEnv()
    policy = BASELINE_POLICIES["random"](seed=0)
    result = run_episode(policy, seed=0, env=env)
    assert 0.0 <= result.prereq_violation_rate <= 1.0
    assert 0.0 <= result.frustration_rate <= 1.0
    assert 1 <= result.steps_to_mastery <= env.horizon
    assert isinstance(result.reached_mastery, bool)


def test_learning_gain_is_zero_for_a_student_who_never_learns():
    env = MainLearningEnv(profile={"learn_rate": 0.0, "forget_rate": 0.0, "randomize": False})
    policy = BASELINE_POLICIES["fixed_path"]()
    result = run_episode(policy, seed=0, env=env)
    assert abs(result.learning_gain) < 1e-9


def test_confidence_interval_shrinks_with_more_samples():
    rng = np.random.default_rng(0)
    small = confidence_interval_95(rng.normal(size=5))
    large = confidence_interval_95(rng.normal(size=500))
    assert large < small


def test_summarize_returns_mean_and_ci_for_every_metric():
    env = MainLearningEnv()
    results = [run_episode(BASELINE_POLICIES["random"](seed=s), seed=s, env=env) for s in range(10)]
    summary = summarize(results)
    for key in ("cumulative_reward", "learning_gain", "steps_to_mastery",
               "prereq_violation_rate", "frustration_rate", "mastery_reach_rate"):
        mean, ci = summary[key]
        assert np.isfinite(mean)
        assert np.isfinite(ci)


def test_all_four_baselines_evaluate_without_prerequisite_violations():
    for name, cls in BASELINE_POLICIES.items():
        factory = (lambda cls=cls: cls(seed=0)) if name == "random" else (lambda cls=cls: cls())
        summary = evaluate_policy(factory, n_episodes=5, base_seed=30000)
        mean_violation_rate, _ = summary["prereq_violation_rate"]
        assert mean_violation_rate == 0.0, f"{name} should never play a masked action"
