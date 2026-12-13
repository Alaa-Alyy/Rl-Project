"""Tests for progress alerts and forced revisions."""
from types import SimpleNamespace

import numpy as np

from src.multiagent.config import MultiAgentConfig
from src.multiagent.progress_monitor import ProgressMonitor, ProgressMonitorAdapter


def test_stagnation_alert_fires_after_configured_steps():
    """Raise a stagnation alert after the configured run of small gains."""
    monitor = ProgressMonitor(MultiAgentConfig(stagnation_gain_threshold=0.01, stagnation_steps=2))
    monitor.reset([0.5, 0.5])
    first = monitor.update(0.0, {}, [0.501, 0.5])
    second = monitor.update(0.0, {}, [0.502, 0.5])

    assert "progress monitor: stagnation" not in first["alerts"]
    assert "progress monitor: stagnation" in second["alerts"]


def test_stagnation_uses_mastery_change_on_practiced_topic():
    """Do not treat small whole-vector averages as stagnation on practiced topics."""
    monitor = ProgressMonitor(MultiAgentConfig(stagnation_gain_threshold=0.001, stagnation_steps=2))
    mastery = np.full(20, 0.5)
    monitor.reset(mastery)

    for topic in (4, 9):
        mastery = mastery.copy()
        mastery[topic] += 0.01
        result = monitor.update(0.0, {"topic": topic}, mastery)

    assert "progress monitor: stagnation" not in result["alerts"]


def test_unknown_topic_uses_largest_topic_change():
    """Use the largest per-topic change when the action topic is unavailable."""
    monitor = ProgressMonitor(MultiAgentConfig(stagnation_gain_threshold=0.001, stagnation_steps=1))
    mastery = np.full(20, 0.5)
    monitor.reset(mastery)
    mastery[2] += 0.01

    result = monitor.update(0.0, {}, mastery)

    assert "progress monitor: stagnation" not in result["alerts"]


def test_forgetting_alert_records_dropped_topic():
    """Identify a topic whose estimated mastery drops beyond the threshold."""
    monitor = ProgressMonitor(MultiAgentConfig(forgetting_threshold=0.1))
    monitor.reset([0.8, 0.6])

    result = monitor.update(1.25, {}, [0.65, 0.6])

    assert monitor.forgotten_topics == [0]
    assert "progress monitor: forgetting on topics 0" in result["alerts"]
    assert result["reward"] == 1.25


def test_forced_revision_is_valid_and_uses_forgotten_topic():
    """Choose a revision for a forgotten topic only when its action is valid."""
    monitor = ProgressMonitor(MultiAgentConfig(forgetting_threshold=0.1))
    monitor.reset([0.8, 0.6])
    monitor.update(0.0, {}, [0.6, 0.6])
    env = SimpleNamespace(n_topics=2)
    mask = np.zeros(2 * 4, dtype=bool)
    mask[3] = True
    mask[7] = True

    action, forced = monitor.override_action(0, [0.6, 0.6], mask, env)

    assert action == 3
    assert forced
    assert mask[action]


def test_forced_revision_falls_back_when_no_revision_is_valid():
    """Keep the original action when no valid revision action exists."""
    monitor = ProgressMonitor()
    monitor.reset([0.5, 0.5])
    monitor.stagnation_alert = True
    env = SimpleNamespace(n_topics=2)
    mask = np.zeros(8, dtype=bool)
    mask[0] = True

    action, forced = monitor.override_action(0, [0.5, 0.5], mask, env)

    assert action == 0
    assert not forced


def test_disabling_forced_revision_keeps_recommended_action():
    """Do not change the recommendation when the ablation flag is disabled."""
    monitor = ProgressMonitor(enable_forced_revision=False)
    monitor.stagnation_alert = True
    env = SimpleNamespace(n_topics=2)

    action, forced = monitor.override_action(5, [0.5, 0.4], [True] * 8, env)

    assert action == 5
    assert not forced


def test_forced_revision_respects_cooldown_and_resets_stagnation():
    """Block new forced revisions until the configured transitions have passed."""
    config = MultiAgentConfig(stagnation_steps=1, revision_cooldown_steps=2)
    monitor = ProgressMonitor(config)
    mastery = np.array([0.5, 0.4])
    monitor.reset(mastery)
    env = SimpleNamespace(n_topics=2)
    mask = np.ones(8, dtype=bool)
    monitor.stagnation_alert = True

    action, forced = monitor.override_action(0, mastery, mask, env)
    assert forced and mask[action]
    monitor.mark_forced_revision()
    assert monitor.stagnation_count == 0

    for _ in range(2):
        monitor.update(0.0, {"topic": 0}, mastery)
        action, forced = monitor.override_action(0, mastery, mask, env)
        assert action == 0
        assert not forced

    monitor.update(0.0, {"topic": 0}, mastery)
    action, forced = monitor.override_action(0, mastery, mask, env)
    assert forced and mask[action]


def test_adapter_counts_revisions_and_defaults_to_no_override():
    """Expose the handoff interface, count forced decisions, and default off."""
    env = SimpleNamespace(n_topics=2)
    info = {"action_mask": [True] * 8}
    disabled = ProgressMonitorAdapter(env)
    disabled.reset([0.5, 0.4])
    disabled.monitor.stagnation_alert = True
    assert disabled.override([0.5, 0.4], info, 0) == 0
    assert disabled.forced_revisions == 0

    enabled = ProgressMonitorAdapter(env, enabled=True)
    enabled.reset([0.5, 0.4])
    enabled.monitor.stagnation_alert = True
    action = enabled.override([0.5, 0.4], info, 0)
    assert action % 4 == 3
    assert enabled.forced_revisions == 1
