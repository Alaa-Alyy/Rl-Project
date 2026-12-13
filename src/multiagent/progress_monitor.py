"""Track estimated learning progress and optionally force valid revision actions."""
from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from src.environment.encoding import N_ACTIVITIES, REVISION
from .config import DEFAULT_MULTIAGENT_CONFIG, MultiAgentConfig


class ProgressMonitor:
    """Detect stagnation and forgetting using only estimated mastery."""

    def __init__(
        self,
        config: MultiAgentConfig = DEFAULT_MULTIAGENT_CONFIG,
        enable_forced_revision: bool = True,
    ) -> None:
        """Create a monitor with configurable thresholds and action overriding."""
        self.config = config
        self.enable_forced_revision = enable_forced_revision
        self.reset()

    def reset(self, initial_mastery: Sequence[float] | None = None) -> None:
        """Start tracking a new episode."""
        self.previous_mastery = (
            None if initial_mastery is None else np.asarray(initial_mastery, dtype=float).copy()
        )
        self.stagnation_count = 0
        self.stagnation_alert = False
        self.forgotten_topics: List[int] = []
        self.alerts: List[str] = []
        self.step_count = 0
        self.last_forced_revision_step = None

    def update(
        self,
        reward: float,
        info: Dict[str, Any],
        current_mastery: Sequence[float],
    ) -> Dict[str, Any]:
        """Package the environment reward and update alerts from estimated mastery."""
        mastery = np.asarray(current_mastery, dtype=float)
        if mastery.ndim != 1 or mastery.size == 0:
            raise ValueError("estimated mastery must be a non-empty vector")

        self.stagnation_alert = False
        self.forgotten_topics = []
        self.alerts = list(info.get("alerts", []))
        if self.previous_mastery is not None:
            if mastery.shape != self.previous_mastery.shape:
                raise ValueError("estimated mastery size changed during the episode")
            changes = mastery - self.previous_mastery
            topic = info.get("topic")
            if topic is None and info.get("action_id") is not None:
                try:
                    topic = int(info["action_id"]) // N_ACTIVITIES
                except (TypeError, ValueError):
                    topic = None
            try:
                topic_index = int(topic) if topic is not None else None
            except (TypeError, ValueError):
                topic_index = None
            if topic_index is not None and 0 <= topic_index < mastery.size:
                gain = float(changes[topic_index])
            else:
                gain = float(np.max(changes))
            if gain < self.config.stagnation_gain_threshold:
                self.stagnation_count += 1
            else:
                self.stagnation_count = 0
            self.stagnation_alert = self.stagnation_count >= self.config.stagnation_steps
            self.forgotten_topics = [
                topic
                for topic, change in enumerate(self.previous_mastery - mastery)
                if change > self.config.forgetting_threshold
            ]

        self.step_count += 1
        if self.stagnation_alert:
            self.alerts.append("progress monitor: stagnation")
        if self.forgotten_topics:
            topic_list = ", ".join(str(topic) for topic in self.forgotten_topics)
            self.alerts.append(f"progress monitor: forgetting on topics {topic_list}")
        self.previous_mastery = mastery.copy()
        return {
            "reward": float(reward),
            "reward_components": info.get("reward_components", {}),
            "weighted_components": info.get("weighted_components", {}),
            "alerts": self.alerts.copy(),
        }

    def mark_forced_revision(self) -> None:
        """Start the revision cooldown and clear the current stagnation streak."""
        self.stagnation_count = 0
        self.stagnation_alert = False
        self.last_forced_revision_step = self.step_count + 1

    def override_action(
        self,
        proposed_action: int,
        observation: Sequence[float],
        action_mask: Sequence[bool],
        env: Any,
    ) -> Tuple[int, bool]:
        """Replace an action with a valid revision when an active alert allows it."""
        if not self.enable_forced_revision:
            return int(proposed_action), False
        if self.last_forced_revision_step is not None:
            elapsed = self.step_count - self.last_forced_revision_step
            if elapsed < self.config.revision_cooldown_steps:
                return int(proposed_action), False
        if not self.stagnation_alert and not self.forgotten_topics:
            return int(proposed_action), False

        mask = np.asarray(action_mask, dtype=bool)
        n_topics = int(env.n_topics)
        if mask.size != n_topics * N_ACTIVITIES:
            raise ValueError("action mask size does not match the environment")
        mastery = np.asarray(observation, dtype=float)[:n_topics]
        if mastery.size != n_topics:
            raise ValueError("observation does not contain mastery for every topic")

        if self.forgotten_topics:
            candidates = sorted(self.forgotten_topics, key=lambda topic: mastery[topic])
        else:
            candidates = sorted(range(n_topics), key=lambda topic: mastery[topic])
        for topic in candidates:
            revision_action = topic * N_ACTIVITIES + REVISION
            if mask[revision_action]:
                return revision_action, True
        return int(proposed_action), False


class ProgressMonitorAdapter:
    """Expose the handoff's decision/transition hooks around a ProgressMonitor."""

    def __init__(
        self,
        env: Any,
        config: MultiAgentConfig = DEFAULT_MULTIAGENT_CONFIG,
        enabled: bool = False,
    ) -> None:
        """Create an adapter that defaults to leaving policy actions unchanged."""
        self.env = env
        self.monitor = ProgressMonitor(config=config, enable_forced_revision=enabled)
        self.forced_revisions = 0

    def reset(self, initial_mastery: Sequence[float]) -> None:
        """Reset episode state and its forced-revision counter."""
        self.monitor.reset(initial_mastery)
        self.forced_revisions = 0

    def update(self, reward: float, info: Dict[str, Any]) -> Dict[str, Any]:
        """Update the monitor from a completed transition without exposing hidden values."""
        observable_keys = (
            "alerts",
            "topic",
            "action_id",
            "reward_components",
            "weighted_components",
        )
        observable_info = {key: info[key] for key in observable_keys if key in info}
        return self.monitor.update(reward, observable_info, info["estimated_mastery"])

    def override(self, obs: Sequence[float], info: Dict[str, Any], proposed_action: int) -> int:
        """Return the proposed action or a valid forced revision using the handoff interface."""
        action, forced = self.monitor.override_action(
            proposed_action,
            obs,
            info["action_mask"],
            self.env,
        )
        if forced:
            self.forced_revisions += 1
            self.monitor.mark_forced_revision()
        return action
