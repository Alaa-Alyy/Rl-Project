"""Shared, episode-level message log for the multi-agent pipeline."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Literal, TypedDict


MessageKind = Literal[
    "answer",
    "knowledge_state",
    "action_mask",
    "action_and_q_values",
    "reward_and_alerts",
    "explanation",
]

ALLOWED_KINDS = {
    "answer",
    "knowledge_state",
    "action_mask",
    "action_and_q_values",
    "reward_and_alerts",
    "explanation",
}


BlackboardMessage = TypedDict(
    "BlackboardMessage",
    {"from": str, "to": str, "kind": MessageKind, "payload": Dict[str, Any]},
)


class Blackboard:
    """Store this-step messages and the complete episode trace."""

    def __init__(self) -> None:
        """Create an empty episode trace."""
        self.messages: List[BlackboardMessage] = []
        self.trace: List[BlackboardMessage] = []

    def post(self, from_: str, to: str, kind: str, payload: Dict[str, Any]) -> BlackboardMessage:
        """Validate and record one message for both this step and the episode."""
        if kind not in ALLOWED_KINDS:
            raise ValueError(f"unknown blackboard message kind {kind!r}")
        message = {"from": from_, "to": to, "kind": kind, "payload": payload}
        self.messages.append(message)
        self.trace.append(message)
        return message

    def get_latest(self, kind: str) -> BlackboardMessage | None:
        """Return the newest message of a kind, or None when none has been posted."""
        for message in reversed(self.trace):
            if message["kind"] == kind:
                return message
        return None

    def begin_step(self) -> None:
        """Clear current-step messages while keeping the episode trace."""
        self.messages.clear()

    def reset(self) -> None:
        """Clear both the current-step messages and the episode trace."""
        self.messages.clear()
        self.trace.clear()

    def save_trace(self, path: str | Path) -> None:
        """Save the complete trace as JSON or CSV based on the file extension."""
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if output_path.suffix.lower() == ".json":
            with output_path.open("w", encoding="utf-8") as file:
                json.dump(self.trace, file, indent=2, default=_json_default)
            return
        if output_path.suffix.lower() == ".csv":
            with output_path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=["from", "to", "kind", "payload"])
                writer.writeheader()
                for message in self.trace:
                    row = dict(message)
                    row["payload"] = json.dumps(row["payload"], default=_json_default)
                    writer.writerow(row)
            return
        raise ValueError("trace path must end in .json or .csv")


def _json_default(value: Any) -> Any:
    """Convert array-like and scalar values for JSON output."""
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"cannot serialize {type(value).__name__} to JSON")
