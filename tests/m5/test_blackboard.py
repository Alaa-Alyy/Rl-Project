"""Tests for the Member 5 shared blackboard."""
import json

import pytest

from src.multiagent.blackboard import Blackboard


def test_blackboard_rejects_unknown_message_kind():
    """Reject a kind outside the six-message contract."""
    blackboard = Blackboard()

    with pytest.raises(ValueError, match="unknown blackboard message kind"):
        blackboard.post("a", "b", "unknown", {})


def test_blackboard_records_messages_and_latest_kind():
    """Keep messages for this step and retrieve the newest matching kind."""
    blackboard = Blackboard()
    first = blackboard.post("a", "b", "answer", {"step": 0})
    blackboard.begin_step()
    latest = blackboard.post("c", "d", "answer", {"step": 1})

    assert blackboard.messages == [latest]
    assert blackboard.trace == [first, latest]
    assert blackboard.get_latest("answer") == latest
    assert blackboard.get_latest("explanation") is None


def test_blackboard_saves_json_and_csv(tmp_path):
    """Write supported JSON and CSV trace formats."""
    blackboard = Blackboard()
    blackboard.post("a", "b", "answer", {"step": 0, "result": True})

    json_path = tmp_path / "trace.json"
    csv_path = tmp_path / "trace.csv"
    blackboard.save_trace(json_path)
    blackboard.save_trace(csv_path)

    assert json.loads(json_path.read_text(encoding="utf-8"))[0]["payload"]["result"] is True
    assert "answer" in csv_path.read_text(encoding="utf-8")
