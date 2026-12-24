"""The hand check's reviewers per task (scripts/review/hand_check.py, --reviewers 1 law=1,3)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "review"))
import hand_check  # noqa: E402


def test_per_task_reviewers():
    used, own = hand_check.per_task(["1", "law=1,3"])
    assert used == {"claims": ["1"], "audit": ["1"], "law": ["1", "3"], "marking": ["1"]}
    assert own == {"law"}
    assert hand_check.per_task(["1"]) == ({t: ["1"] for t in hand_check.TASKS}, set())
    with pytest.raises(SystemExit):
        hand_check.per_task(["1", "laws=1,3"])


def test_two_reviewers_reference_needs_both():
    ref = hand_check.reference({"a": {"x": "yes", "y": "no", "z": "yes"}, "b": {"x": "yes", "y": "yes"}})
    assert ref == {"x": "yes"}
