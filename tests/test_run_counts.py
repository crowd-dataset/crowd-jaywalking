"""Counting rules of run_counts.py and box_timing_outcomes.py."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "crowd"))

import box_timing_outcomes as bt  # noqa: E402
import run_counts as rc  # noqa: E402


def test_reason_by_message_and_by_step():
    r = {"stage": "tracks", "error_type": "TransientDownloadError", "error": "CROWD file server request failed"}
    assert rc.by_message(r) == "file server kept failing"
    assert rc.by_step(r) == "no track file"
    assert rc.by_message({"stage": "vlm", "error_type": "VLMError", "error": "x"}) == "model failed"


def test_outcomes_by_fault():
    measured = [{"video_key": k, "route": route, "decision": d} for k, route, d in (
        ("a", "offset", "corrected"), ("b", "both", "O passes"), ("c", "irregular", "too few rows"), ("d", "", ""))]
    n = bt.outcomes(measured, left={"x"}, corrected={"a"})
    assert n["offset only", "corrected"] == 1 and n["both", "stored pairing right"] == 1
    assert n["non-standard rate only", "no usable box row"] == 1 and n["non-standard rate only", "left out"] == 1
    with pytest.raises(SystemExit):
        bt.outcomes([{"video_key": "z", "route": "offset", "decision": "?"}], set(), set())
