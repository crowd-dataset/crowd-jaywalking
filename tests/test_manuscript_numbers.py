"""Formatting of proposed replacements in scripts/crowd/manuscript_numbers.py."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "crowd"))

from manuscript_numbers import proposed_diff, written_as  # noqa: E402


def test_written_as_keeps_the_style():
    assert written_as("67{,}922", 68013, 0) == "68{,}013"
    assert written_as(" 24.49", 24.66, 2) == " 24.66"
    assert written_as("$-0.254", -0.2508, 3) == "$-0.251"
    assert written_as("12.5\\%", 12.25, 1) == "12.2\\%"


def test_proposed_diff_changes_only_listed_numbers(tmp_path):
    tex = tmp_path / "m.tex"
    tex.write_text("We found 67{,}922 crossings in 5{,}394 hours.\nOther 1{,}000.\n", encoding="utf-8")
    rows = [{"line": 1, "column": 9, "written": "67{,}922", "new": 68013, "decimals": 0},
            {"line": 1, "column": 31, "written": "5{,}394", "new": 5386, "decimals": 0}]
    d = proposed_diff(tex, rows)
    assert "+We found 68{,}013 crossings in 5{,}386 hours." in d and "-Other" not in d
    assert tex.read_text(encoding="utf-8").startswith("We found 67{,}922")
