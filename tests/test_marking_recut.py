"""The reading start of spike/marking_recut.py lands on the intended frame."""

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _helper():
    from scripts.core import box_timing
    try:
        return box_timing.helper()
    except Exception as error:  # the CROWD checkout is not on this machine
        pytest.skip(f"CROWD timing helper not available: {error}")


def _recut():
    spec = importlib.util.spec_from_file_location("marking_recut", ROOT / "spike" / "marking_recut.py")
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except ImportError as error:
        pytest.skip(f"marking_stills needs packages not installed here: {error}")
    return module


@pytest.mark.parametrize("start,s0,name_rate,rate,expected", [
    (1083, 0, 30, 30000 / 1001, 32),   # the clip of the first item that showed it
    (1774, 42, 30, 30000 / 1001, 52),  # the second
    (1861, 1853, 30, 30000 / 1001, 0),  # a short distance from the longer file's start: no lead
    (2405, 0, 24, 24000 / 1001, 57),
])
def test_read_start(start, s0, name_rate, rate, expected):
    helper, recut = _helper(), _recut()
    lead = helper.first_frame_at(s0, rate) + round((start - s0) * name_rate) - helper.first_frame_at(start, rate)
    assert lead == expected
    begin = recut.read_start(helper, start, rate, lead)
    assert helper.first_frame_at(begin, rate) == helper.first_frame_at(start, rate) + lead
