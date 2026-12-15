"""The one-frame tolerance between the run's span of a person and the current box file's span."""

from scripts.core.box_timing import span_tolerance


def test_equal_spans_need_no_tolerance():
    assert span_tolerance((100, 200), (100, 200)) == ""


def test_whole_track_shifted_by_one_frame():
    assert span_tolerance((16295, 16520), (16296, 16521)) == "shift+1"  # d070
    assert span_tolerance((100, 200), (99, 199)) == "shift-1"


def test_end_alone_one_frame_off():
    assert span_tolerance((4208, 4319), (4208, 4320)) == "end+1"
    assert span_tolerance((100, 200), (100, 199)) == "end-1"


def test_larger_or_other_differences_are_refused():
    assert span_tolerance((100, 200), (102, 202)) is None
    assert span_tolerance((100, 200), (101, 200)) is None  # the start alone
    assert span_tolerance((100, 200), (99, 201)) is None  # stretched
    assert span_tolerance((100, 200), None) is None
