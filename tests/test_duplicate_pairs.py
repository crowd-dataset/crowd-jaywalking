"""Tests of the pair measures of scripts/crowd/duplicate_pairs.py on made-up tracks."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "crowd"))

from duplicate_pairs import iou, measure, pairs_of  # noqa: E402


def track(frames, box):
    return {f: box for f in frames}


def test_iou_basics():
    assert iou((0, 0, 1, 1), (0, 0, 1, 1)) == 1.0
    assert iou((0, 0, 1, 1), (2, 2, 3, 3)) == 0.0
    assert iou((0, 0, 2, 1), (1, 0, 3, 1)) == pytest.approx(1 / 3)


def test_same_box_on_common_frames():
    m = measure(track(range(0, 20), (0.1, 0.1, 0.2, 0.4)), track(range(10, 30), (0.1, 0.1, 0.2, 0.4)))
    assert m["common_frames"] == 10
    assert m["median_iou"] == 1.0 and m["median_a_in_b"] == 1.0 and m["median_b_in_a"] == 1.0
    assert m["area_ratio"] == 1.0
    assert m["gap_frames"] == 10 - 19 and m["seq_iou"] is None


def test_small_box_inside_big_box():
    big, small = track(range(10), (0.0, 0.0, 0.4, 0.4)), track(range(10), (0.1, 0.1, 0.2, 0.2))
    m = measure(big, small)
    assert m["median_b_in_a"] == pytest.approx(1.0)  # the small box lies wholly inside
    assert m["median_a_in_b"] == pytest.approx(0.01 / 0.16)
    assert m["area_ratio"] == pytest.approx(16.0)
    assert m["median_iou"] == pytest.approx(0.01 / 0.16)


def test_median_over_frames_not_mean():
    a = track(range(5), (0, 0, 1, 1))
    b = {0: (0, 0, 1, 1), 1: (0, 0, 1, 1), 2: (0, 0, 1, 1), 3: (5, 5, 6, 6), 4: (5, 5, 6, 6)}
    assert measure(a, b)["median_iou"] == 1.0


def test_sequential_pair():
    a = {0: (0, 0, 0.1, 0.1), 9: (0.5, 0.5, 0.6, 0.6)}
    b = {15: (0.5, 0.5, 0.6, 0.6), 20: (0.9, 0.9, 1.0, 1.0)}
    m = measure(a, b)
    assert m["common_frames"] == 0 and m["median_iou"] is None
    assert m["gap_frames"] == 6 and m["seq_iou"] == 1.0
    assert measure(b, a)["seq_iou"] == 1.0  # order of the arguments does not matter


def test_pairs_of_kinds():
    rows = [{"person_id": 1, "track_start_frame": 0, "track_end_frame": 100},
            {"person_id": 2, "track_start_frame": 100, "track_end_frame": 200},   # one common frame: overlap
            {"person_id": 3, "track_start_frame": 250, "track_end_frame": 300},   # 50 frames after 2: sequential
            {"person_id": 4, "track_start_frame": 400, "track_end_frame": 450}]   # 100 frames after 3: none
    got = {(a["person_id"], b["person_id"], kind) for a, b, kind in pairs_of(rows, fps=30.0)}
    assert got == {(1, 2, "overlap"), (2, 3, "sequential")}
