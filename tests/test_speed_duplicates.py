"""Helpers of scripts/crowd/speed_duplicates.py: video ids, pairs of crossings, Wilson interval, mapping channels.

    uv run --no-project -p 3.12 --with pytest python -m pytest tests/test_speed_duplicates.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "crowd"))
from speed_duplicates import clusters_of, overlap, read_mapping, true_id, wilson  # noqa: E402


def test_true_id_restores_the_leading_underscore():
    assert true_id("BMCcdkKFdg") == "_BMCcdkKFdg"
    assert true_id("sQS3y8qiMG4") == "sQS3y8qiMG4"
    assert true_id("-_rBCA9J3lk") == "-_rBCA9J3lk"


def test_overlap():
    assert overlap(0, 10, 5, 20) == 5
    assert overlap(0, 10, 10, 20) == 0
    assert overlap(0, 10, 12, 20) == 0


def test_clusters_link_overlapping_tracks_that_step_on_within_the_gap():
    rows = [(0, 0.0, 5.0, 1.0), (1, 2.0, 6.0, 1.8), (2, 3.0, 9.0, 2.6),   # a chain of three
            (3, 20.0, 25.0, 21.0),                                      # alone
            (4, 30.0, 31.0, 30.5), (5, 31.5, 33.0, 31.4)]               # within 1 s but tracks do not overlap
    groups = sorted(sorted(g) for g in clusters_of(rows, 1.0))
    assert groups == [[0, 1, 2], [3], [4], [5]]


def test_wilson():
    lo, hi = wilson(48, 5561)
    assert lo < 48 / 5561 < hi
    assert wilson(0, 10)[0] == 0.0


def test_read_mapping(tmp_path):
    path = tmp_path / "mapping.csv"
    path.write_text('id,locality,country,videos,channel\n1,Banjul,Gambia,"[_BMCcdkKFdg,abc]","[UCx,UCy]"\n')
    m = read_mapping(path)
    assert m["_BMCcdkKFdg"] == ("UCx", "Gambia", "Banjul")
    assert m["abc"][0] == "UCy"
    with pytest.raises(KeyError):
        m["BMCcdkKFdg"]
