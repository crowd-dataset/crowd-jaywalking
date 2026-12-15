"""The where sample's frame is matched by key, and the bound on the where shares (scripts/crowd)."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "crowd"))


def test_outside_frame_by_key():
    from final_data import where_frame_table
    unmarked = pd.DataFrame({"machine": ["m"] * 5, "run": ["r"] * 5, "video_key": ["a", "a", "b", "c", "d"],
                             "person_id": [1, 2, 3, 4, 5], "country": ["X", "X", "X", "Y", "Y"],
                             "track_start_frame": [1, 1, 10, 1, 7], "track_end_frame": [9, 9, 20, 9, 9],
                             "transition_start_frame": [2, 2, 12, 2, 8], "transition_end_frame": [5, 5, 15, 5, 9]})
    frame = {("m", "r", "a", 1): (1, 9, 2, 5), ("m", "r", "c", 4): (1, 9, 2, 5),
             ("m", "other", "b", 3): (10, 20, 12, 15),  # same segment and person, same frames: in the frame
             ("m", "other", "d", 5): (6, 9, 8, 9)}  # same segment and person, other track: not in the frame
    newly = {("m", "r", "a", 2)}
    crossings, by = where_frame_table(unmarked, frame, newly, was=set())
    assert list(crossings.outside_frame) == [False, True, False, False, True]
    assert list(crossings.in_frame_as_other_run) == [False, False, True, False, False]
    assert list(crossings.frame_key) == ["", "", "m/other/b/3", "", ""]
    assert list(crossings.relabelled_in) == [False, True, False, False, False]
    x = by.set_index("country").loc["X"]
    assert (x.final_unmarked, x.outside_frame, x.relabelled_in, x.in_frame_as_other_run) == (3, 1, 1, 1)
    assert by.country.tolist() == ["Y", "X"]


def test_bound_on_weighted_share():
    pytest.importorskip("scipy")
    from where_frame_bound import bounds
    frame = pd.DataFrame({"y": [1.0, 0.0, 0.0, 1.0], "weight": [1.0, 1.0, 2.0, 2.0],
                          "country": ["X", "X", "Y", "Y"], "wb_income_group": ["High income"] * 4})
    rows = {r["income_group"]: r for r in bounds(frame, pd.Series({"X": 0.5, "Y": 0.0}))}
    r = rows["all"]
    assert r["estimate"] == pytest.approx(3 / 6)
    assert r["low"] == pytest.approx((0.5 + 2) / 6)  # X's share halved
    assert r["high"] == pytest.approx((0.5 + 2 + 1) / 6)  # X's outside half all not on a road
    assert r["points_max"] == pytest.approx(100 * 0.5 / 6)
