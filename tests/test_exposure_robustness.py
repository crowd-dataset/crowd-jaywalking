"""Helpers of the robustness checks on what u and s count: camera-car state, one facility definition, map against
audit."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "crowd"))

import camera_robustness as cr  # noqa: E402
import camera_stationary as cs  # noqa: E402
import definition_alignment as da  # noqa: E402
import exposure_tables as et  # noqa: E402
import map_audit_agreement as ma  # noqa: E402


def boxes(moving: bool, tracks: int = 3, frames: int = 90) -> pd.DataFrame:
    rows = []
    for t in range(tracks):
        for f in range(frames):
            x = 0.1 + 0.05 * t + (0.004 * f if moving else 0.0)
            h = 0.1 * (1 + (0.01 * f if moving else 0.0))
            rows.append({"frame": f, "track": t, "cls": 2, "x": x, "y": 0.6, "h": h})
    return pd.DataFrame(rows)


def test_static_objects_give_a_static_share_of_one_and_moving_ones_of_zero():
    still = cs.second_features(cs.pair_rates(boxes(False), 30.0), 30.0)
    move = cs.second_features(cs.pair_rates(boxes(True), 30.0), 30.0)
    assert (still.static_share == 1).all() and (still.med_p == 0).all()
    assert (move.static_share == 0).all() and (move.med_p > 0.05).all()
    assert set(still.tracks) == {3}


def test_people_and_untracked_boxes_are_left_out():
    b = boxes(False)
    b.loc[b.track == 0, "cls"] = 0
    b.loc[b.track == 1, "track"] = -1
    assert set(cs.pair_rates(b, 30.0).track) == {2}


def test_lane_band_leaves_out_centred_boxes():
    b = boxes(False).assign(x=lambda d: np.where(d.track == 0, 0.5, d.x))
    assert 0 not in set(cs.pair_rates(b, 30.0, band=True).track)
    assert 0 in set(cs.pair_rates(b, 30.0, band=False).track)


def test_state_needs_enough_tracks_and_follows_the_threshold():
    f = pd.DataFrame({"second": [0, 1, 2], "tracks": [1, 3, 3], "static_share_s1": [0.9, 0.9, 0.0]})
    rule = {"feature": "static_share_s1", "threshold": 0.5, "min_tracks": 2, "direction": "high_is_stationary"}
    s = cs.stationary(f, rule)
    assert np.isnan(s[0]) and s[1] == 1 and s[2] == 0


def test_smoothing_is_a_centred_mean_over_seconds_with_a_state():
    f = pd.DataFrame({"second": [0, 1, 2], "tracks": [3, 1, 3], **{b: [0.0, 9.0, 1.0] for b in cs.BASE}})
    s = cs.smoothed(f, 2)
    assert s.static_share_s1.tolist()[1] != s.static_share_s1.tolist()[1]  # no state in second 1: NaN
    assert s.static_share_s3.tolist() == [0.0, 0.5, 1.0]


def test_auc_and_share():
    assert cs.auc(np.array([3, 4, 1, 2]), np.array([1, 1, 0, 0])) == 1.0
    assert cs.auc(np.array([1, 1]), np.array([1, 0])) == 0.5
    st = pd.Series([1.0, np.nan, 0.0], index=[4, 5, 6])
    assert cs.share(st, 4, 7) == (0.5, 2)


def test_tables_apply_weights_and_flags():
    cross = pd.DataFrame({"country": ["A", "A", "A"], "unmarked": [1, 0, 0], "w": [0.5, 1.0, 0.0],
                          "alt": [1, 1, 0]})
    win = pd.DataFrame({"country": ["A", "A"], "none": [1, 0], "w": [1.0, 0.25], "alt_none": [1, 1]})
    t = et.tables(cross, win, ["country"])
    assert t[["unmarked", "marked", "judged", "windows", "none"]].iloc[0].tolist() == [1, 2, 3, 2, 1]
    t = et.tables(cross, win, ["country"], cw="w", ww="w")
    assert t[["unmarked", "marked", "windows", "none"]].iloc[0].tolist() == [0.5, 1.0, 1.25, 1.0]
    t = et.tables(cross, win, ["country"], cu="alt", wn="alt_none")
    assert t[["unmarked", "marked", "none"]].iloc[0].tolist() == [2, 1, 2]


def test_pooled_psi_lies_between_the_haldane_odds_ratios_of_the_units():
    t = pd.DataFrame({"marked": [9.5, 19.5], "unmarked": [0.5, 0.5], "windows": [2.0, 2.0], "none": [0.5, 0.5],
                      "judged": [10.0, 20.0]})
    # Haldane odds ratios (10 / 1) / (2 / 1) = 5 and (20 / 1) / (2 / 1) = 10
    r = et.pooled_psi(t)
    assert 5 < r["estimate"] < 10 and r["n"] == 2


def test_near_grade_flags_unmarked_crossings_close_to_a_grade_separated_window():
    cross = pd.DataFrame({"video_key": ["crowd_v_s000100_e000900"] * 3, "transition_start_frame": [300, 300, 6000],
                          "unmarked": [1, 0, 1]})
    win = pd.DataFrame({"video_key": ["crowd_v_s000100_e000900"], "start_second": [120], "seconds": [10],
                        "crossing.crossing_facility": ["grade_separated"]})
    fps = pd.Series({"crowd_v_s000100_e000900": 30.0})
    # crossing seconds: 110, 110, 300; window 120-130
    assert da.near_grade(cross, win, fps).tolist() == [1, 0, 0]


def test_identity_check_and_moving_weights():
    c = pd.DataFrame({"file_person_first_frame": [11, 15, np.nan, 11], "track_start_frame": [10, 10, 10, 10],
                      "file_person_last_frame": [25, 25, np.nan, 12], "track_end_frame": [20, 20, 20, 20]})
    assert cr.identity_ok(c).tolist() == [True, False, False, True]
    d = pd.DataFrame({"stationary_share_all": [0.0, 0.5, 1.0, np.nan]})
    w = cr.weights(d, "all")
    assert w.w_moving.tolist() == [1.0, 0.0, 0.0, 1.0] and w.w_weighted.tolist() == [1.0, 0.5, 0.0, 1.0]


def test_within_country_correlation_removes_country_means():
    d = pd.DataFrame({"country": ["A"] * 3 + ["B"] * 3, "xo": [1, 2, 3, 11, 12, 13],
                      "audit_logit": [-5, -4, -3, 5, 6, 7]})
    r, rho = ma.within_corr(d)
    assert np.isclose(r, 1) and np.isclose(rho, 1)
