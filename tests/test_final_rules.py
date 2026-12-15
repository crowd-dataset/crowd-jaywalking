"""Tests of the rules of the final counted data (scripts/crowd/exclusions.py, apply_rules), one per rule."""

import csv
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "crowd"))

from exclusions import apply_rules, merged, video_of  # noqa: E402

A = "crowd_AAAAAAAAAAA_s000100_e000460"   # corrected labels; 360 s
B = "crowd_BBBBBBBBBBB_s000000_e000360"   # timing work: left out
C = "crowd_CCCCCCCCCC_s000010_e000370"    # video _CCCCCCCCCC (leading underscore dropped in the key): reported
D = "crowd_DDDDDDDDDDD_s000000_e000720"   # stretch 100-160 s and 150-190 s (90 s in all)
FIELDS = ("rejected", "compliant", "jaywalking", "uncertain", "zebra", "light", "sign")


def seg(key, hours, **counts):
    row = {"video_key": key, "country": "X", "locality": "Y", "hours": hours, "tracked": 9, "detected": 0}
    row.update({f: 0 for f in FIELDS})
    row.update(counts)
    row["detected"] = sum(row[f] for f in ("rejected", "compliant", "jaywalking", "uncertain"))
    return row


def person(key, pid, label, t0, t1, crosswalk=None, light=None):
    return {"video_key": key, "person_id": pid, "jaywalking_label": label, "track_start_frame": t0,
            "track_end_frame": t1, "marked_crosswalk": crosswalk, "permissive_pedestrian_signal": None,
            "authorised_crossing_sign": None, "traffic_light": light}


def write(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as h:
        w = csv.writer(h)
        w.writerow(header)
        w.writerows(rows)
    return path


@pytest.fixture
def case(tmp_path):
    segments = [seg(A, 0.1, rejected=2, jaywalking=1), seg(B, 0.1, compliant=1, zebra=1),
                seg(C, 0.1, jaywalking=1), seg(D, 0.2, jaywalking=1, compliant=1, zebra=1, light=1)]
    people = pd.DataFrame([person(A, 1, "NOT_EVALUATED", 0, 10), person(A, 2, "NOT_EVALUATED", 0, 10),
                           person(A, 3, "JAYWALKING", 0, 10), person(B, 1, "COMPLIANT", 0, 10, "YES"),
                           person(C, 1, "JAYWALKING", 0, 10),
                           person(D, 1, "JAYWALKING", 10 * 30, 20 * 30),          # 10-20 s: stays
                           person(D, 2, "COMPLIANT", 180 * 30, 200 * 30, "YES", "YES")])  # 180-200 s: in the stretch
    windows = pd.DataFrame({"video_key": [A, B, C, D, D], "start_second": [120, 10, 20, 30, 185],
                            "seconds": [10] * 5})
    ctx = json.dumps({"marked_crosswalk": "YES", "traffic_light": "NO"})
    rules = {
        "corrected_labels": write(tmp_path / "labels.csv", ["video_key", "person_id", "label", "context"],
                                  [[A, 1, "COMPLIANT", ctx], [A, 2, "JAYWALKING", "null"], [A, 3, "UNCERTAIN", ""]]),
        "left_out_timing": write(tmp_path / "timing.csv", ["video_key", "reason", "date"], [[B, "neither", "d"]]),
        "playback_reports": write(tmp_path / "reports.csv", ["video_id", "direction", "found_by", "found_on"],
                                  [["_CCCCCCCCCC", "faster", "a reviewer", "d"]]),
        "mapping_removed": write(tmp_path / "removed.csv", ["video_id", "removed_on", "reason"],
                                 [["ZZZZZZZZZZZ", "d", "sped up"]]),
        "stretches": write(tmp_path / "stretches.csv", ["video_key", "stretch", "kind"],
                           [[D, "100-160", "sped up"], [D, "150-190", "slowed"]])}
    fps = {A: 30.0, B: 30.0, C: 30.0, D: 30.0}
    return apply_rules(segments, people, windows, rules, fps)


def final(res, key):
    return {s["video_key"]: s for s in res["segments"]}.get(key)


def test_corrected_labels_replace_counts_and_rows(case):
    a = final(case, A)
    assert (a["detected"], a["rejected"], a["compliant"], a["jaywalking"], a["uncertain"]) == (3, 0, 1, 1, 1)
    assert (a["zebra"], a["light"], a["sign"]) == (1, 0, 0)
    p = case["people"][case["people"].video_key == A].set_index("person_id")
    assert list(p.jaywalking_label) == ["COMPLIANT", "JAYWALKING", "UNCERTAIN"]
    assert set(p.final_rule) == {"1 corrected label"}


def test_no_decision_candidate_counts_as_uncertain(case):
    assert final(case, A)["uncertain"] == 1


def test_whole_segments_leave_with_hours_candidates_and_windows(case):
    assert final(case, B) is None and final(case, C) is None
    assert set(case["excluded"].video_key) == {B, C}
    assert not case["people"].video_key.isin([B, C]).any()
    assert not case["windows"].video_key.isin([B, C]).any()
    steps = {s["step"]: s for s in case["steps"]}
    assert steps["2a segments of the timing work left out"]["hours"] == pytest.approx(0.4)
    assert steps["2b videos reported with altered playback speed"]["hours"] == pytest.approx(0.3)


def test_stretch_only_hours_candidates_windows(case):
    d = final(case, D)
    assert d["hours"] == pytest.approx(0.2 - 90 / 3600, abs=1e-5)
    assert (d["detected"], d["jaywalking"], d["compliant"], d["zebra"], d["light"]) == (1, 1, 0, 0, 0)
    assert list(case["people"][case["people"].video_key == D].person_id) == [1]
    assert list(case["windows"][case["windows"].video_key == D].start_second) == [30]


def test_mismatch_stops(tmp_path, case):
    segments = [seg(A, 0.1, rejected=1)]
    people = pd.DataFrame([person(A, 1, "NOT_EVALUATED", 0, 10)])
    rules = {k: tmp_path / "labels.csv" for k in ("corrected_labels",)}
    with pytest.raises(ValueError):
        apply_rules(segments, people, pd.DataFrame({"video_key": [], "start_second": [], "seconds": []}),
                    rules, {A: 30.0})


def test_helpers():
    assert merged([(150, 190), (100, 160), (300, 310)]) == [(100, 190), (300, 310)]
    assert video_of("crowd_CCCCCCCCCC_s000010_e000370") == ("_CCCCCCCCCC", 10, 370)
