"""Tests of the re-timing logic (scripts/crowd/retime.py): pairing arithmetic, rows, samples and the decision.
No network and no video beyond a small synthetic clip.

    uv run --offline --no-project -p 3.12 --with pytest --with numpy --with opencv-python-headless \
        python -m pytest tests/test_retime.py
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.crowd import retime  # noqa: E402


def test_route_and_lead():
    assert retime.route(32.0, False) == "offset"
    assert retime.route(-3.0, False) == "offset"
    assert retime.route(2.0, False) == ""
    assert retime.route(None, True) == "irregular"
    assert retime.route(float("nan"), True) == "irregular"
    assert retime.route(5.0, True) == "both"
    assert retime.corrected_lead(32.4, False) == 32
    assert retime.corrected_lead(2.0, True) == 0  # below 3 frames: pairing by time only
    assert retime.corrected_lead(-1500.0, False) == -1500


def test_old_time_counts_from_the_rounded_start():
    # OpenCV seeks to frame round(start x fps) and counts frames from there
    assert retime.old_time(0, 1083, 30000 / 1001) == pytest.approx(round(1083 * 30000 / 1001) * 1001 / 30000)
    assert retime.old_time(10, 0, 25.0) == pytest.approx(0.4)
    assert retime.old_time(10, 2, 59.2025) == pytest.approx((round(2 * 59.2025) + 10) / 59.2025)


def test_search_shifts():
    shifts = retime.search_shifts(32)
    assert shifts[0] == -120 and shifts[-1] == 120
    assert all(d in shifts for d in range(-4, 5)) and all(d in shifts for d in range(28, 37))
    assert 37 not in shifts and 40 in shifts  # coarse every 4 frames
    gaps = [b - a for a, b in zip(shifts, shifts[1:])]
    assert max(gaps) == retime.COARSE  # any offset within 2 frames of a searched shift
    far = retime.search_shifts(-1500)
    assert -1500 in far and -1504 in far and -1496 in far


def test_pick_rows_prefers_tall_rows_and_spreads_over_people():
    rows = {1: [(f, 60.0) for f in range(100, 130)], 2: [(f, 50.0) for f in range(200, 203)],
            3: [(f, 20.0) for f in range(300, 340)]}
    picked = retime.pick_rows(rows, "crowd_x_s000001_e000002")
    assert len(picked) == 12
    people = [p for p, _ in picked]
    assert people.count(2) == 3  # every tall row of the short track
    assert 3 not in people  # 33 tall rows are enough: no short row
    assert picked == retime.pick_rows(rows, "crowd_x_s000001_e000002")  # seeded
    few = retime.pick_rows({1: [(1, 50.0), (2, 10.0)], 2: [(5, 10.0)]}, "k")
    assert sorted(few) == [(1, 1), (1, 2), (2, 5)]  # short rows fill up when tall ones run out


def test_evidence_frames_match_the_builder(tmp_path):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    from scripts.core.evidence import EvidenceBuilder
    from scripts.core.models import BoundingBox, CrossingEvent, CrossingFeatures, RejectionReason, TrackObservation

    video = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (64, 48))
    for k in range(120):
        writer.write(np.full((48, 64, 3), k, np.uint8))
    writer.release()
    track_frames = [f for f in range(10, 110) if f % 3]  # gaps in the track
    track = [TrackObservation(f, 7, 0, 0.9, BoundingBox(0.3, 0.3, 0.5, 0.8)) for f in track_frames]
    features = CrossingFeatures(10, 5, 0.3, 0.01, 0.1, 0.2, 0.5, 0, 0.0, 0.0, 0.0)
    event = {"person_id": 7, "start_frame": 10, "end_frame": 109, "transition_start_frame": 40,
             "transition_end_frame": 61}
    settings = {"sample_positions": [0.0, 0.2, 0.4, 0.6, 0.8, 1.0], "context_seconds": 0.5}
    built = EvidenceBuilder(settings).build(
        video, CrossingEvent(valid=True, rejection_reason=RejectionReason("NONE"), features=features, **event),
        track, tmp_path / "out", 30.0)
    expected = [e.frame_index for e in built]
    assert retime.evidence_frames(event, track_frames, 30.0, settings["sample_positions"], 0.5) == expected


def test_stats_and_best_shift():
    s = retime.stats([0.0, 0.2, 0.35, 0.6, 0.7, 0.8])
    assert s["rows"] == 6 and s["hit"] == pytest.approx(4 / 6) and s["median"] == pytest.approx(0.475)
    assert retime.stats([])["median"] is None
    by = {0: [0.1] * 6, 30: [0.8] * 6, -30: [0.8] * 6, 60: [0.9] * 5}
    assert retime.best_shift(by) == (-30, 0.8)  # 60 has too few rows; ties go to the smaller |d|, then lower d


def _s(hit, median, rows=8):
    return {"rows": rows, "hit": hit, "median": median}


def test_decide_in_order():
    d = retime.decide(_s(0.1, 0.05), _s(0.9, 0.7), 0.7, "offset")
    assert (d["step"], d["v1"]) == (1, "corrected")
    # N better but by less than 0.3: O passes first
    d = retime.decide(_s(0.75, 0.55), _s(0.9, 0.7), 0.7, "offset")
    assert (d["step"], d["v1"]) == (2, "old")
    d = retime.decide(_s(0.3, 0.2), _s(0.6, 0.45), 0.45, "irregular")
    assert (d["step"], d["v1"]) == (3, "corrected")
    d = retime.decide(_s(0.2, 0.1), _s(0.2, 0.1), 0.6, "offset")
    assert (d["step"], d["v1"]) == (4, "left out")
    d = retime.decide(_s(0.2, 0.1), _s(0.2, 0.15), 0.4, "offset")
    assert (d["step"], d["v1"], d["v2"]) == (5, "left out", "corrected")
    d = retime.decide(_s(0.2, 0.1), _s(0.2, 0.15), 0.4, "irregular")
    assert (d["step"], d["v1"], d["v2"]) == (5, "corrected", "corrected")
    d = retime.decide(_s(0.2, 0.1), _s(0.2, 0.15), 0.4, "both")
    assert (d["v1"], d["v2"]) == ("left out", "corrected")  # the rule is part of "both"
    d = retime.decide(_s(0.9, 0.9, rows=5), _s(0.9, 0.9, rows=5), 0.9, "offset")
    assert (d["step"], d["decision"], d["v1"]) == (0, "too few rows", "left out")


def test_samples_are_seeded():
    keys = [f"k{i:04d}" for i in range(1000)]
    a = retime.sample_unaffected(keys)
    assert len(a) == 300 and a == retime.sample_unaffected(list(reversed(keys)))
    pool = [(f"k{i:03d}", p) for i in range(100) for p in range(5)]
    c = retime.sample_controls(pool)
    assert len(c) == 150 and c == retime.sample_controls(list(reversed(pool)))
    assert retime.sample_unaffected(keys[:10]) == keys[:10]
