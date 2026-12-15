"""Task A broken down by replaced clips and by track kind, on made-up answers only."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "review"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "crowd"))

from score_claims_breakdown import breakdown, replaced_items  # noqa: E402

SAMPLE = [{"claim_id": f"x{i}", "continent": "Europe"} for i in range(1, 7)]
YES = {"crosses_carriageway": "yes", "crossing_facility_at_crossing": "no"}
NO = {"crosses_carriageway": "no", "crossing_facility_at_crossing": ""}
ANSWERS = [{"claim_id": "x1", "rater": "1", **YES}, {"claim_id": "x2", "rater": "1", **NO},
           {"claim_id": "x3", "rater": "1", **YES}, {"claim_id": "x4", "rater": "1", **YES},
           {"claim_id": "x2", "rater": "2", **YES}, {"claim_id": "x9", "rater": "1", **NO}]
RECORDS = [[{"task": "A", "item": "x2", "reviewer_1_answer_reopened": "0"},
            {"task": "A", "item": "x3", "reviewer_1_answer_reopened": "1"},
            {"task": "B", "item": "x4", "reviewer_1_answer_reopened": "0"}]]
KINDS = {"x1": "one tracker id", "x2": "pieces joined", "x3": "pieces joined"}


def test_replaced_items_and_reopened_raters():
    assert replaced_items(RECORDS) == {"x2": set(), "x3": {"1"}}


def test_answers_on_old_clips_are_left_out_without_times():
    report = breakdown(SAMPLE, ANSWERS, replaced_items(RECORDS), KINDS)
    one = report["1"]
    assert one["all"]["answered"] == 4  # x9 is not in the sample
    assert one["answers_on_replaced_clips"] == 1  # x2 was replaced and rater 1's answer was not reopened
    assert one["without_answers_on_replaced_clips"]["confirmed"] == 3
    assert one["by_track_kind"]["pieces joined"]["answered"] == 2
    assert one["by_track_kind_without"]["pieces joined"]["answered"] == 1
    assert one["by_track_kind"]["unknown"]["answered"] == 1
    assert report["2"]["answers_on_replaced_clips"] == 1


def test_an_explicit_list_of_old_answers_wins():
    report = breakdown(SAMPLE, ANSWERS, replaced_items(RECORDS), KINDS, answered_before={("1", "x2")})
    assert report["1"]["answers_on_replaced_clips"] == 1
    assert report["2"]["answers_on_replaced_clips"] == 0
