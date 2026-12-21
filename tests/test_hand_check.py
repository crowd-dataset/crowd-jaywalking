"""Tests of scripts/review/hand_check.py: the reference answer per item, the labels and the exports."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "review"))

hand_check = pytest.importorskip("hand_check")
score_review = pytest.importorskip("score_review")


def test_reference_of_one_reviewer_is_that_reviewers_label():
    one = {"reviewer_1": {"a": "confirmed", "b": "not_crossing", "c": "undecided"}}
    assert hand_check.reference(one) == one["reviewer_1"]


def test_reference_of_two_reviewers_needs_both():
    two = {"reviewer_1": {"a": "confirmed", "b": "confirmed", "c": "confirmed"},
           "reviewer_2": {"a": "confirmed", "b": "at_facility"}}
    assert hand_check.reference(two) == {"a": "confirmed"}


def test_reference_of_three_reviewers_is_the_label_of_at_least_two():
    three = {"reviewer_1": {"a": "confirmed", "b": "confirmed", "c": "confirmed"},
             "reviewer_2": {"a": "confirmed", "b": "at_facility", "c": "at_facility"},
             "reviewer_3": {"a": "not_crossing", "b": "not_crossing"}}
    assert hand_check.reference(three) == {"a": "confirmed"}


def test_classes_match_score_review():
    for q1 in ("yes", "no", "unclear", ""):
        for q2 in ("yes", "no", "unclear", ""):
            c = hand_check.claim_class(q1, q2)
            wrong = c in ("not_crossing", "at_facility")
            label = score_review.label({"crosses_carriageway": q1, "crossing_facility_at_crossing": q2})
            assert (label == "wrong") == wrong and (label == "confirmed") == (c == "confirmed")
            m = hand_check.marking_class(q1, q2)
            mlabel = score_review.marking_label({"crosses_carriageway": q1, "crossing_facility_at_crossing": q2})
            assert (mlabel == "wrong") == (m in ("not_crossing", "no_facility"))


def test_wilson_interval_matches_rounded_one():
    for k, n in ((234, 269), (0, 17), (17, 17)):
        low, high = hand_check.wilson_full(k, n)
        assert [round(low, 3), round(high, 3)] == score_review.wilson(k, n)


def test_weighted_shares_match_score_review():
    info = {f"d{i:03d}": {"claim_id": f"d{i:03d}", "country": f"C{i % 5}", "stratum": str(1 + i % 3),
                          "labels_in_country": str(10 + 7 * (i % 5))} for i in range(30)}
    labels = {k: ("wrong" if i % 4 == 0 else "confirmed") for i, k in enumerate(info)}
    full = hand_check.weighted_shares(labels, info)
    rounded = score_review.marking_estimates(labels, info)
    assert round(full["mean_over_countries"][0], 3) == rounded["mean_over_countries"]
    assert [round(x, 3) for x in full["label_weighted"][1:]] == rounded["label_weighted_ci95"]


def test_exports_follow_the_form(tmp_path: Path):
    folder = tmp_path / "answers"
    for task, header, rows in (("claims", ["claim_id", "continent", "country"], [["c001", "Asia", "India"]]),
                               ("audit", ["window_id", "clip_id", "country"], [["w001", "x", "India"]]),
                               ("law", ["claim_id", "country", "locality", "conditions"],
                                [["c001", "India", "Delhi", json.dumps([["R1", "text"], ["R2", "text"]])]]),
                               ("marking", ["claim_id", "country", "locality"], [["d001", "India", "Delhi"]])):
        (folder / task).mkdir(parents=True)
        with (folder / task / "sample.csv").open("w", newline="") as h:
            csv.writer(h).writerows([header, *rows])
    (folder / "answers_claims_reviewer_1.json").write_text(json.dumps({"c001": {"q1": "yes", "q2": "no"}}))
    (folder / "answers_law_reviewer_1.json").write_text(json.dumps({"c001": {"R1": "yes", "comment": "x"}}))
    paths = hand_check.exports(folder, ["1", "2"], tmp_path / "out")
    claims = score_review.read(paths["claims"])
    assert claims == [{"claim_id": "c001", "rater": "reviewer_1", "crosses_carriageway": "yes",
                       "crossing_facility_at_crossing": "no", "comment": ""}]
    law = score_review.read(paths["law"])
    assert [(r["condition"], r["answer"]) for r in law] == [("R1", "yes"), ("R2", "")]
    assert score_review.read(paths["audit"]) == []
    assert paths["claims"].read_bytes().startswith(b"\xef\xbb\xbf")
