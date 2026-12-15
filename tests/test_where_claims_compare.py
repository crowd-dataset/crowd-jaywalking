"""Tests for the comparison of the model's `crossed` with question 1 of the claim task
(scripts/crowd/where_claims_compare.py), on MADE-UP exports only (no reviewer answer is read)."""

import csv
import io
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "crowd"))

pytest.importorskip("numpy")
import where_claims_compare as wc  # noqa: E402


def made_up():
    """10 claims: c01-c05 on a road for the model, c06-c08 not on a road, c09 cannot tell, c10 not coded."""
    crossed = ["car_road"] * 4 + ["side_road"] + ["not_a_road"] * 3 + ["cannot_tell"]
    answers = [{"item_id": f"c{i:02d}", "model": m, "crossed": c, "error": ""}
               for m in wc.MODELS for i, c in enumerate(crossed, start=1)]
    r1 = ["yes", "yes", "yes", "yes", "no", "no", "no", "yes", "unclear", "yes"]
    r2 = ["yes", "yes", "no", "yes", "", "no", "no", "no", "yes", "yes"]
    export = io.StringIO()
    w = csv.writer(export)
    w.writerow(["claim_id", "rater", "crosses_carriageway", "crossing_facility_at_crossing", "comment"])
    for rater, values in (("reviewer_1", r1), ("reviewer_2", r2)):
        for i, v in enumerate(values, start=1):
            w.writerow([f"c{i:02d}", rater, v, "no" if v else "", ""])
    export = list(csv.DictReader(io.StringIO(export.getvalue())))
    income = {f"c{i:02d}": ("High income" if i <= 5 else "Low income") for i in range(1, 11)}
    return answers, export, income


def test_reviewer_one():
    answers, export, income = made_up()
    rows = wc.compare(answers, export, income, draws=50)
    r = next(x for x in rows if x["model"] == wc.MODELS[0] and x["reviewers"] == "reviewer_1"
             and x["income_group"] == "all")
    # reviewer 1: yes c01-c04 (on), c08 (not); no c05 (on), c06-c07 (not); unclear c09 (cannot tell); c10 not coded
    assert r["table"]["yes"] == {"on_road": 4, "not_on_road": 1, "cannot_tell": 0}
    assert r["table"]["no"] == {"on_road": 1, "not_on_road": 2, "cannot_tell": 0}
    assert r["table"]["unclear"] == {"on_road": 0, "not_on_road": 0, "cannot_tell": 1}
    assert r["n_used"] == 8 and r["sensitivity"] == pytest.approx(2 / 3) and r["specificity"] == pytest.approx(0.8)
    assert -1 <= r["kappa_low"] <= r["kappa"] <= r["kappa_high"] <= 1


def test_unanswered_shared_and_groups():
    answers, export, income = made_up()
    rows = wc.compare(answers, export, income, draws=20)
    r2 = next(x for x in rows if x["reviewers"] == "reviewer_2" and x["income_group"] == "all")
    assert r2["unanswered"] == 1
    shared = next(x for x in rows if x["reviewers"] == "shared reviewer_1 & reviewer_2" and x["income_group"] == "all"
                  and x["model"] == wc.MODELS[0])
    # both yes: c01 c02 c04 c10 (c10 not coded); both no: c06 c07
    assert shared["table"]["yes"]["on_road"] == 3 and shared["table"]["no"]["not_on_road"] == 2
    assert shared["sensitivity"] == 1 and shared["specificity"] == 1 and shared["kappa"] == 1
    low = next(x for x in rows if x["reviewers"] == "reviewer_1" and x["income_group"] == "Low income"
               and x["model"] == wc.MODELS[0])
    assert low["n"] == 4  # c06-c09 coded and answered


def test_command(tmp_path, monkeypatch):
    answers, export, income = made_up()
    for name, rows in (("answers.csv", answers), ("export.csv", export)):
        with (tmp_path / name).open("w", newline="") as handle:
            w = csv.DictWriter(handle, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    with (tmp_path / "claims.csv").open("w") as handle:
        handle.write("claim_id,country\n" + "".join(f"c{i:02d},{'A' if i <= 5 else 'B'}\n" for i in range(1, 11)))
    with (tmp_path / "measures.csv").open("w") as handle:
        handle.write("country,wb_income_group\nA,High income\nB,Low income\n")
    monkeypatch.setattr(sys, "argv", ["x", str(tmp_path / "answers.csv"), str(tmp_path / "export.csv"),
                                      str(tmp_path / "out"), "--claims", str(tmp_path / "claims.csv"), "--measures",
                                      str(tmp_path / "measures.csv"), "--draws", "20"])
    wc.main()
    out = list(csv.DictReader((tmp_path / "out/claims_crossed_vs_q1.csv").open()))
    assert len(out) == 2 * 3 * 5 and "no_not_on_road" in out[0]
