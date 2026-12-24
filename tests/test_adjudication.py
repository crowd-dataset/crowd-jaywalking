"""Task F (adjudication): the disputed items of two reviewers, the served list (grouped, seeded, blind), and the
"adjudicated" reference rule of hand_check.py, on made-up answers."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "review"))
sys.path.insert(0, str(ROOT / "scripts" / "crowd"))

import make_adjudication_check as m  # noqa: E402

SAMPLES = {
    "claims": [{"claim_id": "c1", "country": "A", "locality": "a"},
               {"claim_id": "c2", "country": "A", "locality": "a"},
               {"claim_id": "c3", "country": "A", "locality": "a"}],
    "audit": [{"window_id": "w1", "clip_id": "k1", "country": "B", "locality": "b"},
              {"window_id": "w2", "clip_id": "k2", "country": "B", "locality": "b"}],
    "law": [{"claim_id": "c1", "country": "A", "locality": "a", "conditions": '[["X1", "t"], ["X2", "u"]]'}],
    "marking": [{"claim_id": "d1", "country": "C", "locality": "c"}],
}
LEFT = {"claims": {"c1": {"q1": "yes", "q2": "no"}, "c2": {"q1": "yes", "q2": "unclear"}, "c3": {"q1": "no"}},
        "audit": {"w1": {"q1": "none", "q2": "yes"}, "w2": {"q1": "marked", "q2": "unclear"}},
        "law": {"c1": {"X1": "yes", "X2": "no"}}, "marking": {"d1": {"q1": "yes", "q2": "yes"}}}
RIGHT = {"claims": {"c1": {"q1": "yes", "q2": "yes"}, "c2": {"q1": "no"}, "c3": {"q1": "no"}},
         "audit": {"w1": {"q1": "signalised", "q2": "no"}, "w2": {"q1": "marked", "q2": "yes"}},
         "law": {"c1": {"X1": "yes", "X2": "yes"}}, "marking": {"d1": {"q1": "yes", "q2": "no"}}}


def test_only_decided_answers_that_differ_are_disputed():
    rows = m.disputes(SAMPLES, LEFT, RIGHT)
    got = [(r["kind"], r["source"], r["measure"]) for r in rows]
    # c2: undecided against not_crossing is not a dispute; w2: demand unclear is not; X1 agrees
    assert got == [("claims", "c1", "class"), ("audit", "w1", "q1"), ("audit", "w1", "q2"), ("law", "c1", "X2"),
                   ("marking", "d1", "class")]


def test_items_are_grouped_by_task_and_carry_no_answer():
    rows = m.disputes(SAMPLES, LEFT, RIGHT)
    served = m.items(rows, SAMPLES, seed=1)
    assert [i["kind"] for i in served] == ["claims", "audit", "law", "marking"]
    assert [i["item_id"] for i in served] == ["f001", "f002", "f003", "f004"]
    assert json.loads(served[1]["asked"]) == ["q1", "q2"] and served[1]["clip_id"] == "k1"
    assert json.loads(served[2]["asked"]) == ["X2"] and json.loads(served[0]["asked"]) == ["q1", "q2"]
    assert not {"left", "right", "measure"} & set(served[0])
    many = [{"kind": "claims", "source": f"c{k}", "measure": "class"} for k in range(30)]
    samples = {**SAMPLES, "claims": [{"claim_id": f"c{k}", "country": "A", "locality": "a"} for k in range(30)]}
    first, again = m.items(many, samples, seed=5), m.items(many, samples, seed=5)
    assert [i["source"] for i in first] == [i["source"] for i in again] != [f"c{k}" for k in range(30)]


def test_adjudicated_reference_rule(tmp_path):
    import hand_check as h

    raters = {"reviewer_1": {"a": "confirmed", "b": "confirmed", "c": "undecided", "d": "confirmed"},
              "reviewer_3": {"a": "confirmed", "b": "at_facility", "c": "confirmed", "d": "not_crossing"}}
    ref = h.adjudicated_reference(raters, {"b": "not_crossing", "d": "undecided", "c": "confirmed"})
    assert ref == {"a": "confirmed", "b": "not_crossing"}  # c: undecided by one reviewer; d: adjudicator unclear
    (tmp_path / "adjudication").mkdir()
    (tmp_path / "adjudication" / "sample.csv").write_text(
        "item_id,kind,source,clip_id,country,locality,asked\n"
        'f001,claims,c1,,A,a,"[""q1"", ""q2""]"\nf002,audit,w1,k1,B,b,"[""q2""]"\n'
        'f003,law,c1,,A,a,"[""X2""]"\nf004,marking,d1,,C,c,"[""q1"", ""q2""]"\n')
    (tmp_path / "answers_adjudication_reviewer_5.json").write_text(json.dumps(
        {"f001": {"q1": "yes", "q2": "no"}, "f002": {"q2": "yes"}, "f003": {"X2": "no"}, "f004": {"q1": "no"}}))
    labels = h.adjudicator_labels(tmp_path, "5")
    assert labels["claims"]["class"] == {"c1": "confirmed"} and labels["claims"]["q1"] == {"c1": "yes"}
    assert labels["audit"] == {"facility": {}, "demand": {"w1": "yes"}}
    assert labels["law"]["condition"] == {("c1", "X2"): "no"} and labels["marking"]["class"] == {"d1": "not_crossing"}

    class Args:
        reference_rule, adjudicator, answers = "adjudicated", "5", tmp_path

    refer = h.reference_rule(Args)
    law = {"reviewer_1": {("c1", "X1"): "yes", ("c1", "X2"): "no"}, "reviewer_3": {("c1", "X1"): "yes",
                                                                                   ("c1", "X2"): "yes"}}
    assert refer(law, "law", "condition") == {("c1", "X1"): "yes", ("c1", "X2"): "no"}
    Args.reference_rule = "majority"
    assert h.reference_rule(Args)(law, "law", "condition") == {("c1", "X1"): "yes"}
