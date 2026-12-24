"""Task E of the hand check (candidates stage 2 did not count): allocation with a floor, the seeded walk with reserves,
the served list, the media rule, and the weighted scoring with the stage-2 recall ratio, on made-up data."""

import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "review"))
sys.path.insert(0, str(ROOT / "scripts" / "crowd"))

import make_rejected_check as m  # noqa: E402


def test_allocation_keeps_the_floor_and_is_proportional_elsewhere():
    sizes = {("low", "x"): 9208, ("low", "c"): 5621, ("low", "u"): 111, ("mid", "x"): 3763, ("mid", "c"): 21204,
             ("mid", "u"): 167, ("high", "x"): 3876, ("high", "c"): 32995, ("high", "u"): 117}
    n = m.allocate(sizes, 300, 20)
    assert sum(n.values()) == 300 and min(n.values()) == 20
    big = [c for c in sizes if n[c] > 20]
    ratio = [n[c] / sizes[c] for c in big]
    assert max(ratio) / min(ratio) < 1.05  # proportional among the cells above the floor
    assert m.allocate({"a": 5, "b": 1000, "c": 0}, 100, 20) == {"a": 5, "b": 95, "c": 0}
    assert m.allocate({"a": 10, "b": 20}, 300, 20) == {"a": 10, "b": 20}  # population smaller than the total


def test_walk_takes_placeable_people_and_reserves_in_order():
    order = list(range(20))
    sample, spare, skipped = m.take(order, lambda p: p % 3 != 0, 4, 3)
    assert sample == [1, 2, 4, 5] and spare == [7, 8, 10] and skipped == 4
    a = m.cell_rng(1, ("low", "x")).sample(range(50), 50)
    assert a == m.cell_rng(1, ("low", "x")).sample(range(50), 50) != m.cell_rng(1, ("low", "c")).sample(range(50), 50)
    assert m.reserves(20) == 5 and m.reserves(60) == 15 and m.reserves(0) == 0
    assert m.reserves(94, 0.15, 3) == 15  # the first draw's reserves
    assert m.fixed({("low", "not_crossing"): 9208, ("low", "UNCERTAIN"): 11, ("mid", "COMPLIANT"): 50}) == {
        ("low", "not_crossing"): 60, ("low", "UNCERTAIN"): 11, ("mid", "COMPLIANT"): 20}


def test_served_list_replaces_a_failed_item_by_the_next_reserve_of_its_cell():
    rows = [{"claim_id": "e1", "cell": "a", "role": "sample", "order_in_cell": 1},
            {"claim_id": "e2", "cell": "a", "role": "sample", "order_in_cell": 2},
            {"claim_id": "e3", "cell": "a", "role": "reserve", "order_in_cell": 3},
            {"claim_id": "e4", "cell": "a", "role": "reserve", "order_in_cell": 4},
            {"claim_id": "e5", "cell": "b", "role": "sample", "order_in_cell": 1},
            {"claim_id": "e6", "cell": "b", "role": "reserve", "order_in_cell": 2}]
    status = {"e1": "ok", "e2": "failed", "e3": "not shown", "e4": "ok", "e5": "ok", "e6": "ok"}
    assert [r["claim_id"] for r in m.served_items(rows, status)] == ["e1", "e4", "e5"]
    assert m.media_ok("ok, 8 pictures, box on 148 of 296 clip frames") == "ok"
    assert m.media_ok("ok, 8 pictures, box on 10 of 296 clip frames").startswith("box on under half")
    assert m.media_ok("ok, 6 pictures, box on 108 of 420 clip frames", 200) == "ok"
    assert m.track_in_clip([100, 400], 150, 350) == 201 and m.track_in_clip([100, 400], 0, 120) == 21
    assert m.media_ok("not shown: in a cut") == "not shown: in a cut"


@pytest.fixture()
def made_up():
    """Two cells of the crossing step and one COMPLIANT cell, with known answers."""
    import hand_check as h

    info, ref = {}, {}
    plan = {"low|not_crossing": (1000, ["confirmed"] * 2 + ["not_crossing"] * 8),
            "high|UNCERTAIN": (100, ["confirmed"] * 5 + ["at_facility"] * 5),
            "high|COMPLIANT": (5000, ["at_facility"] * 9 + ["confirmed"] * 1 + ["undecided"])}
    n = 0
    for cell, (size, answers) in plan.items():
        for a in answers:
            n += 1
            item = f"e{n:03d}"
            info[item] = {"cell": cell, "label": cell.split("|")[1], "N_cell": size, "weight": size / len(answers),
                          "third_gemma": "low"}
            ref[item] = a
    return h, info, ref


def test_weighted_miss_rates_and_the_recall_ratio(made_up):
    h, info, ref = made_up
    labels = {"JAYWALKING": 800, "COMPLIANT": 5000}
    values, gemma = h.rejected_estimates(info, ref, labels, precision=0.9, draws=200, seed=1)
    step = (1000 * 0.2 + 100 * 0.5) / 1100
    assert values["rejected_miss_unmarked_not_crossing"]["value"] == pytest.approx(0.2)
    assert values["rejected_miss_unmarked_COMPLIANT"]["value"] == pytest.approx(0.1)
    assert values["rejected_miss_unmarked_all"]["value"] == pytest.approx((200 + 50 + 500) / 6100)
    missed_u, missed_m = 1000 * 0.2 + 100 * 0.5, 100 * 0.5
    assert values["rejected_missed_unmarked_by_crossing_step"]["value"] == pytest.approx(missed_u)
    assert missed_u / 1100 == pytest.approx(step)
    r_u = 720 / (720 + missed_u)
    r_m = 4500 / (4500 + missed_m)
    assert values["rejected_stage2_recall_ratio"]["value"] == pytest.approx(r_u / r_m)
    v = values["rejected_stage2_recall_ratio"]
    assert v["low"] <= v["value"] <= v["high"]
    assert 0 <= values["rejected_stage2_recall_ratio_p"]["value"] <= 1
    assert values["rejected_cell_low_not_crossing_miss_unmarked"]["k"] == 2
    assert values["rejected_cell_high_compliant_miss_unmarked"]["n"] == 10  # the undecided item is left out
    assert gemma["low"]["unmarked"]["n"] == 30  # 31 items, one undecided
    assert not math.isnan(values["rejected_miss_at_facility_all"]["value"])


def test_task_e_reviewers_are_given_apart():
    import hand_check as h

    given, own = h.per_task(["1", "law=1,3", "rejected=4"])
    assert given["rejected"] == ["4"] and given["claims"] == ["1"] and own == {"law", "rejected"}
    assert "rejected" not in h.per_task(["1"])[0]


def test_task_e_is_scored_from_the_form_files(tmp_path, made_up):
    import json

    h, info, ref = made_up
    assert h.score_rejected(tmp_path, ["4"], tmp_path / "out", 0.9) == ({}, {})
    folder = tmp_path / "rejected"
    folder.mkdir()
    rows = [{"claim_id": i, **v, "role": "sample"} for i, v in info.items()]
    with (folder / "rejected_sample.csv").open("w") as f:
        f.write(",".join(rows[0]) + "\n" + "".join(",".join(str(v) for v in r.values()) + "\n" for r in rows))
    (folder / "sample.csv").write_text("claim_id,country,locality\n" + "".join(f"{i},A,a\n" for i in info))
    (folder / "rejected_draw.json").write_text(json.dumps({"final_data_labels": {"JAYWALKING": 800,
                                                                                 "COMPLIANT": 5000}}))
    q = {"confirmed": ("yes", "no"), "not_crossing": ("no", ""), "at_facility": ("yes", "yes"),
         "undecided": ("unclear", "")}
    answers = {i: {"q1": q[a][0], "q2": q[a][1], "comment": ""} for i, a in ref.items()}
    (tmp_path / "answers_rejected_reviewer_4.json").write_text(json.dumps(answers))
    values, _ = h.score_rejected(tmp_path, ["4"], tmp_path / "out", 0.9)
    assert values["rejected_with_reference"]["value"] == 31 and values["rejected_shown"]["value"] == 31
    assert values["rejected_miss_unmarked_not_crossing"]["value"] == pytest.approx(0.2)
    assert (tmp_path / "out" / "exports" / "rejected.csv").is_file()
