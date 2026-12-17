"""The run each summary counted (scripts/crowd/counted_runs.py) on a small made-up per-person table.

Needs pandas (not in the project environment):
    uv run --with pandas --with pytest python -m pytest tests/test_counted_runs.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

pd = pytest.importorskip("pandas")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "crowd"))
from counted_runs import counted_people, counted_runs, with_missing_rows  # noqa: E402


def people(key, machine, run, labels):
    return [{"video_key": key, "machine": machine, "run": run, "person_id": i, "predicted_crossing": True,
             "jaywalking_label": label} for i, label in enumerate(labels)]


@pytest.fixture
def table():
    rows = (people("seg_in", "a", "r1", ["JAYWALKING", "COMPLIANT", "NOT_EVALUATED"])
            + people("seg_twice", "a", "r1", ["JAYWALKING", "JAYWALKING"])      # run twice: the first run
            + people("seg_twice", "b", "r2", ["COMPLIANT", "JAYWALKING"])       # the second (the counted one)
            + people("seg_zero", "a", "r1", ["COMPLIANT"])                      # another run's crossing
            + people("seg_judged", "a", "r1", ["COMPLIANT", "NOT_EVALUATED", "NOT_EVALUATED"]))
    return pd.DataFrame(rows)


SUMMARIES = {
    "seg_in": {"jaywalking": 1, "compliant": 1, "detected": 3},
    "seg_twice": {"jaywalking": 1, "compliant": 1, "detected": 2},
    "seg_zero": {"jaywalking": 0, "compliant": 0, "detected": 0},
    "seg_missing": {"jaywalking": 2, "compliant": 5, "detected": 9},
    "seg_judged": {"jaywalking": 0, "compliant": 1, "detected": 2},       # detected differs: judged counts only
}


def test_three_cases_and_a_segment_run_twice(table):
    status = counted_runs(table, SUMMARIES)
    assert status["seg_in"].status == "in_table" and status["seg_in"].run == ("a", "r1")
    assert status["seg_twice"].run == ("b", "r2") and status["seg_twice"].by == "all counts"
    assert status["seg_zero"].status == "zero" and status["seg_zero"].run is None
    assert status["seg_zero"].fallback == ("a", "r1")
    assert status["seg_missing"].status == "missing" and status["seg_missing"].fallback is None
    assert status["seg_judged"].status == "in_table" and status["seg_judged"].by == "judged counts"


def test_the_summarys_own_run_wins_over_a_later_run_with_the_same_counts(table):
    twin = pd.concat([table, pd.DataFrame(people("seg_twice", "z", "r9", ["COMPLIANT", "JAYWALKING"]))])
    assert counted_runs(twin, SUMMARIES)["seg_twice"].run == ("z", "r9")            # by counts: the last run
    own = counted_runs(twin, SUMMARIES, {"seg_twice": {("b", "r2")}})["seg_twice"]
    assert own.run == ("b", "r2") and own.by == "summary's run"


def test_load_summaries_names_machine_and_runs(tmp_path):
    from counted_runs import load_summaries
    import json

    segment = {"video_key": "crowd_x_s000000_e000010", "jaywalking": 0, "compliant": 0, "detected": 0}
    first = {"failed_by_run": {"a_16bit": 0}, "segments": [segment]}
    (tmp_path / "summary_spike_3.json").write_text(json.dumps(first))
    (tmp_path / "summary_wsl5090.json").write_text(json.dumps({"failed_by_run": {"b": 0}, "segments": [segment]}))
    segments, runs_of = load_summaries(sorted(tmp_path.glob("*.json")))
    assert runs_of == {"crowd_x_s000000_e000010": {("spike", "a_16bit")}}


def test_counted_people_takes_one_run_and_never_fills_missing(table):
    rows = counted_people(table, SUMMARIES)
    judged = rows[rows.jaywalking_label.isin(["JAYWALKING", "COMPLIANT"])]
    assert judged.groupby("video_key").size().to_dict() == {"seg_in": 2, "seg_twice": 2, "seg_judged": 1}
    assert set(rows[rows.video_key == "seg_twice"].run) == {"r2"}
    assert "seg_missing" not in set(rows.video_key) and "seg_zero" not in set(rows.video_key)


def test_rebuilt_rows_fill_the_missing_run(table, tmp_path):
    extra = pd.DataFrame(people("seg_missing", "c", "r3", ["JAYWALKING"] * 2 + ["COMPLIANT"] * 5
                                + ["NOT_EVALUATED"] * 2) + people("seg_in", "a", "r1", ["JAYWALKING"]))
    extra.to_csv(tmp_path / "rebuilt.csv", index=False)
    full = with_missing_rows(table, tmp_path / "rebuilt.csv")
    assert len(full) == len(table) + 9   # the row of a run already in the table is not added again
    assert counted_runs(full, SUMMARIES)["seg_missing"].run == ("c", "r3")
    assert with_missing_rows(table, tmp_path / "absent.csv") is table
