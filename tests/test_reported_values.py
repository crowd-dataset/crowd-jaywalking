"""scripts/crowd/reported_values.py and the registers it reads."""

import csv
import json
import re
import sys
from pathlib import Path

import pytest

pytest.importorskip("pandas")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "crowd"))

import redo_all  # noqa: E402
import reported_values as rv  # noqa: E402
from source_values import read_table  # noqa: E402

FIELDS = ["name", "topic", "row", "column", "decimals", "rounding", "source_file", "source_row", "source_column",
          "transform"]


def write(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fields, restval="")
        w.writeheader()
        w.writerows(rows)


def setup(tmp_path, missing=False):
    out, old = tmp_path / "out", tmp_path / "old"
    (out / "docs").mkdir(parents=True)
    old.mkdir()
    (out / "docs" / "t.csv").write_text("country,n,slope\nAlpha,1234,-0.256\nBeta,5,0.5\n", encoding="utf-8")
    (old / "s.json").write_text('{"share": 0.315}', encoding="utf-8")
    (tmp_path / "inputs.json").write_text(json.dumps({"stored": {"earlier": str(old)}}), encoding="utf-8")
    base = {"decimals": 0, "transform": "x", "source_file": "docs/t.csv", "source_row": "country=Alpha"}
    rows = [
        {**base, "name": "People, Alpha", "topic": "Countries", "row": "Alpha", "column": "People",
         "source_column": "n"},
        {**base, "name": "Slope, Alpha", "topic": "Countries", "row": "Alpha", "column": "Slope",
         "source_column": "slope", "decimals": 2},
        {**base, "name": "Share of people (%)", "topic": "Totals", "source_file": "earlier/s.json", "source_row": "",
         "source_column": "share", "transform": "100*x", "decimals": 1},
        {**base, "name": "P value of the share", "topic": "Totals", "source_column": "n", "transform": "x/10**9",
         "decimals": 2, "rounding": "p"},
    ]
    if missing:
        rows.append({**base, "name": "People, Gamma", "topic": "Countries", "source_file": "docs/none.csv",
                     "source_column": "n"})
    write(tmp_path / "values.csv", rows, FIELDS)
    write(tmp_path / "figures.csv",
          [{"name": "Figure: people by country", "command": "docs/plot", "file": "docs/t.csv"},
           {"name": "Figure: example", "stored": str(old / "s.json")}],
          ["name", "command", "file", "stored"])
    (tmp_path / "precision.json").write_text("{}", encoding="utf-8")
    return ["--output-root", str(out), "--inputs", str(tmp_path / "inputs.json"), "--values",
            str(tmp_path / "values.csv"), "--figures", str(tmp_path / "figures.csv"), "--precision",
            str(tmp_path / "precision.json")]


def test_prints_tables_values_and_stored_results(tmp_path, capsys):
    assert rv.main(setup(tmp_path)) == 0
    text = capsys.readouterr().out
    assert "\nCountries\n" in text and [x.split() for x in text.splitlines() if x.startswith("  Alpha")] == [
        ["Alpha", "1,234", "\N{MINUS SIGN}0.26"]]
    assert "Share of people (%): 31.5  (read from stored result: " in text and "s.json" in text
    assert "P value of the share: 1.2e\N{MINUS SIGN}06" in text
    assert "Figure: people by country: made by docs/plot" in text
    assert "4 values: 3 made in this run, 1 read from stored results, 0 not available" in text
    assert (tmp_path / "out" / "reported_values.txt").read_text(encoding="utf-8") == text


def test_a_missing_value_is_an_error(tmp_path, capsys):
    assert rv.main(setup(tmp_path, missing=True)) == 1
    assert "NOT AVAILABLE People, Gamma: docs/none.csv" in capsys.readouterr().out


def test_every_recorded_result_says_where_from_and_why():
    recorded = json.loads((ROOT / "configs" / "recorded_results.json").read_text(encoding="utf-8"))
    used = {r["source_column"].removesuffix(".value")
            for r in read_table(ROOT / "configs" / "reported_values.csv")
            if r["source_file"] == "configs/recorded_results.json"}

    def leaves(d, path=""):
        for k, v in d.items():
            if not k.startswith("_"):
                yield from [path + k] if "value" in v else leaves(v, f"{path}{k}.")

    for name, group in recorded.items():
        assert name.startswith("_") or (group["_source"] and group["_why"])
    assert set(leaves(recorded)) - used == {  # read inside a transformation, and by plot_jaad_evaluation.py
        "jaad_claims.accepted_by_hand", "jaad_claims.eligible_confirmed_as_crossing"}


def test_sources_are_made_by_the_driver_or_stored():
    inputs = redo_all.read_inputs(redo_all.INPUTS)
    made = {"docs", "docs_same_windows", "release", "countries", "localities", "facility_types", "map", "primary",
            "spacing", "city_map", "label_forms_e_f", "where", "timing_robustness", "final_data", "run_counts",
            "box_timing", "hand_check", "recall_correction", "spacing_threshold", "upload_years", "psi_drivers",
            "city_map_controls", "camera_robustness", "definition_alignment", "map_audit_agreement"}
    for r in read_table(ROOT / "configs" / "reported_values.csv"):
        group = r["source_file"].split("/")[0]
        assert group in made or group in inputs["stored"] or r["source_file"] in inputs["stored"], r["name"]


def test_names_are_unique_and_describe_the_value():
    words = re.compile(r"(?i)manuscript|supplement|\bpaper\b|\bfig\.|\b(fig|figure|table|note) \d|[{}\[\]=|]")
    for file in ("reported_values.csv", "figures_and_tables.csv"):
        names = [r["name"] for r in read_table(ROOT / "configs" / file)]
        assert len(names) == len(set(names))
        for n in names:
            assert n and not words.search(n), n
    values = read_table(ROOT / "configs" / "reported_values.csv")
    cells = [(r["topic"], r["row"], r["column"]) for r in values if r["row"]]
    assert len(cells) == len(set(cells)) and all(c for _, _, c in cells)


def test_figures_name_commands_of_the_driver(tmp_path):
    inputs = redo_all.read_inputs(redo_all.INPUTS)
    names = {f"{step}/{name}" for step, name, _ in redo_all.plan(tmp_path, inputs, tmp_path / "rules.json")}
    for r in read_table(ROOT / "configs" / "figures_and_tables.csv"):
        assert bool(r["command"]) != bool(r["stored"])
        for c in r["command"].replace(" and ", ", ").split(", ") if r["command"] else []:
            assert c in names, c
