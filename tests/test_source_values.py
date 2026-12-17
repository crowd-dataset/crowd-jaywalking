"""Reading values from result files at the precision of their writer (scripts/crowd/source_values.py)."""

import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("pandas")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "crowd"))

import source_values as sv  # noqa: E402


def results(tmp_path: Path, unrounded: str = "1020.0499") -> sv.Roots:
    g, full = tmp_path / "r" / "g", tmp_path / "r" / "full_precision" / "g"
    g.mkdir(parents=True)
    full.mkdir(parents=True)
    (g / "models.json").write_text(json.dumps({"fit": {"slope": -0.2104, "ci": [-0.301, -0.118]}, "n": 12}))
    (g / "countries.csv").write_text("country,hours,n\nAlpha,10.49,3\nBeta,1020.05,7\n", encoding="utf-8")
    (full / "countries.csv").write_text(f"country,hours,n\nAlpha,10.4912,3\nBeta,{unrounded},7\n", encoding="utf-8")
    return sv.Roots([tmp_path / "r"])


def row(file, column, where="", transform="x"):
    return {"id": "a", "source_file": f"g/{file}", "source_row": where, "source_column": column,
            "transform": transform, "decimals": "1", "rounding": ""}


def test_sources(tmp_path):
    roots = results(tmp_path)
    for r, want in ((row("models.json", "fit.ci[1]"), -0.118), (row("countries.csv", "n", "country=Beta"), 7),
                    (row("countries.csv", "n", "*", "sum(x)"), 10),
                    (row("models.json", "n", "", "100*x/j('n')"), 100)):
        assert sv.evaluate(r, roots, {}) == pytest.approx(want)


def test_first_root_with_the_file_wins(tmp_path):
    roots = results(tmp_path)
    other = tmp_path / "other"
    other.mkdir()
    (other / "models.json").write_text(json.dumps({"n": 5}))
    roots.maps.insert(0, {"g": other})
    assert roots.load("g/models.json") == {"n": 5}
    assert roots.path("g/countries.csv") == tmp_path / "r" / "g" / "countries.csv"


def precision(tmp_path: Path) -> sv.Precision:
    f = tmp_path / "precision.json"
    f.write_text(json.dumps({"files": {"g/countries.csv": {
        "attribute": "rounded", "decimals": 2, "full": "full_precision/g/countries.csv"}}}), encoding="utf-8")
    return sv.Precision(f)


def test_the_unrounded_copy_is_read_and_checked(tmp_path):
    r = row("countries.csv", "hours", "country=Beta")
    value = sv.evaluate_precise([r], results(tmp_path), precision(tmp_path))["a"][0]
    assert value == pytest.approx(1020.0499) and sv.as_printed(value, 1) == 1020.0  # 1020.05 would give 1020.1
    wrong = sv.evaluate_precise([r], results(tmp_path / "b", "1020.2"), precision(tmp_path))["a"]
    assert wrong[0] is None and "does not round" in wrong[2]


def test_rounding():
    assert sv.as_printed(0.125, 2) == 0.13 and sv.as_printed(-0.125, 2) == -0.13 and sv.is_tie(0.125, 2)
    grid = {"rounding": "grid", "decimals": "2"}
    assert sv.decimals(grid, 0.305) == 3 and sv.decimals(grid, 0.3) == 2
