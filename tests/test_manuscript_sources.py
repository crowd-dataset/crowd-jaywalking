"""scripts/crowd/manuscript_sources.py on a toy manuscript and toy result files."""

import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("pandas")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "crowd"))

import manuscript_sources as ms  # noqa: E402

TEXT = r"""\documentclass{article}
\begin{document}
% a comment with 12.5 in it
We found 1{,}234 crossings in 67 countries (Fig.~\ref{fig:2}); the slope was $-0.21$
(95\% interval $-0.30$ to $-0.12$).
The share was 31.5\% \cite{x2020}.
\begin{table}
\begin{tabular}{lrr}
Country & Hours & Share \\
Alpha & 10.5 & 12.0 \\
Beta & 1{,}020.0 & 8.5 \\
\end{tabular}
\label{tab:toy}
\end{table}
\end{document}
"""


def toy(tmp_path: Path, slope: float = -0.2104, n: int = 1234, beta_hours: float = 1020.0):
    tmp_path.mkdir(parents=True, exist_ok=True)
    text = tmp_path / "main.tex"
    text.write_text(TEXT, encoding="utf-8")
    res = tmp_path / "results" / "g"
    res.mkdir(parents=True, exist_ok=True)
    (res / "models.json").write_text(json.dumps({"fit": {"slope": slope, "ci": [-0.301, -0.118]}, "n": n}))
    (res / "countries.csv").write_text(
        f"country,hours,share,unmarked\nAlpha,10.49,0.1204,3\nBeta,{beta_hours},0.0851,7\n", encoding="utf-8")
    return text, tmp_path / "results"


def table(text_path: Path) -> list[dict]:
    text, masked, toks = ms.read_text(text_path)
    by = {t[2]: t for t in toks}
    J = "g/models.json"

    def r(printed, **kw):
        return ms._row(by[printed], masked, **kw)

    rows = [r("1{,}234", kind="result", source_file=J, source_column="n"),
            r("67", kind="design"),
            r("$-0.21", kind="result", source_file=J, source_column="fit.slope"),
            r("95\\%", kind="parameter"),
            r("$-0.30", kind="result", source_file=J, source_column="fit.ci[0]"),
            r("$-0.12", kind="result", source_file=J, source_column="fit.ci[1]"),
            r("31.5\\%", kind="derived", source_file="derived", transform="100*r_share/(r_share+1)*0+31.5")]
    rows[-1]["id"] = "pct"
    rows[2]["id"] = "share"
    specs = {"tab:toy": {"file": "g/countries.csv", "key": "country",
                         "columns": [None, [{"col": "hours"}], [{"col": "share", "t": "100*x"}]]}}
    return rows + ms.table_specs_rows(text, masked, toks, specs)


def test_tokens_mask_markup(tmp_path):
    text, masked, toks = ms.read_text(toy(tmp_path)[0])
    printed = [t[2] for t in toks]
    assert "12.5" not in printed  # comment
    assert "2020" not in printed and "2" not in printed  # \cite, \ref
    assert "1{,}234" in printed and "1{,}020.0" in printed
    t = next(t for t in toks if t[2] == "$-0.21")
    assert t[3] == pytest.approx(-0.21) and t[4] == 2


def test_check_accepted(tmp_path):
    text_path, _ = toy(tmp_path)
    rows = table(text_path)
    _, root = toy(tmp_path / "other", slope=-0.2160)
    sid = next(r["id"] for r in rows if r["printed"] == "$-0.21")
    results, _ = ms.check(text_path, rows, ms.Roots([root]), {sid: "looked at"})
    assert {r["printed"]: r["status"] for r in results}["$-0.21"] == "accepted: looked at"


def test_check_verifies_and_flags(tmp_path):
    text_path, root = toy(tmp_path)
    rows = table(text_path)
    results, unmapped = ms.check(text_path, rows, ms.Roots([root]))
    status = {r["printed"]: r["status"] for r in results if r["kind"] in ("result", "derived")}
    assert status["$-0.21"] == "verified" and status["1{,}234"] == "verified"
    assert status["10.5"] == "verified" and status["12.0"] == "verified" and status["8.5"] == "verified"
    assert status["31.5\\%"] == "verified"
    assert unmapped == []
    text_path, root = toy(tmp_path, slope=-0.2160)
    results, _ = ms.check(text_path, rows, ms.Roots([root]))
    assert {r["printed"]: r["status"] for r in results}["$-0.21"] == "differs"


def test_anchor_survives_edit_elsewhere(tmp_path):
    text_path, root = toy(tmp_path)
    rows = table(text_path)
    text_path.write_text(TEXT.replace("\\begin{document}\n", "\\begin{document}\nA new line with 3 numbers 4 5.\n"),
                         encoding="utf-8")
    results, unmapped = ms.check(text_path, rows, ms.Roots([root]))
    by = {r["printed"]: r for r in results}
    assert by["$-0.21"]["status"] == "verified" and by["$-0.21"]["line_now"] == 5 and by["$-0.30"]["line_now"] == 6
    assert sorted(u["printed"] for u in unmapped) == ["3", "4", "5"]


def test_propose_replaces_by_position(tmp_path):
    text_path, _ = toy(tmp_path)
    rows = table(text_path)
    _, new_root = toy(tmp_path / "new", slope=-0.257, n=2001, beta_hours=1000.04)
    diff, _, changes = ms.propose(text_path, rows, ms.Roots([new_root]))
    changed = {c["old"]: c["new"] for c in changes if c["status"] == "changed"}
    assert changed == {"1{,}234": "2{,}001", "$-0.21": "$-0.26", "1{,}020.0": "1{,}000.0"}
    assert "+We found 2{,}001 crossings in 67 countries" in diff
    assert "12.0" in diff  # the unchanged cell of the same row is kept as written


def test_propose_only_where_the_source_changed(tmp_path):
    # the text says -0.21 but its source says -0.2160 (a slip); the new results change only n
    text_path, old_root = toy(tmp_path, slope=-0.2160)
    rows = table(text_path)
    _, new_root = toy(tmp_path / "new", slope=-0.2160, n=2001)
    diff, slips, changes = ms.propose(text_path, rows, ms.Roots([new_root]), ms.Roots([old_root]))
    status = {c["old"]: (c["status"], c["new"]) for c in changes}
    assert status["1{,}234"] == ("changed", "2{,}001")
    assert status["$-0.21"] == ("slip: source unchanged, text differs", "$-0.22")
    assert "2{,}001" in diff and "$-0.22" not in diff and "$-0.22" in slips


def test_flagged_rows_are_not_replaced(tmp_path):
    text_path, _ = toy(tmp_path)
    rows = table(text_path)
    rows[0]["flag"] = "to be rewritten"
    _, new_root = toy(tmp_path / "new", n=2001)
    diff, _, changes = ms.propose(text_path, rows, ms.Roots([new_root]))
    assert "2{,}001" not in diff and changes[0]["status"] == "flagged: to be rewritten"


def test_missing_file_gives_no_new_value(tmp_path):
    text_path, root = toy(tmp_path)
    rows = table(text_path)
    (root / "g" / "countries.csv").unlink()
    _, _, changes = ms.propose(text_path, rows, ms.Roots([root]))
    missing = [c for c in changes if c["status"].startswith("no new value")]
    assert len(missing) == 4


def test_roots_json_and_order(tmp_path):
    _, root = toy(tmp_path)
    other = tmp_path / "other" / "g"
    other.mkdir(parents=True)
    (other / "models.json").write_text(json.dumps({"n": 5}))
    mapping = tmp_path / "roots.json"
    mapping.write_text(json.dumps({"g": str(other)}))
    roots = ms.Roots([mapping, root])
    assert roots.load("g/models.json") == {"n": 5}
    assert roots.path("g/countries.csv") == root / "g" / "countries.csv"
    one = tmp_path / "one.json"
    one.write_text(json.dumps({"g/countries.csv": str(other / "models.json")}))
    assert ms.Roots([one, root]).path("g/countries.csv") == other / "models.json"


def test_places_and_written_as():
    assert ms._places("Sylhet 68.8, Dhaka 12.6, 21 others 10.3") == [
        ("Sylhet", 0), ("Dhaka", 1), ("#others-count", 2), ("#others", 3)]
    assert ms.written_as("1{,}234", 2001.4, 0) == "2{,}001"
    assert ms.written_as("40\\%", 36.0, -1) == "40\\%"
    assert ms.compare(0.125, 0.13, 2) == "verified (tie)" and ms.compare(0.125, 0.12, 2) == "differs (tie)"
    assert ms.compare(0.1251, 0.12, 2) == "differs" and ms.compare(-4.075, -4.08, 2) == "verified (tie)"
    assert ms.as_printed(100 * 0.1245, 1) == 12.5 and ms.written_as("4.07", 4.075, 2) == "4.08"


def _precision(tmp_path, full=True):
    entry = {"attribute": "rounded", "decimals": {"hours": 1, "share": 2}}
    if full:
        entry["full"] = "full_precision/g/countries.csv"
    spec = {"counts": r"^n$", "files": {"g/countries.csv": entry}}
    path = tmp_path / "precision.json"
    path.write_text(json.dumps(spec))
    return ms.Precision(path)


def test_tie_on_a_rounded_value_is_undecidable(tmp_path):
    # the table stores 0.125 (rounded by its writer to 3 decimals) and the text prints 0.12 or 0.13
    assert ms.compare(0.125, 0.13, 2, "rounded").startswith("undecidable")
    assert ms.compare(0.125, 0.13, 2, "exact") == "verified (tie)"
    text_path, root = toy(tmp_path, beta_hours=1020.05)
    rows = table(text_path)
    for r in rows:
        if r["printed"] == "1{,}020.0":
            r["printed"], r["value"] = "1{,}020.0", 1020.0
    results, _ = ms.check(text_path, rows, ms.Roots([root]), precision=_precision(tmp_path, full=False))
    status = {r["printed"]: (r["status"], r["attribute"]) for r in results}
    assert status["1{,}020.0"] == ("undecidable (tie on a rounded value)", "rounded")


def test_unrounded_copy_decides_and_is_checked(tmp_path):
    text_path, root = toy(tmp_path, beta_hours=1020.05)
    rows = table(text_path)
    full = root / "full_precision" / "g"
    full.mkdir(parents=True)
    (full / "countries.csv").write_text("country,hours,share,unmarked\nAlpha,10.4912,0.12041,3\nBeta,1020.0499,"
                                        "0.08514,7\n", encoding="utf-8")
    results, _ = ms.check(text_path, rows, ms.Roots([root]), precision=_precision(tmp_path))
    status = {r["printed"]: (r["status"], r["attribute"]) for r in results}
    assert status["1{,}020.0"] == ("verified", "full (unrounded copy)")
    (full / "countries.csv").write_text("country,hours,share,unmarked\nAlpha,10.4912,0.12041,3\nBeta,1020.2,"
                                        "0.08514,7\n", encoding="utf-8")
    results, _ = ms.check(text_path, rows, ms.Roots([root]), precision=_precision(tmp_path))
    status = {r["printed"]: r for r in results}
    assert status["1{,}020.0"]["status"] == "source error" and "does not round" in status["1{,}020.0"]["error"]


def test_change_is_judged_on_the_stored_files(tmp_path):
    # stored values equal in both roots: no replacement, even though the unrounded copy is there
    text_path, old_root = toy(tmp_path)
    rows = table(text_path)
    _, new_root = toy(tmp_path / "new")
    full = new_root / "full_precision" / "g"
    full.mkdir(parents=True)
    (full / "countries.csv").write_text("country,hours,share,unmarked\nAlpha,10.49,0.1204,3\nBeta,1020.0,0.0851,7\n",
                                        encoding="utf-8")
    diff, slips, changes = ms.propose(text_path, rows, ms.Roots([new_root]), ms.Roots([old_root]),
                                      _precision(tmp_path))
    assert not [c for c in changes if c["status"].startswith(("changed", "slip"))]


def test_grid_values_printed_in_full():
    row = {"rounding": "grid", "decimals": "2", "percent": "0"}
    assert ms.decimals(row, 0.305) == 3 and ms.decimals(row, 0.3) == 2 and ms.decimals(row, 0.07) == 2
    assert ms.written_as("0.30", 0.305, ms.decimals(row, 0.305)) == "0.305"
    pct = {"rounding": "grid", "decimals": "0", "percent": "1"}
    assert ms.written_as("8\\%", 8.5, ms.decimals(pct, 8.5)) == "8.5\\%"
    assert ms.written_as("7\\%", 7.0, ms.decimals(pct, 7.0)) == "7\\%"
    assert ms.compare(0.305, 0.30, ms.decimals(row, 0.305)) == "differs"
    assert ms.compare(0.07, 0.075, ms.decimals(row, 0.07), exact=True) == "differs"
    assert ms.compare(0.07, 0.07, ms.decimals(row, 0.07), exact=True) == "verified"


def test_slips_diff_applies_after_the_replacements(tmp_path):
    lines = ["a 1.0 and 2.0 b", "c 3.0"]
    edits, slips = {1: [(2, 5, "1.5")]}, {1: [(10, 13, "2.1")], 2: [(2, 5, "3.1")]}
    d = ms._diff(tmp_path / "t.tex", lines, slips, base=edits)
    removed = [x[1:].rstrip("\n") for x in d.splitlines() if x.startswith("-") and not x.startswith("---")]
    added = [x[1:].rstrip("\n") for x in d.splitlines() if x.startswith("+") and not x.startswith("+++")]
    assert removed == ["a 1.5 and 2.0 b", "c 3.0"] and added == ["a 1.5 and 2.1 b", "c 3.1"]
