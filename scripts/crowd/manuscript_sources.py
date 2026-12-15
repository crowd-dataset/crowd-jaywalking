"""Numbers of the manuscript checked and replaced by their source, not by their value.

A source table (csv) holds one row per number in the prose, captions and tables of the manuscript: where it is (line,
column and an anchor, the text around it with every number written as #, so that it is found again after edits
elsewhere), the value as printed, its kind and, for results, its source: a file under a results root, the row (key
columns and their values), the column (or a json path), a transformation of the value and the rounding. Kinds:

    result      a value of a result file (source required)
    design      a count that follows from the design (number of countries, windows per country)
    parameter   a parameter or threshold of the method
    literature  a year, a date or a number from the literature or the law
    label       a name, an enumeration or a part of notation (stage 1, Note 4, the 10 of 10^-6)
    pending     a value of the hand check, still to come
    derived     computed in the text from other numbers (source "derived", the transformation names their ids)
    fixed       a result of an earlier, finished step that no result file holds and that a new run does not remake
                (described in the note)
    undecided   no source could be decided

A source file is written group/path, for example primary/primary_models.csv; a results root is a folder with one
subfolder per group, or a json file {group: folder}; several roots may be given, the first that holds a file wins.
The row is a list of key=value conditions joined by " | " ("*" or empty: every row); the column of a csv file is a
column name, of a json file a path such as a.b[0].c. The transformation is a Python expression of x (the value, or the
vector of the selected rows) with numpy's exp, log, log10, sqrt, abs, sum, mean, median, min, max, len and round; a
derived row refers to other rows by id (r_<id>). The rounding is the number of decimals printed (blank: as printed).

A table that mirrors a result file is described once in a json file (tables): the source file, the key column, a map
of row names that differ from the key, and per table column the list of numbers it prints (source column,
transformation, decimals); the subcommand tables makes its rows of the source table from it.

    python scripts/crowd/manuscript_sources.py tables --text paper/main.tex --specs tables.json --table numbers.csv
    python scripts/crowd/manuscript_sources.py check --text paper/main.tex --table numbers.csv --root ROOT \\
        [--root ROOT2] [--precision precision.json] [--output check.csv] [--unmapped unmapped.csv] \\
        [--accepted accepted.csv]
    python scripts/crowd/manuscript_sources.py propose --text paper/main.tex --table numbers.csv --root NEWROOT \\
        [--root NEWROOT2] --old-root ROOT [--old-root ROOT2] [--precision precision.json] --diff proposed.diff \\
        [--slips-diff slips.diff] [--output changes.csv]

No number takes its last digit from a second rounding. The precision file says, per source file, whether its writer
stores full precision, rounds (and to how many decimals or significant digits), or stores exact values (counts,
ratios of counts, published figures, grid values), and where the results root keeps the same table unrounded
(full_precision/...); the unrounded value is then read, after a check that it rounds to the stored cell. Values are
rounded half away from zero; a value exactly halfway is a tie: listed when the value is full precision or exact,
undecidable (never a slip, listed for a decision) when its writer had rounded it and no unrounded value exists.

check recomputes every row with a source and compares it with the text at its printed precision; it lists the rows that
do not verify (minus the accepted ones), the anchors that no longer match and the numbers of the text that the table
does not hold. propose recomputes the rows from new results and writes the replacements, by position, as a unified diff
of the text (not applied): only where the source value changed from the old roots; numbers whose source did not change
but whose text differs (slips) go into a second diff. Rows of kind fixed are never replaced; rows with a flag are
listed and not replaced.
"""

from __future__ import annotations

import argparse
import csv
import difflib
import json
import math
import re
import sys
from decimal import ROUND_FLOOR, ROUND_HALF_UP, Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

KINDS = ("result", "design", "parameter", "literature", "label", "pending", "derived", "fixed", "undecided")
SOURCED = ("result", "derived")  # kinds whose value is made from result files
FIELDS = ["id", "line", "column", "anchor_before", "anchor_after", "printed", "value", "decimals", "percent", "kind",
          "source_file", "source_row", "source_column", "transform", "rounding", "alternatives", "table", "sentence",
          "note", "flag"]
DIGITS = re.compile(r"(?<![\w.\\])(\d{1,3}(?:\{,\}\d{3})+|\d+)(\.\d+)?(?![\w])")
PERCENT = re.compile(r"\s*\\%")
# commands whose arguments are markup, not prose; their {...} and [...] arguments are masked
MARKUP = ("includegraphics", "vspace", "hspace", "setcounter", "setlength", "addtocounter", "cite", "citep", "citet",
          "label", "ref", "url", "href", "multicolumn", "cmidrule", "captionsetup", "renewcommand", "newcommand",
          "documentclass", "usepackage", "renewenvironment", "geometry", "adjustbox", "resizebox", "arraystretch",
          "fontsize", "linewidth", "textwidth", "columnwidth", "textheight", "bibliographystyle", "bibliography")
ENVIRON = re.compile(r"\\begin\{(tabular|longtable|minipage|figure\*?|table\*?|adjustbox|center)\}")


# ---------------------------------------------------------------------------------------------------------------
# reading the text

def _skip_group(s: str, i: int) -> int:
    """End (exclusive) of the balanced {...} or [...] or (...) group that starts at s[i]."""
    pairs = {"{": "}", "[": "]", "(": ")"}
    open_, close = s[i], pairs[s[i]]
    depth = 0
    for j in range(i, len(s)):
        if s[j] == "\\":
            continue
        if s[j] == open_ and (j == 0 or s[j - 1] != "\\"):
            depth += 1
        elif s[j] == close and (j == 0 or s[j - 1] != "\\"):
            depth -= 1
            if depth == 0:
                return j + 1
    return len(s)


def mask(text: str) -> str:
    """The text with markup replaced by spaces (same length and line breaks): the preamble, comments, arguments of
    markup commands, column specifications of tables and superscript marks such as $^{1,*}$."""
    s = list(text)

    def blank(a: int, b: int) -> None:
        for k in range(a, b):
            if s[k] != "\n":
                s[k] = " "

    start = text.find("\\begin{document}")
    if start > 0:
        blank(0, start)
    for m in re.finditer(r"(?<!\\)%[^\n]*", text):
        blank(m.start(), m.end())
    for m in re.finditer(r"\\([A-Za-z]+)\*?", text):
        name = m.group(1)
        j = m.end()
        if name in MARKUP:
            blank(m.start(), j)
            while j < len(text) and text[j] in "{[(" and not (name in ("multicolumn",) and text[j] == "("):
                end = _skip_group(text, j)
                if name == "multicolumn" and text.count("{", m.end(), j) >= 2:
                    break  # the third argument of \multicolumn is content
                blank(j, end)
                j = end
            continue
    for m in ENVIRON.finditer(text):
        j = m.end()
        while j < len(text) and text[j] in "{[":
            end = _skip_group(text, j)
            blank(j, end)
            j = end
    for m in re.finditer(r"\$\^\{[^}]*\}\$|\$\^\{?[a-z0-9]\}?\$", text):
        blank(m.start(), m.end())
    for m in re.finditer(r"\\\\\[[^\]]*\]", text):
        blank(m.start(), m.end())
    return "".join(s)


def tokens(masked: str):
    """(line, column, printed, value, decimals, percent) of every number of the masked text; column is 0-based and
    points at the sign when there is one ($- or a minus that is not part of a range)."""
    out = []
    for i, line in enumerate(masked.split("\n"), 1):
        for m in DIGITS.finditer(line):
            whole, frac = m.group(1), m.group(2) or ""
            a = m.start()
            neg = False
            if line[:a].endswith("$-"):
                a, neg = a - 2, True
            elif line[:a].endswith("−"):
                a, neg = a - 1, True
            elif line[:a].endswith("-") and (a < 2 or not (line[a - 2].isalnum() or line[a - 2] in "-}.")):
                a, neg = a - 1, True
            b = m.end()
            pct = PERCENT.match(line, b)
            if pct:
                b = pct.end()
            value = float(whole.replace("{,}", "") + frac) * (-1 if neg else 1)
            out.append((i, a, line[a:b], value, len(frac) - 1 if frac else 0, bool(pct)))
    return out


def _norm(s: str) -> str:
    s = DIGITS.sub("#", s)
    s = re.sub(r"(\$-|−|-)#", "#", s)
    s = re.sub(r"#\s*\\%", "#", s)
    return re.sub(r"\s+", " ", s)


def anchors(line: str, a: int, b: int, width_before: int = 40, width_after: int = 20) -> tuple[str, str]:
    """Normalised text before and after the number (numbers as #); in a table row (a line with &) the text before
    starts at the row's start, so that it holds the row's name. The widths count normalised characters, so that an
    anchor does not move when a number near it is printed with more or fewer digits."""
    left = line[:a] if "&" in line else line[max(0, a - 4 * width_before):a]
    left = _norm(left)
    if "&" not in line:
        left = left[-width_before:]
    right = _norm(line[b:b + 4 * width_after])[:width_after]
    return left.lstrip(), right.rstrip()


def sentence(line: str, a: int) -> str:
    """The sentence (or table row) of the text around column a, shortened to 300 characters."""
    if "&" in line:
        return line.strip()[:300]
    starts = [m.end() for m in re.finditer(r"(?<![0-9A-Z.]\w)(?<!e\.g)(?<!i\.e)[.;]\s+(?=[A-Z\\(])", line[:a])]
    s = starts[-1] if starts else 0
    m = re.search(r"[.;]\s+(?=[A-Z\\(])|$", line[a:])
    e = a + (m.start() + 1 if m else len(line) - a)
    return line[s:e].strip()[:300]


def read_text(path: Path) -> tuple[str, list[str], list[tuple]]:
    text = path.read_text(encoding="utf-8")
    masked = mask(text)
    return text, masked.split("\n"), tokens(masked)


# ---------------------------------------------------------------------------------------------------------------
# locating rows of the table in the text

def locate(rows: list[dict], masked_lines: list[str], toks: list[tuple]) -> dict[str, tuple | None]:
    """{row id: token} found by anchor; the token at the row's line and column when its anchor still matches there,
    else the token with the same anchor nearest to the row's line (None when none matches)."""
    by_anchor: dict[tuple[str, str], list[tuple]] = {}
    at: dict[tuple[int, int], tuple] = {}
    for t in toks:
        line = masked_lines[t[0] - 1]
        key = anchors(line, t[1], t[1] + len(t[2]))
        by_anchor.setdefault(key, []).append(t)
        at[(t[0], t[1])] = t
    out: dict[str, tuple | None] = {}
    taken: set[tuple[int, int]] = set()
    pending = []
    for r in rows:
        key = (r["anchor_before"], r["anchor_after"])
        t = at.get((int(r["line"]), int(r["column"])))
        if t is not None and key in by_anchor and t in by_anchor[key]:
            out[r["id"]] = t
            taken.add((t[0], t[1]))
        else:
            pending.append(r)
    for r in pending:
        key = (r["anchor_before"], r["anchor_after"])
        free = [t for t in by_anchor.get(key, []) if (t[0], t[1]) not in taken]
        if not free:
            out[r["id"]] = None
            continue
        t = min(free, key=lambda t: (abs(t[0] - int(r["line"])), abs(t[1] - int(r["column"]))))
        out[r["id"]] = t
        taken.add((t[0], t[1]))
    return out


# ---------------------------------------------------------------------------------------------------------------
# sources

class Roots:
    """Result files under one or more roots ({group: folder} or a folder of groups); the first root that has the
    file wins. A json root may also map one file by its full name ({"group/path/file.csv": file})."""

    def __init__(self, roots: list[Path]):
        self.maps: list[dict[str, Path] | Path] = []
        for r in roots:
            r = Path(r)
            if r.is_file():
                self.maps.append({g: Path(f).expanduser() for g, f in json.loads(r.read_text()).items()})
            else:
                self.maps.append(r)
        self.cache: dict[str, object] = {}

    def path(self, name: str) -> Path | None:
        group, _, rel = name.partition("/")
        for m in self.maps:
            if isinstance(m, dict) and name in m:  # a single file mapped by its full name
                if Path(m[name]).is_file():
                    return Path(m[name])
                continue
            base = m.get(group) if isinstance(m, dict) else m / group
            if base is not None and (Path(base) / rel).is_file():
                return Path(base) / rel
        return None

    def load(self, name: str):
        if name not in self.cache:
            p = self.path(name)
            if p is None:
                raise FileNotFoundError(name)
            if p.suffix == ".json":
                self.cache[name] = json.loads(p.read_text(encoding="utf-8"))
            else:
                import pandas as pd
                self.cache[name] = pd.read_csv(p, low_memory=False, keep_default_na=True)
        return self.cache[name]


def _json_path(data, path: str):
    """Value at a path such as a.b[0].c or a['key.with.dots'].c."""
    for quoted, index, name in re.findall(r"\['([^']*)'\]|\[(\d+)\]|([^.\[\]]+)", path):
        data = data[int(index)] if index else data[quoted or name]
    return data


def _matches(series, want: str):
    import pandas as pd
    if pd.api.types.is_numeric_dtype(series) and series.dtype != bool:
        try:
            return (series - float(want)).abs() < 1e-9
        except ValueError:
            return series.astype(str) == want
    return series.astype(str) == want


def select(table, row: str):
    """Rows of a data frame that meet the conditions 'a=b | c=d' (empty or *: all)."""
    sel = table
    if row and row.strip() != "*":
        for cond in row.split(" | "):
            k, _, v = cond.partition("=")
            sel = sel[_matches(sel[k.strip()], v.strip())]
    return sel


def _namespace() -> dict:
    import numpy as np
    return {"exp": np.exp, "log": np.log, "log10": np.log10, "sqrt": np.sqrt, "abs": np.abs, "sum": np.sum,
            "mean": np.mean, "median": np.median, "min": np.min, "max": np.max, "len": len, "np": np,
            "ceil": np.ceil, "floor": np.floor, "round": round, "int": int, "float": float, "sorted": sorted,
            "nan": float("nan"), "True": True, "False": False}


def _scalar(v) -> float:
    import numpy as np
    a = np.asarray(v, dtype=float).ravel()
    if a.size != 1:
        raise ValueError(f"{a.size} values where one was expected (aggregate the rows in the transformation)")
    return float(a[0])


def evaluate(row: dict, roots: Roots, done: dict[str, float]) -> float:
    """Unrounded value of a row from its source (raises on a missing file, row or column).

    In the transformation, x is the value (or, when several rows are selected, the vector of the column), c the
    selected rows (a data frame) and t the whole table; for a json file j(path) reads another value of the file;
    f(name) loads another result file of the same roots (for a join).
    A json list of records is read as a table when the column is written list.path:field."""
    import pandas as pd
    ns = _namespace()
    f, transform = row["source_file"], (row.get("transform") or "x").strip()
    if f == "derived":
        for name in re.findall(r"\br_(\w+)", transform):
            if name not in done:
                raise KeyError(f"derived from row {name}, which has no value")
            ns[f"r_{name}"] = done[name]
        return _scalar(eval(transform, {"__builtins__": {}}, ns))
    data = roots.load(f)
    ns["f"] = roots.load  # another result file of the same roots, for a join
    column = row.get("source_column", "") or ""
    if isinstance(data, (dict, list)):
        ns["j"] = lambda path: _json_path(data, path)
        if ":" in column:
            path, _, column = column.rpartition(":")
            data = pd.DataFrame(_json_path(data, path) if path else data)
        else:
            ns["x"] = _json_path(data, column) if column else None
            return _scalar(eval(transform, {"__builtins__": {}}, ns))
    sel = select(data, row.get("source_row", ""))
    if not len(sel) and column:
        raise KeyError(f"no row {row.get('source_row')} in {f}")
    ns.update(c=sel, t=data)
    if column:
        col = pd.to_numeric(sel[column], errors="coerce")
        ns["x"] = float(col.iloc[0]) if len(sel) == 1 else col.values
    return _scalar(eval(transform, {"__builtins__": {}}, ns))


def decimals(row: dict, value: float | None = None) -> int:
    """Printed decimals: the row's rounding, else the decimals of the printed number. Rounding "p": see below.
    Rounding "grid" (tipping values,
    grid values with step 0.005): the value in full, never rounded; at least two decimals, in percent one decimal
    unless whole (decision of 2026-12-15)."""
    r = str(row.get("rounding") or "").strip()
    if r == "p":  # a P value: two decimals from 0.01, three below (below 0.001 as printed); one more where it would
        # print as 0.05, 0.01 or 0.001 without being equal to it (decision of 2026-12-15)
        if value is None or not math.isfinite(value) or abs(value) < 0.001:  # below 0.001: as printed
            return int(float(row["decimals"]))
        dec = 2 if as_printed(value, 2) >= 0.01 else 3
        shown = as_printed(value, dec)
        return dec + 1 if shown in (0.05, 0.01, 0.001) and _stored(value) != _stored(shown) else dec
    if r == "grid":
        if value is None or not math.isfinite(value):
            return int(float(row["decimals"]))
        needed = max(0, -_stored(value).normalize().as_tuple().exponent)
        return needed if str(row.get("percent")) in ("1", "True") else max(2, needed)
    return int(float(r)) if r else int(float(row["decimals"]))


def _stored(value: float) -> Decimal:
    """The value as stored, without binary noise (12 significant digits: 100*0.1245 is 12.45, not 12.4499...)."""
    return Decimal(f"{value:.12g}")


def as_printed(value: float, dec: int) -> float:
    """The value at the printed precision, rounded half away from zero from the stored value (dec < 0: to tens,
    hundreds)."""
    return float(_stored(value).quantize(Decimal(1).scaleb(-dec), rounding=ROUND_HALF_UP)) + 0.0


def is_tie(value: float, dec: int) -> bool:
    """The stored value lies exactly halfway between two printed values (4.075 printed with 2 decimals)."""
    d = _stored(value).scaleb(dec)
    return d - d.to_integral_value(rounding=ROUND_FLOOR) == Decimal("0.5")


def compare(value: float, printed: float, dec: int, attribute: str = "full", exact: bool = False) -> str:
    """verified: the value rounded half away from zero to the printed precision is the printed number; a value
    exactly halfway is marked "(tie)", verified or differs, so that ties can be listed. A tie on a value that its
    writer had rounded (attribute "rounded", no unrounded value) is undecidable: the last digit would come from a
    second rounding."""
    if not math.isfinite(value):
        return "differs"
    tie = is_tie(value, dec)
    if tie and attribute == "rounded":
        return "undecidable (tie on a rounded value)"
    if exact:  # grid values: the printed number must be the value itself, not a rounding of it
        ok = abs(as_printed(value, dec) - printed) <= 1e-9 * max(1.0, abs(printed))
    else:
        ok = as_printed(value, dec) == round(printed, max(dec, 0)) + 0.0
    return ("verified" if ok else "differs") + (" (tie)" if tie else "")


class Precision:
    """Precision of the source files (a json file, see precision.json of the source table): per file the attribute
    full, rounded (decimals or significant digits) or exact, column overrides, and where the results root keeps the
    same table unrounded ("full"). Without a file every source counts as full precision."""

    def __init__(self, path: Path | None = None):
        spec = json.loads(Path(path).read_text(encoding="utf-8")) if path else {}
        self.files: dict[str, dict] = spec.get("files", {})
        self.counts = re.compile(spec["counts"]) if spec.get("counts") else None

    def spec(self, row: dict) -> dict:
        return self.files.get(row.get("source_file", ""), {})

    def attribute(self, row: dict) -> str:
        f, col = row.get("source_file", ""), (row.get("source_column") or "").strip()
        if f == "derived":
            return "derived"
        spec = self.spec(row)
        if not col and (row.get("transform") or "").strip().startswith(("len(", "int(")):
            return "exact"
        if col and self.counts is not None and self.counts.search(col):
            return "exact"
        for pattern, attribute in spec.get("columns", {}).items():
            if col and re.search(pattern, col):
                return attribute
        return spec.get("attribute", "full")

    def half_unit(self, row: dict, column: str, value: float) -> float | None:
        """Half the last stored unit of a rounded value (None when the writer's precision is not known)."""
        spec = self.spec(row)
        k = spec.get("decimals")
        if isinstance(k, dict):
            k = k.get(column)
        for pattern, kk in spec.get("decimals_columns", {}).items():
            if re.search(pattern, column):
                k = kk
        sig = spec.get("significant")
        if isinstance(k, str) and k.endswith("g"):
            sig, k = int(k[:-1]), None
        if k is not None:
            return 0.5 * 10.0 ** -int(k)
        if sig is not None and value != 0 and math.isfinite(value):
            return 0.5 * 10.0 ** (math.floor(math.log10(abs(value))) - int(sig) + 1)
        return None


def evaluate_precise(rows: list[dict], roots: Roots, precision: Precision | None = None,
                     stored: dict | None = None) -> dict[str, tuple[float | None, str, str]]:
    """{id: (value or None, attribute, note)}: the stored value, or, where the writer rounded and the root keeps the
    unrounded table, the unrounded value (attribute "full (unrounded copy)") after a check that it rounds to the
    stored cell; derived rows from these values."""
    precision = precision or Precision()
    stored = stored if stored is not None else evaluate_all(rows, roots)
    out: dict[str, tuple[float | None, str, str]] = {}
    done: dict[str, float] = {}
    for r in rows:
        if not r.get("source_file") or r["source_file"] == "derived" or r["id"] not in stored:
            continue
        v, err = stored[r["id"]]
        attribute = precision.attribute(r)
        note = err
        full = precision.spec(r).get("full")
        if v is not None and attribute == "rounded" and full and roots.path(full) is not None:
            try:
                r_full = dict(r, source_file=full)
                v_full = evaluate(r_full, roots, {})
                col = (r.get("source_column") or "").strip()
                if col:
                    a = _raw(r, roots)
                    b = _raw(r_full, roots)
                    for x, y in zip(a, b):
                        h = precision.half_unit(r, col, y)
                        if h is not None and math.isfinite(y) and abs(y - x) > h * (1 + 1e-9) + 1e-12:
                            raise ValueError(f"unrounded {y!r} does not round to the stored {x!r}")
                v, attribute, note = v_full, "full (unrounded copy)", ""
            except Exception as e:  # noqa: BLE001 - reported per row
                v, note = None, f"{type(e).__name__}: {e}"
        out[r["id"]] = (v, attribute, note)
        if v is not None:
            done[r["id"]] = v
    for _ in range(3):
        for r in rows:
            if r.get("source_file") != "derived" or r["id"] in done:
                continue
            try:
                done[r["id"]] = evaluate(r, roots, done)
                out[r["id"]] = (done[r["id"]], "derived", "")
            except Exception as e:  # noqa: BLE001
                out[r["id"]] = (None, "derived", f"{type(e).__name__}: {e}")
    return out


def _raw(row: dict, roots: Roots) -> list[float]:
    """The stored cells a row reads (its column in the selected rows, or its json value), unchanged."""
    import numpy as np
    r = dict(row, transform="x")
    data = roots.load(r["source_file"])
    col = r["source_column"].strip()
    if isinstance(data, (dict, list)) and ":" not in col:
        return [float(_json_path(data, col))]
    try:
        return [_scalar(evaluate(r, roots, {}))]
    except ValueError:
        sel = select(data, r.get("source_row", ""))
        return [float(x) for x in np.asarray(sel[col], dtype=float)]


def evaluate_all(rows: list[dict], roots: Roots) -> dict[str, tuple[float | None, str]]:
    """{id: (value or None, error text)}; derived rows after the rows they use."""
    done: dict[str, float] = {}
    out: dict[str, tuple[float | None, str]] = {}
    sourced = [r for r in rows if r.get("source_file")]
    for _ in range(3):  # derived rows may use derived rows
        for r in sourced:
            if r["id"] in done:
                continue
            try:
                done[r["id"]] = evaluate(r, roots, done)
                out[r["id"]] = (done[r["id"]], "")
            except Exception as e:  # noqa: BLE001 - every failure is reported per row
                out[r["id"]] = (None, f"{type(e).__name__}: {e}")
    return out


# ---------------------------------------------------------------------------------------------------------------
# writing a number the way the text writes it

def written_as(old: str, value: float, dec: int) -> str:
    """value written the way old is written (sign style, thousands as {,}, decimals, \\%), rounded half away from
    zero; dec < 0 rounds to tens."""
    from manuscript_numbers import written_as as w
    return w(old, as_printed(value, dec), max(dec, 0))


# ---------------------------------------------------------------------------------------------------------------
# tables

def table_rows(text_lines: list[str], masked_lines: list[str], label: str) -> list[tuple[int, list[str]]]:
    """[(line, cells of the masked line)] of the rows of the table with this label (from its \\begin to \\end)."""
    at = next((i for i, s in enumerate(text_lines) if f"\\label{{{label}}}" in s), None)
    if at is None:
        raise KeyError(f"no table {label}")

    def is_begin(i: int) -> bool:
        return bool(re.search(r"\\begin\{(tabular|longtable)\}", text_lines[i]))

    # the table starts at most three lines before its label (label in or before the table), else it ends before it
    begin = next((i for i in range(max(0, at - 3), len(text_lines)) if is_begin(i)), None)
    if begin is None or any(re.search(r"\\end\{(tabular|longtable)\}", text_lines[i]) for i in range(at, begin)):
        begin = max(i for i in range(0, at) if is_begin(i))
    end = next(i for i in range(begin, len(text_lines)) if re.search(r"\\end\{(tabular|longtable)\}", text_lines[i]))
    out = []
    for i in range(begin, end):
        s = masked_lines[i]
        if "&" not in s or "\\toprule" in text_lines[i - 1] and "\\midrule" in text_lines[i + 1]:
            continue
        out.append((i + 1, re.split(r"(?<!\\)&", s)))
    return out


def _clean(name: str) -> str:
    name = name.replace('\\"u', "ü").replace('\\"o', "ö").replace("\\'e", "é").replace("\\'a", "á")
    name = re.sub(r"\\[A-Za-z]+\s*", "", name).replace("{", "").replace("}", "").replace("\\\\", "")
    return re.sub(r"\s+", " ", name).strip()


def _places(cell: str) -> list[tuple[str, int]]:
    """[(name, index of the number in the cell)] of a cell such as 'Sylhet 68.8, Dhaka 12.6, 21 others 10.3'; the
    count of 'N others' gets the name '#others-count', its hours '#others'."""
    out = []
    k = 0
    for m in re.finditer(r"\s*([^,]*?)\s*(\d[\d{},]*(?:\.\d+)?)(?=\s*,|\s*$)", cell.replace("\\\\", "").strip()):
        name = m.group(1).strip()
        other = re.match(r"(\d[\d{},]*)\s+others?$", name)
        if other:
            out += [("#others-count", k), ("#others", k + 1)]
            k += 2
        else:
            out.append((name, k))
            k += 1
    return out


def table_specs_rows(text: str, masked_lines: list[str], toks: list[tuple], specs: dict) -> list[dict]:
    """Rows of the source table for every number of the tables described in specs.

    A spec: {"file", "key" (key column), "names" {row name: key}, "fields" {row name: {field: value}} (used in row
    templates as {field}; {key} is the key), "groups" {cell text: value} with "group_cell" and "group_key" for a
    second key in a cell (rows without a name continue the previous name; "orphans" {name: next name} names a
    nameless row that repeats a group of the previous name), "rows" {row name: columns} for rows
    that differ (a total row), and "columns": per table column one of null (no number), {"kind": k} (every number
    of the cell is of that kind), {"parse": "places"} (names with hours, see _places) or a list of slots {"col",
    "t", "file", "row", "dec"}; a cell with fewer numbers than slots takes the last slots ("--/158")."""
    text_lines = text.split("\n")
    by_pos = {(t[0], t[1]): t for t in toks}
    out = []
    for label, spec in specs.items():
        last = None
        seen: set[str] = set()
        for line, cells in table_rows(text_lines, masked_lines, label):
            name = _clean(cells[0])
            group_text = _clean(cells[spec.get("group_cell", 1)]) if spec.get("group_key") else ""
            if name:
                last = name
                seen = set()
            elif group_text in seen and last in spec.get("orphans", {}):
                last = spec["orphans"][last]  # a row without a name that repeats a group: the named country
                seen = set()
            seen.add(group_text)
            key = spec.get("names", {}).get(last, last)
            fields = {"key": key, **spec.get("fields", {}).get(last, {})}
            base = f"{spec['key']}={{key}}"
            if spec.get("group_key"):
                group = spec["groups"][_clean(cells[spec.get("group_cell", 1)])]
                base += f" | {spec['group_key']}={group}"
            columns = spec.get("rows", {}).get(name, spec["columns"])
            start = 0
            for c, cell in enumerate(cells):
                a = start
                start += len(cell) + 1
                cell_toks = [by_pos[(line, k)] for k in range(a, a + len(cell)) if (line, k) in by_pos]
                col = columns[c] if c < len(columns) else None
                common = dict(table=label, sentence=text_lines[line - 1].strip()[:300])
                if not cell_toks:
                    continue
                if col is None:
                    raise ValueError(f"{label} line {line} column {c}: numbers where none are described")
                if isinstance(col, dict) and "kind" in col:
                    out += [_row(t, masked_lines, kind=col["kind"], note=col.get("note", ""), **common)
                            for t in cell_toks]
                    continue
                if isinstance(col, dict) and col.get("parse") == "places":
                    slots = []
                    for place, _ in _places(cell):
                        if place == "#others-count":
                            slots.append({"col": "", "t": "len(c)-3", "row": base})
                        elif place == "#others":
                            slots.append({"col": "", "t": "sum(c.hours)-sum(sorted(c.hours)[-3:])", "row": base})
                        else:
                            slots.append({"col": "hours", "row": base + f" | {col.get('name_key', 'locality')}="
                                                                      + place.replace("|", "/")})
                    slots = [dict(s, file=col["file"]) for s in slots]
                else:
                    slots = col
                if len(cell_toks) < len(slots):
                    slots = slots[len(slots) - len(cell_toks):]
                if len(cell_toks) != len(slots):
                    raise ValueError(f"{label} line {line} column {c}: {len(cell_toks)} numbers, {len(slots)} slots")
                for t, slot in zip(cell_toks, slots):
                    row = (slot.get("row") or base).format(**fields)
                    out.append(_row(t, masked_lines, kind="result", source_file=slot.get("file", spec["file"]),
                                    source_row=row, source_column=slot.get("col", ""), transform=slot.get("t", "x"),
                                    rounding=slot.get("dec", ""), note=slot.get("note", ""), **common))
    return out


def _row(t: tuple, masked_lines: list[str], **kw) -> dict:
    line, col, printed, value, dec, pct = t
    before, after = anchors(masked_lines[line - 1], col, col + len(printed))
    r = {k: "" for k in FIELDS}
    r.update(line=line, column=col, anchor_before=before, anchor_after=after, printed=printed, value=value,
             decimals=dec, percent=int(pct))
    r.update(kw)
    r["id"] = f"{line}_{col}"
    return r


def read_table(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as h:
        return list(csv.DictReader(h))


def write_table(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as h:
        w = csv.DictWriter(h, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


# ---------------------------------------------------------------------------------------------------------------
# check and propose

def check(text_path: Path, rows: list[dict], roots: Roots, accepted: dict[str, str] | None = None,
          precision: Precision | None = None) -> tuple[list[dict], list[dict]]:
    """(one result per row with a source or a location problem, the numbers of the text that no row holds).

    accepted: {row id: reason} of differences that were looked at and accepted (status "accepted: reason")."""
    accepted = accepted or {}
    text, masked_lines, toks = read_text(text_path)
    where = locate(rows, masked_lines, toks)
    stored = evaluate_all(rows, roots)
    values = evaluate_precise(rows, roots, precision, stored)
    results = []
    for r in rows:
        t = where.get(r["id"])
        item = {"id": r["id"], "line": r["line"], "kind": r["kind"], "printed": r["printed"], "status": "",
                "computed": "", "stored": stored.get(r["id"], ("", ""))[0], "attribute": "",
                "printed_now": "", "line_now": "", "source_file": r["source_file"],
                "source_row": r["source_row"], "source_column": r["source_column"], "transform": r["transform"],
                "error": "", "sentence": r.get("sentence", "")}
        if t is None:
            item["status"] = "anchor not found"
            results.append(item)
            continue
        item["line_now"], item["printed_now"] = t[0], t[2]
        if r["id"] not in values:
            if r["kind"] == "result":
                item["status"] = "no source"
                results.append(item)
            continue
        v, attribute, err = values[r["id"]]
        item["attribute"] = attribute
        if v is None and r.get("flag"):
            item.update(status="flagged: " + r["flag"], error=err)
        elif v is None:
            item.update(status="source error", error=err)
        else:
            dec = decimals(r, v)
            item["computed"] = v
            item["status"] = compare(v, t[3], dec, attribute, exact=r.get("rounding") == "grid")
            if item["status"].startswith("differs") and r["id"] in accepted:
                item["status"] = "accepted: " + accepted[r["id"]]
        item["flag"] = r.get("flag", "")
        results.append(item)
    held = {(t[0], t[1]) for t in where.values() if t is not None}
    unmapped = [{"line": t[0], "column": t[1], "printed": t[2],
                 "sentence": sentence(text.split("\n")[t[0] - 1], t[1])} for t in toks if (t[0], t[1]) not in held]
    return results, unmapped


def _change(r: dict, t: tuple | None, status: str, new: str = "", v_new=None, v_old=None) -> dict:
    return {"id": r["id"], "line": t[0] if t else r["line"], "column": t[1] if t else r["column"], "kind": r["kind"],
            "old": t[2] if t else r["printed"], "new": new, "status": status,
            "value_new": "" if v_new is None else v_new, "value_old": "" if v_old is None else v_old,
            "source_file": r["source_file"], "source_row": r["source_row"],
            "source_column": r["source_column"], "transform": r["transform"], "flag": r.get("flag", ""),
            "table": r.get("table", ""), "sentence": r.get("sentence", "")}


def _applied(lines: list[str], edits: dict[int, list[tuple[int, int, str]]]) -> list[str]:
    new = list(lines)
    for line, es in edits.items():
        s = new[line - 1]
        for a, b, rep in sorted(es, reverse=True):
            s = s[:a] + rep + s[b:]
        new[line - 1] = s
    return new


def _diff(text_path: Path, lines: list[str], edits: dict[int, list[tuple[int, int, str]]],
          base: dict[int, list[tuple[int, int, str]]] | None = None) -> str:
    """Unified diff of the text with the edits; with base, from the text with the base edits to the text with both
    (positions of both are those of the unchanged text)."""
    old = _applied(lines, base or {})
    both = {k: list((base or {}).get(k, [])) + list(edits.get(k, [])) for k in set(edits) | set(base or {})}
    new = _applied(lines, both)
    return "".join(difflib.unified_diff([x + "\n" for x in old], [x + "\n" for x in new], str(text_path),
                                        str(text_path) + " (proposed)"))


def _same(a: float, b: float) -> bool:
    return abs(a - b) <= 1e-12 * max(1.0, abs(a), abs(b))


def propose(text_path: Path, rows: list[dict], roots: Roots, old_roots: Roots | None = None,
            precision: Precision | None = None) -> tuple[str, str, list[dict]]:
    """(diff of the replacements, diff of the slips, one row per sourced number that changes or cannot be made).

    A replacement is proposed only where the source value changed between the old roots (the results the text was
    written from) and the new ones; the new value is rounded half away from zero from the stored value; ties are
    marked. A number whose source did not change but whose text differs from it is a slip: it goes into the second
    diff. Without old roots every number whose text differs from the new value is a replacement. Rows of kind fixed
    are not replaced; flagged rows are listed with their flag and not replaced. The slips diff is taken from the text
    with the replacements applied: apply the replacements first, then the slips.

    Whether a source changed is judged on the stored files (both roots have them); the printed value comes from the
    unrounded value where the root keeps one (precision). A tie on a value its writer rounded, with no unrounded
    value, is undecidable: never a slip, and listed for a decision when its source changed."""
    text, masked_lines, toks = read_text(text_path)
    where = locate(rows, masked_lines, toks)
    stored = evaluate_all(rows, roots)
    values = evaluate_precise(rows, roots, precision, stored)
    old_values = evaluate_all(rows, old_roots) if old_roots is not None else {}
    lines = text.split("\n")
    changes: list[dict] = []
    edits: dict[int, list[tuple[int, int, str]]] = {}
    slips: dict[int, list[tuple[int, int, str]]] = {}
    for r in rows:
        if r["kind"] not in SOURCED:
            continue
        t = where.get(r["id"])
        v, attribute, err = values.get(r["id"], (None, "", ""))
        v_stored = stored.get(r["id"], (None, ""))[0]
        v_old = old_values.get(r["id"], (None, ""))[0] if old_roots is not None else None
        if t is None:
            changes.append(_change(r, t, "anchor not found"))
            continue
        if v is None or not math.isfinite(v):
            status = "flagged: " + r["flag"] if r.get("flag") else "no new value: " + (err or "not finite")[:150]
            changes.append(_change(r, t, status, v_old=v_old))
            continue
        dec = decimals(r, v)
        text_new = written_as(t[2], v, dec)
        tie = " (tie)" if is_tie(v, dec) else ""
        status = compare(v, t[3], dec, attribute, exact=r.get("rounding") == "grid")
        differs = status.startswith("differs")
        if r.get("flag"):
            if differs or status.startswith("undecidable"):
                changes.append(_change(r, t, "flagged: " + r["flag"], text_new, v, v_old))
            continue
        changed = old_roots is None or v_old is None or v_stored is None or not _same(v_stored, v_old)
        if status.startswith("undecidable"):
            if changed:
                changes.append(_change(r, t, "undecidable: tie on a value its writer rounded; decide", "", v, v_old))
            continue
        if changed and differs and text_new != t[2]:
            edits.setdefault(t[0], []).append((t[1], t[1] + len(t[2]), text_new))
            changes.append(_change(r, t, "changed" + tie, text_new, v, v_old))
        elif changed and tie:
            changes.append(_change(r, t, "unchanged in print (tie)", text_new, v, v_old))
        elif not changed and differs and text_new != t[2]:
            slips.setdefault(t[0], []).append((t[1], t[1] + len(t[2]), text_new))
            changes.append(_change(r, t, "slip: source unchanged, text differs" + tie, text_new, v, v_old))
    # the slips diff applies after the replacements (a line may hold both)
    return _diff(text_path, lines, edits), _diff(text_path, lines, slips, base=edits), changes


def _write_csv(path: Path, items: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as h:
        if not items:
            h.write("")
            return
        w = csv.DictWriter(h, fieldnames=list(items[0]))
        w.writeheader()
        w.writerows(items)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tables", help="make the rows of the tables described in a json file")
    t.add_argument("--text", type=Path, required=True)
    t.add_argument("--specs", type=Path, required=True)
    t.add_argument("--table", type=Path, required=True, help="source table; its table rows are replaced")
    for name in ("check", "propose"):
        s = sub.add_parser(name)
        s.add_argument("--text", type=Path, required=True)
        s.add_argument("--table", type=Path, required=True)
        s.add_argument("--root", type=Path, action="append", required=True, help="results root (repeatable)")
        s.add_argument("--output", type=Path)
        s.add_argument("--precision", type=Path, help="json with the precision of the source files")
        if name == "check":
            s.add_argument("--unmapped", type=Path)
            s.add_argument("--accepted", type=Path, help="csv id,reason of accepted differences")
        else:
            s.add_argument("--old-root", type=Path, action="append",
                           help="results the text was written from (repeatable); replacements only where they changed")
            s.add_argument("--diff", type=Path, required=True)
            s.add_argument("--slips-diff", type=Path, help="diff of numbers whose source did not change")
    a = p.parse_args(argv)
    if a.cmd == "tables":
        text, masked_lines, toks = read_text(a.text)
        specs = json.loads(a.specs.read_text(encoding="utf-8"))
        made = table_specs_rows(text, masked_lines, toks, specs)
        old = read_table(a.table) if a.table.exists() else []
        mine = {r["id"] for r in made}
        keep = [r for r in old if not r.get("table") or r["table"] not in specs]
        keep = [r for r in keep if r["id"] not in mine]
        allrows = sorted(keep + made, key=lambda r: (int(r["line"]), int(r["column"])))
        write_table(a.table, allrows)
        print(f"{len(made)} table rows made for {len(specs)} tables; {len(allrows)} rows in all")
        return 0
    rows = read_table(a.table)
    roots = Roots(a.root)
    counts: dict[str, int] = {}
    if a.cmd == "check":
        accepted = {r["id"]: r["reason"] for r in read_table(a.accepted)} if a.accepted else {}
        results, unmapped = check(a.text, rows, roots, accepted, Precision(a.precision))
        if a.output:
            _write_csv(a.output, results)
        if a.unmapped:
            _write_csv(a.unmapped, unmapped)
        for r in results:
            k = r["status"].split(":")[0]
            counts[k] = counts.get(k, 0) + 1
        print("rows:", len(rows), "|", ", ".join(f"{k} {v}" for k, v in sorted(counts.items())),
              "| numbers of the text not in the table:", len(unmapped))
        return 0
    diff, slips, changes = propose(a.text, rows, roots, Roots(a.old_root) if a.old_root else None,
                                   Precision(a.precision))
    a.diff.write_text(diff, encoding="utf-8")
    if a.slips_diff:
        a.slips_diff.write_text(slips, encoding="utf-8")
    if a.output:
        _write_csv(a.output, changes)
    for c in changes:
        k = c["status"].split(":")[0]
        counts[k] = counts.get(k, 0) + 1
    changed = [c for c in changes if c["status"].startswith("changed")]
    print(len(changed), "numbers would change, on", len({c["line"] for c in changed}), "lines |",
          ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
