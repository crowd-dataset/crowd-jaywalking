"""Values read from result files by a description of their source, at the precision their writer had.

A source is a row of configs/reported_values.csv:
  source_file     group/path, for example primary/primary_models.csv; a results root is a folder with one subfolder per
                  group, or a map {group: folder}; the first root that holds a file wins
  source_row      key=value conditions joined by " | " ("*" or empty: every row)
  source_column   of a csv file a column name, of a json file a path such as a.b[0].c, of a text file a regular
                  expression with one group
  transform       a Python expression of x (the value, or the vector of the selected rows), c (the selected rows), t
                  (the whole table), j(path) (another value of the json file) and f(name) (another result file), with
                  numpy's exp, log, log10, sqrt, abs, sum, mean, median, min, max, len and round
  decimals, rounding   how the value is printed

No value takes its last digit from a second rounding. The precision file (configs/source_precision.json) says, per
source file, whether its writer stores full precision, rounds (and to how many decimals or significant digits), or
stores exact values (counts, ratios of counts, grid values), and where the results root keeps the same table unrounded
(full_precision/...); the unrounded value is then read, after a check that it rounds to the stored cell. Values are
rounded half away from zero.
"""

from __future__ import annotations

import csv
import json
import math
import re
from decimal import ROUND_FLOOR, ROUND_HALF_UP, Decimal
from pathlib import Path


def read_table(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as h:
        return list(csv.DictReader(h))


class Roots:
    """Result files under one or more roots ({group: folder} or a folder of groups); the first root that has the
    file wins. A json root may also map one file by its full name ({"group/path/file.csv": file})."""

    def __init__(self, roots: list[Path]):
        self.maps: list[dict[str, Path] | Path] = []
        for r in roots:
            r = Path(r)
            if r.is_file():
                given = json.loads(r.read_text(encoding="utf-8"))
                self.maps.append({g: Path(f).expanduser() for g, f in given.get("stored", given).items()})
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
            elif p.suffix in (".txt", ".log"):
                self.cache[name] = p.read_text(encoding="utf-8")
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
            "nan": float("nan"), "True": True, "False": False, "wilson_low": lambda k, n: _wilson(k, n)[0],
            "wilson_high": lambda k, n: _wilson(k, n)[1], "set": set, "str": str, "zip": zip,
            "pearson": lambda a, b: float(np.corrcoef(a, b)[0, 1]), "spearman": _spearman}


def _wilson(k: float, n: float, z: float = 1.959964) -> tuple[float, float]:
    """95% Wilson interval of k of n."""
    p = k / n
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return mid - half, mid + half


def _spearman(a, b) -> float:
    import numpy as np
    import pandas as pd
    return float(np.corrcoef(pd.Series(list(a)).rank(), pd.Series(list(b)).rank())[0, 1])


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
    A text file (.txt, .log) is searched with the column as a regular expression with one group.
    A json list of records is read as a table when the column is written list.path:field."""
    import pandas as pd
    ns = _namespace()
    f, transform = row["source_file"], (row.get("transform") or "x").strip()
    if f == "derived":
        for name in re.findall(r"\br_(\w+)", transform):
            if name not in done:
                raise KeyError(f"derived from row {name}, which has no value")
            ns[f"r_{name}"] = done[name]
        return _scalar(eval(transform, {"__builtins__": {}, **ns}))
    data = roots.load(f)
    ns["f"] = roots.load  # another result file of the same roots, for a join
    column = row.get("source_column", "") or ""
    if isinstance(data, str):  # a log or a text table: the column is a regular expression with one group
        found = re.search(column, data, flags=re.M)
        if found is None:
            raise KeyError(f"no match of {column} in {f}")
        ns["x"] = float(found.group(1).replace(",", ""))
        return _scalar(eval(transform, {"__builtins__": {}, **ns}))
    if isinstance(data, (dict, list)):
        ns["j"] = lambda path: _json_path(data, path)
        if ":" in column:
            path, _, column = column.rpartition(":")
            data = pd.DataFrame(_json_path(data, path) if path else data)
        else:
            ns["x"] = _json_path(data, column) if column else None
            return _scalar(eval(transform, {"__builtins__": {}, **ns}))
    sel = select(data, row.get("source_row", ""))
    if not len(sel) and column:
        raise KeyError(f"no row {row.get('source_row')} in {f}")
    ns.update(c=sel, t=data)
    if column:
        col = pd.to_numeric(sel[column], errors="coerce")
        ns["x"] = float(col.iloc[0]) if len(sel) == 1 else col.values
    return _scalar(eval(transform, {"__builtins__": {}, **ns}))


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
    if isinstance(data, str):
        return [evaluate(r, roots, {})]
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
