"""Print every figure, table and value from the results under a descriptive name, and write them to a file.

The last step of scripts/crowd/redo_all.py. It reads
  configs/reported_values.csv      one row per value: its name (what is measured, for which group or country, with
                                   which model, in which unit), the topic it is printed under, the row and column
                                   of the table it is printed in (if any), decimals, and its source
                                   (source_values.py)
  configs/figures_and_tables.csv   every figure and table with the command of redo_all.py that makes it, or the
                                   stored file it is
and makes the values from the output folder of the driver. A value taken from a stored result ('stored' in the inputs
file) is marked "read from stored result: FILE".

Writes to the output folder: reported_values.txt (what is printed), reported_values.csv (one row per value, unrounded
and as printed) and figures_and_tables.csv. Ends with an error when a value or a file is missing.

    uv run --no-project -p 3.12 --with 'pandas>=3' python scripts/crowd/reported_values.py --output-root OUT
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from source_values import (Precision, Roots, as_printed, decimals, evaluate_precise, read_table)  # noqa: E402

CONFIGS = ROOT / "configs"


def shown(value: float | None, row: dict) -> str:
    """The value with the decimals of its row; a P value below 0.001 in scientific notation; a year as written."""
    if value is None or not math.isfinite(value):
        return "NOT AVAILABLE"
    if row["rounding"] == "year":  # a calendar year: no thousands separator
        return f"{value:.0f}"
    if row["rounding"] == "p" and 0 < value < 0.001:
        return f"{value:.1e}".replace("-", "\N{MINUS SIGN}")
    dec = decimals(row, value)
    return f"{as_printed(value, dec):,.{max(dec, 0)}f}".replace("-", "\N{MINUS SIGN}")


def absolute(path: str) -> Path:
    p = Path(path).expanduser()
    return p if p.is_absolute() else ROOT / p


def stored_roots(inputs: Path) -> dict[str, Path]:
    return {k: absolute(v) for k, v in json.loads(inputs.read_text(encoding="utf-8")).get("stored", {}).items()}


class Origin:
    """Whether a source file lies in the output folder of this run or is a stored result."""

    def __init__(self, output: Path, stored: dict[str, Path]):
        self.output, self.stored, self.seen = output, Roots([]), {}
        self.stored.maps = [stored]

    def file(self, name: str) -> Path | None:
        """The stored file a source is read from, None when the run made it."""
        if name not in self.seen:
            self.seen[name] = None if (self.output / name).is_file() else self.stored.path(name)
        return self.seen[name]


def short(path: Path) -> str:
    for base, mark in ((ROOT, ""), (Path.home(), "~/")):
        if path.is_relative_to(base):
            return mark + str(path.relative_to(base))
    return str(path)


def stored_note(files: set[Path]) -> str:
    return "read from stored result: " + ", ".join(sorted(short(f) for f in files)) if files else ""


def table_lines(rows: list[dict]) -> list[str]:
    """The values of one topic that have a row and a column, as a table."""
    columns = list(dict.fromkeys(r["column"] for r in rows))
    lines: dict[str, dict[str, str]] = {}
    for r in rows:
        lines.setdefault(r["row"], {})[r["column"]] = r["shown"]
    grid = [["", *columns]] + [[name, *(c.get(k, "") for k in columns)] for name, c in lines.items()]
    wide = [max(len(g[k]) for g in grid) for k in range(len(columns) + 1)]
    out = ["  " + "  ".join(v.ljust(w) for v, w in zip(g, wide)).rstrip() for g in grid]
    note = stored_note({r["stored"] for r in rows if r["stored"]})
    if note:
        out.append(f"  ({'' if all(r['stored'] for r in rows) else 'partly '}{note})")
    return out


def value_line(r: dict) -> str:
    note = stored_note({r["stored"]}) if r["stored"] else f"from {r['source_file']}"
    return f"  {r['name']}: {r['shown']}  ({note})"


def evaluate_rows(rows: list[dict], output: Path, stored: dict[str, Path], precision: Path) -> list[dict]:
    roots, origin = Roots([]), Origin(output, stored)
    roots.maps = [output, stored]
    rows = [{**r, "id": r["name"]} for r in rows]
    values = evaluate_precise(rows, roots, Precision(precision))
    out = []
    for r in rows:
        v, _, note = values.get(r["id"], (None, "", "no source"))
        out.append({**r, "value": v, "shown": shown(v, r), "stored": origin.file(r["source_file"]),
                    "problem": note if v is None else ""})
    return out


def print_values(rows: list[dict], say) -> None:
    for topic in dict.fromkeys(r["topic"] for r in rows):
        mine = [r for r in rows if r["topic"] == topic]
        say(f"\n{topic}")
        for line in table_lines([r for r in mine if r["row"]]) if any(r["row"] for r in mine) else []:
            say(line)
        for r in mine:
            if not r["row"]:
                say(value_line(r))


def figure_rows(items: list[dict], output: Path) -> list[dict]:
    out = []
    for r in items:
        if r["stored"]:
            path = absolute(r["stored"])
            status = stored_note({path})
        else:
            path = output / r["file"]
            status = f"made by {r['command']}: {r['file']}"
        out.append({**r, "found": path.exists(), "status": status})
    return out


def write(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output-root", type=Path, required=True, help="output folder of redo_all.py")
    p.add_argument("--inputs", type=Path, default=CONFIGS / "analysis_inputs.json")
    p.add_argument("--values", type=Path, default=CONFIGS / "reported_values.csv")
    p.add_argument("--figures", type=Path, default=CONFIGS / "figures_and_tables.csv")
    p.add_argument("--precision", type=Path, default=CONFIGS / "source_precision.json")
    a = p.parse_args(argv)
    lines: list[str] = []

    def say(text: str) -> None:
        lines.append(text)
        print(text)

    figures = figure_rows(read_table(a.figures), a.output_root)
    say("FIGURES AND TABLES")
    for r in figures:
        say(f"  {r['name']}: {r['status']}" + ("" if r["found"] else "  NOT AVAILABLE"))
    rows = evaluate_rows(read_table(a.values), a.output_root, stored_roots(a.inputs), a.precision)
    say("\nTABLES AND VALUES")
    print_values(rows, say)
    missing = [r for r in rows if r["problem"]]
    lost = [r for r in figures if not r["found"]]
    stored = [r for r in rows if r["stored"]]
    say(f"\n{len(rows)} values: {len(rows) - len(stored) - len(missing)} made in this run, {len(stored)} read from "
        f"stored results, {len(missing)} not available; {len(figures)} figures and tables, {len(lost)} not available")
    for r in missing:
        say(f"  NOT AVAILABLE {r['name']}: {r['source_file']}: {r['problem']}")
    (a.output_root / "reported_values.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write(a.output_root / "reported_values.csv",
          [{**r, "stored": short(r["stored"]) if r["stored"] else ""} for r in rows],
          ["name", "topic", "shown", "value", "source_file", "source_row", "source_column", "transform", "stored",
           "problem"])
    write(a.output_root / "figures_and_tables.csv", figures, ["name", "status", "found"])
    return 1 if missing or lost else 0


if __name__ == "__main__":
    sys.exit(main())
