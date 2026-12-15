"""Numbers of the manuscript that come from the counted data and would change: an automatic inventory (read only).

Compares two sets of results, each given as a folder of run summaries, the country tables (A1_countries_{audit}.csv),
the primary models (primary_models.csv) and the map models (D_models.csv), and the rules file in force for it ("off"
for none; the summaries are read through scripts/crowd/exclusions.py): every total of the summaries, every row of
primary_models.csv and D_models.csv, and the per-country values of A1_countries_{qwen,gemma}.csv. Each number in the
manuscript is matched, at the precision it is written with, against the "before" values; a match whose "after" value
written at the same precision differs is listed with its line, its context and every source it matched. Matching is by
value, with three limits against chance matches: a per-country value only on a line that names the country; a model
estimate written with fewer than three significant digits only when another of its row's three numbers (estimate, low,
high) is on the same line; integers below 100 never. A match can still be wrong, so every row must be checked by eye.
Shares are also matched as percentages.

With --after-root (the output root of scripts/crowd/redo_all.py), every result group the driver makes is a source as
well: each csv and json file of the groups docs, release, countries, localities, facility_types, map, primary,
spacing, city_map and where (and timing_robustness on the new side), cell by cell, paired by file, row label (its
text columns) and column with the same file of the --before-root-map folders (default: current). Files of more than
MAX_ROWS rows (per-crossing and per-window tables) are not read. For these sources a number is matched only with at
least three significant digits, and a row that names a country only on a line that names it.

--unsourced writes the reverse list: every number of the text with at least three significant digits (integers that
look like years, 1900 to 2099, aside) that matches no value of the "after" results at its printed precision (as
written, or times 100 for a value between -1 and 1). Both lists are checked by eye: a number of the text may come
from a transformation (an exponent, a difference, a ratio) that no file holds.

    uv run --no-project -p 3.12 --with 'pandas>=3' --with statsmodels --with scipy --with numpyro --with jax \\
        python scripts/crowd/manuscript_numbers.py --before-summaries DIR --before-countries DIR \\
        --before-primary DIR --before-map DIR [--before-rules off] --after-summaries DIR --after-countries DIR \\
        --after-primary DIR --after-map DIR --after-rules RULES --tex paper/main.tex --output inventory.csv \\
        [--diff proposed.diff] [--after-root OUT/run [--before-root-map MAP.json]] \\
        [--unsourced unsourced.csv]
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

ROOT = HERE.parents[1]
RES = ROOT / "work"
GROUPS = {"docs": ROOT / "docs", "release": Path.home() / "crowd-jaywalking-results/release_4tu",
          "countries": RES / "countries", "localities": RES / "localities", "facility_types": RES / "facility_types",
          "map": RES / "map", "primary": RES / "primary", "spacing": RES / "spacing", "city_map": RES / "city_map",
          "where": RES / "where"}
MAX_ROWS = 5000
NUMBER = re.compile(r"(?<![\w.])(-|−|\$-)?(\d{1,3}(?:\{,\}\d{3})+|\d+)(\.\d+)?(\s*\\%)?")
SHARE_COLUMNS = {"u", "s", "u_low", "u_high", "s_low", "s_high", "needs_share", "s_demand"}


def values(summaries: Path, countries: Path, primary: Path, maps: Path, rules: str) -> dict[str, float]:
    import os
    import pandas as pd
    import exclusions
    from box_file_whatif import load_segments
    os.environ[exclusions.ENV] = rules
    exclusions._STATE = None
    out: dict[str, float] = {}
    s = load_segments(sorted(summaries.glob("summary_*.json")))
    for col, name in (("hours", "hours"), ("detected", "candidates"), ("jaywalking", "unmarked"),
                      ("compliant", "at a marking"), ("rejected", "rejected"), ("uncertain", "uncertain")):
        out[f"total {name}"] = float(s[col].sum())
    out["total segments"] = float(len(s))
    out["total judged crossings"] = float(s.jaywalking.sum() + s.compliant.sum())
    out["total unmarked share"] = float(s.jaywalking.sum() / (s.jaywalking.sum() + s.compliant.sum()))
    out["total localities"] = float(len(s.groupby(["country", "locality"])))
    p = pd.read_csv(primary / "primary_models.csv")
    for r in p.itertuples():
        for col in ("estimate", "low", "high"):
            v = getattr(r, col)
            if pd.notna(v):
                out[f"primary {r.part} | {r.unit} | {r.audit_model} | {r.analysis} | {r.specification} | {col}"] = v
    d = pd.read_csv(maps / "D_models.csv")
    for r in d.itertuples():
        for col in ("slope", "low", "high"):
            v = getattr(r, col)
            if pd.notna(v):
                out[f"map {r.kind} | {r.outcome} | {r.audit} | {r.unit} | {r.spec} | {col}"] = v
    for audit in ("qwen", "gemma"):
        a = pd.read_csv(countries / f"A1_countries_{audit}.csv")
        for r in a.itertuples():
            for col in ("u", "u_low", "u_high", "s", "psi", "psi_low", "psi_high", "rate", "hours", "unmarked",
                        "marked", "segments", "detected"):
                v = getattr(r, col)
                if pd.notna(v):
                    out[f"country {r.country} | {audit} | {col}"] = v
    return out


def group_values(root: Path, groups: list[str] | None = None) -> tuple[dict[str, float], list[str]]:
    """{group/file | row label | column: value} of every csv and json file under root/<group> (or, with a dict
    root, under each group's own folder), and the files not read."""
    import json
    import pandas as pd
    out: dict[str, float] = {}
    skipped: list[str] = []
    folders = root if isinstance(root, dict) else {g: root / g for g in (groups or GROUPS)}
    for g, folder in folders.items():
        folder = Path(folder)
        if not folder.is_dir():
            continue
        for f in sorted(folder.rglob("*")):
            rel = f"{g}/{f.relative_to(folder)}"
            if f.suffix == ".json":
                try:
                    data = json.loads(f.read_text(encoding="utf-8"))
                except (ValueError, UnicodeDecodeError):
                    skipped.append(rel)
                    continue
                for k, v in _leaves(data):
                    if isinstance(v, (int, float)) and not isinstance(v, bool):
                        out[f"{rel} | {k}"] = float(v)
            elif f.suffix == ".csv":
                try:
                    t = pd.read_csv(f, low_memory=False)
                except (ValueError, UnicodeDecodeError, pd.errors.ParserError):
                    skipped.append(rel)
                    continue
                if len(t) > MAX_ROWS:
                    skipped.append(rel)
                    continue
                nums = [c for c in t.columns if pd.api.types.is_numeric_dtype(t[c]) and t[c].dtype != bool]
                text = [c for c in t.columns if c not in nums]
                labels = ([" / ".join(map(str, r)) for r in t[text].itertuples(index=False)] if text
                          else [str(i) for i in range(len(t))])
                seen: dict[str, int] = {}
                for i, label in enumerate(labels):
                    k = seen[label] = seen.get(label, -1) + 1
                    row = label if k == 0 else f"{label} #{k}"
                    for c in nums:
                        v = t[c].iat[i]
                        if pd.notna(v):
                            out[f"{rel} | {row} | {c}"] = float(v)
    return out, skipped


def _leaves(x, prefix=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from _leaves(v, f"{prefix}.{k}" if prefix else str(k))
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from _leaves(v, f"{prefix}[{i}]")
    else:
        yield prefix, x


def significant(value: float, dec: int) -> int:
    return len(re.sub(r"[^0-9]", "", f"{abs(value):.{dec}f}").lstrip("0"))


def unsourced(tex: Path, after: dict[str, float]) -> list[dict]:
    """Numbers of the text with >= 3 significant digits that match no value of the results at printed precision."""
    import numpy as np
    v = np.array([x for x in after.values() if np.isfinite(x)], dtype=float)
    v = np.concatenate([v, 100 * v[np.abs(v) <= 1]])
    known = {d: set(np.round(v, d).tolist()) | set(np.round(-v, d).tolist()) for d in range(7)}
    rows = []
    for i, line in enumerate(tex.read_text(encoding="utf-8").splitlines(), 1):
        if line.lstrip().startswith("%"):
            continue
        for text, value, dec, _, at in tokens(line):
            if significant(value, dec) < 3 or (dec == 0 and 1900 <= value <= 2099):
                continue
            if round(value, dec) in known[min(dec, 6)]:
                continue
            rows.append({"line": i, "column": at, "written": text.strip(), "value": value,
                         "context": line[max(0, at - 70):at + 50].strip()})
    return rows


def tokens(line: str):
    for m in NUMBER.finditer(line):
        sign, whole, frac, pct = m.groups()
        text = (("-" if sign else "") + whole.replace("{,}", "") + (frac or ""))
        yield m.group(0), float(text), len(frac) - 1 if frac else 0, bool(pct), m.start()


def written_as(old_text: str, value: float, dec: int) -> str:
    """value written the way old_text is written: leading spaces, sign style, thousands as {,}, decimals, \\%."""
    lead = old_text[:len(old_text) - len(old_text.lstrip())]
    body = old_text.strip()
    number = f"{abs(value):,.{dec}f}" if "{,}" in body else f"{abs(value):.{dec}f}"
    number = number.replace(",", "{,}")
    sign = ""
    if value < 0:
        sign = "$-" if body.startswith("$-") else ("−" if body.startswith("−") else "-")
    pct = re.search(r"\s*\\%$", body)
    return lead + sign + number + (pct.group(0) if pct else "")


COUNTRIES: set[str] = set()


def countries_in(key: str) -> list[str]:
    """The country names in a source's row label; [""] (always on the line) when it names none."""
    if not COUNTRIES:
        import pandas as pd
        f = GROUPS["countries"] / "A1_countries_qwen.csv"
        COUNTRIES.update(pd.read_csv(f).country.astype(str) if f.exists() else [])
    parts = key.split(" | ")
    label = " | ".join(parts[1:-1])
    found = [c for c in COUNTRIES if c in label]
    return found or [""]


def proposed_diff(tex: Path, rows: list[dict]) -> str:
    """Unified diff of the manuscript with each listed number replaced by its new value (right to left per line)."""
    import difflib
    old = tex.read_text(encoding="utf-8").splitlines(keepends=True)
    new = list(old)
    for r in sorted(rows, key=lambda r: (r["line"], -r["column"])):
        line = new[r["line"] - 1]
        a, b = r["column"], r["column"] + len(r["written"])
        if line[a:b] != r["written"]:
            continue
        new[r["line"] - 1] = line[:a] + written_as(r["written"], r["new"], r["decimals"]) + line[b:]
    return "".join(difflib.unified_diff(old, new, str(tex), str(tex) + " (proposed)"))


def main() -> None:
    import pandas as pd
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for side in ("before", "after"):
        for what in ("summaries", "countries", "primary", "map"):
            p.add_argument(f"--{side}-{what}", type=Path, required=True)
        p.add_argument(f"--{side}-rules", default="off", help="rules file in force for this side, or off")
    p.add_argument("--tex", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--diff", type=Path, help="also write the replacements with a single source as a unified diff of "
                                             "the manuscript (proposed, not applied)")
    p.add_argument("--after-root", type=Path, help="output root of redo_all.py: every result group is a source")
    p.add_argument("--before-root-map", type=Path,
                   help="json {group: folder} of the old results (default: the current results' folders)")
    p.add_argument("--unsourced", type=Path, help="write the numbers of the text that match no result")
    args = p.parse_args()
    before = values(args.before_summaries, args.before_countries, args.before_primary, args.before_map,
                    args.before_rules)
    after = values(args.after_summaries, args.after_countries, args.after_primary, args.after_map, args.after_rules)
    if args.after_root:
        import json
        old_map = json.loads(args.before_root_map.read_text()) if args.before_root_map else GROUPS
        gb, skip_b = group_values({g: Path(f) for g, f in old_map.items()})
        ga, skip_a = group_values(args.after_root, [*old_map, "timing_robustness"])  # the last has no old side
        before.update(gb)
        after.update(ga)
        print("group sources:", len(gb), "old values,", len(ga), "new values; files not read:",
              len(set(skip_a) | set(skip_b)))
    pairs = []
    for k, b in before.items():
        a = after.get(k)
        if a is None:
            continue
        pct = k.split(" | ")[-1] in SHARE_COLUMNS or k == "total unmarked share"
        pairs.append((k, b, a, False))
        if pct:
            pairs.append((k + " (percent)", 100 * b, 100 * a, True))
    rows = []
    index: dict[int, dict[float, list[int]]] = {}  # per printed precision: old value -> pairs whose value changes
    for i, line in enumerate(args.tex.read_text(encoding="utf-8").splitlines(), 1):
        if line.lstrip().startswith("%"):
            continue
        written = {round(v, d) for _, v, d, _, _ in tokens(line)}
        for text, value, dec, is_pct, at in tokens(line):
            if dec == 0 and abs(value) < 100:
                continue
            digits = significant(value, dec)
            hits = []
            if dec not in index:
                index[dec] = {}
                for j, (_, b, a, _) in enumerate(pairs):
                    if round(a, dec) != round(b, dec):
                        index[dec].setdefault(round(b, dec), []).append(j)
            for k, b, a, pct in (pairs[j] for j in index[dec].get(value, [])):
                generic = "/" in k.split(" | ")[0]
                if dec == 0 and not k.startswith(("total", "country")) and not generic:
                    continue
                if generic and digits < 3:
                    continue
                if not (round(b, dec) == value and round(a, dec) != value):
                    continue
                if k.startswith("country ") and k.split(" | ")[0][len("country "):] not in line:
                    continue
                if generic and not any(c in line for c in countries_in(k)):
                    continue
                if k.startswith(("primary", "map")) and digits < 3:
                    row = k.rsplit(" | ", 1)[0].replace(" (percent)", "")
                    triple = [before.get(f"{row} | {c}") for c in ("estimate", "slope", "low", "high")]
                    if sum(t is not None and round(t * (100 if pct else 1), dec) in written for t in triple) < 2:
                        continue
                hits.append((k, b, a))
            if hits:
                hits.sort(key=lambda h: "/" in h[0].split(" | ")[0])  # the four specific sources first
                rows.append({"line": i, "column": at, "decimals": dec, "written": text,
                             "context": line[max(0, at - 70):at + 50].strip(),
                             "old": value, "new": round(hits[0][2], dec) if dec else round(hits[0][2]),
                             "sources": len(hits), "source": hits[0][0],
                             "other_sources": " ; ".join(f"{k} -> {round(a, dec)}" for k, _, a in hits[1:4])})
    pd.DataFrame(rows).to_csv(args.output, index=False)
    if args.diff:
        args.diff.write_text(proposed_diff(args.tex, [r for r in rows if r["sources"] == 1]), encoding="utf-8")
    print(len(rows), "numbers would change;", sum(r["sources"] == 1 for r in rows), "with a single source")
    if args.unsourced:
        u = unsourced(args.tex, after)
        pd.DataFrame(u, columns=["line", "column", "written", "value", "context"]).to_csv(args.unsourced, index=False)
        print(len(u), "numbers with at least three significant digits match no result")


if __name__ == "__main__":
    main()
