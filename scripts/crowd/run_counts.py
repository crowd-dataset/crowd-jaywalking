"""Counts of the runs themselves, from the run summaries as written (the rules of the final data play no part here).

  run_counts.json             planned, finished and unfinished segments (all, the first sixteen countries, the 51
                              others), why segments did not finish, and the segments withdrawn from the data set
                              after the runs (configs/excluded_segments.csv) with their hours, crossings and windows
  planned_by_country.csv      planned, finished and unfinished segments per country, with its group
  withdrawn_segments.csv      the analysed segments withdrawn from the data set
  crossing_check_review.csv   the crossing check of stage 2 against the reviewer's reading of the same people, per
                              setting of the model (the "validation" records of the summaries)

A segment planned or finished by several runs counts once. The reason of an unfinished segment comes from the runs'
errors.csv files (--errors, a folder that holds them at any depth, runs named *_16bit); a segment that failed for
several reasons takes the first of: no track file, video not opened, video not on the file server, file server, model.
The reasons are given by the error's message and by the step that failed; they differ in three segments, where the file
server failed while the track file was read.

    uv run --no-project -p 3.12 --with 'pandas>=3' python scripts/crowd/run_counts.py \\
        --summaries run_summaries/summary_*.json --windows results/audit_windows.csv \\
        [--errors ~/crowd-jaywalking-results] --output-dir OUT
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# the countries of the first two samples; the only ones also run with the model at 4 bits (except India and the seven
# added after it)
FIRST = ("China", "Japan", "Bangladesh", "France", "Sweden", "Denmark", "South Korea", "Vietnam", "India", "Brazil",
         "Indonesia", "Poland", "South Africa", "Thailand", "Türkiye", "United States")
SETTINGS = (("stored", "4-bit, window around the crossing"), ("control", "16-bit, window around the crossing"),
            ("whole_track", "16-bit, whole track"))
REASONS = ("no track file", "video could not be opened", "video not on the file server", "file server kept failing",
           "model failed", "other or no error on record")


def by_message(r: dict) -> str:
    """The reason by what the error says: "no track file" only when none was found."""
    if "precomputed CROWD tracks" in r["error"]:
        return REASONS[0]
    if "No frames were extracted" in r["error"]:
        return REASONS[1]
    if "was not found on the file server" in r["error"]:
        return REASONS[2]
    if "file server" in r["error"]:
        return REASONS[3]
    if r["error_type"] == "VLMError":
        return REASONS[4]
    return REASONS[5]


def by_step(r: dict) -> str:
    """The reason by the step that failed: "no track file" also when the file server failed while it was read."""
    return REASONS[0] if r["stage"] == "tracks" else by_message(r)


def read_errors(folder: Path) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = defaultdict(list)
    for f in sorted(folder.rglob("*_16bit/errors.csv")):
        with f.open(encoding="utf-8", newline="") as h:
            for r in csv.DictReader(h):
                out[r["video_key"]].append(r)
    return out


def review_table(records: list[dict]) -> list[dict]:
    """Agreement of the crossing check with the reviewer, over the people every setting answered for."""
    usable = [r for r in records if not r["control"].startswith("ERROR")]
    crossed = [r for r in usable if r["reviewer"] in ("crossing_marked", "crossing_unmarked")]
    others = [r for r in usable if r not in crossed]
    rows = []
    for column, name in SETTINGS:
        found = sum(r[column] == "YES" for r in crossed)
        wrong = sum(r[column] == "YES" for r in others)
        rows.append({"setting": name, "agrees": found + len(others) - wrong, "people": len(usable), "found": found,
                     "crossed": len(crossed), "found_share": found / len(crossed), "accepted_not_crossing": wrong,
                     "not_crossing": len(others), "reviewed": len(records), "errors": len(records) - len(usable)})
    return rows


def write(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--summaries", type=Path, nargs="+", required=True)
    p.add_argument("--windows", type=Path, required=True, help="the audit windows as drawn")
    p.add_argument("--errors", type=Path, help="folder with the runs' errors.csv (without it: no reasons)")
    p.add_argument("--gemma", type=Path, help="answers of the second audit model, one json per window")
    p.add_argument("--output-dir", type=Path, required=True)
    a = p.parse_args()
    planned: dict[str, set[str]] = defaultdict(set)
    done: dict[str, dict] = {}
    review: list[dict] = []
    for f in sorted(a.summaries):
        part = json.loads(f.read_text(encoding="utf-8"))
        for country, keys in part["planned_keys"].items():
            planned[country].update(keys)
        for s in part["segments"]:
            done.setdefault(s["video_key"], s)
        review += part.get("validation", [])
    with (ROOT / "configs" / "excluded_segments.csv").open(encoding="utf-8", newline="") as h:
        listed = {r["video_key"] for r in csv.DictReader(h)}
    with a.windows.open(encoding="utf-8", newline="") as h:
        rows = list(csv.DictReader(h))
    windows = [r["video_key"] for r in rows]
    out = [s for k, s in done.items() if k in listed]
    hours = sum(s["hours"] for s in done.values())
    errors = read_errors(a.errors) if a.errors and a.errors.is_dir() else {}
    report: dict = {"countries": len(planned), "errors_read_from": str(a.errors) if errors else None}
    for name, countries in (("all", sorted(planned)), ("first_sixteen", FIRST),
                            ("others", sorted(set(planned) - set(FIRST)))):
        want = set().union(*(planned[c] for c in countries))
        missing = sorted(want - set(done))
        report[name] = {"countries": len(countries), "planned": len(want), "finished": len(want & set(done)),
                        "unfinished": len(missing)}
        if errors:
            for rule, label in ((by_message, "unfinished_by_message"), (by_step, "unfinished_by_step")):
                why = Counter(min((rule(r) for r in errors.get(k, [])), key=REASONS.index, default=REASONS[-1])
                              for k in missing)
                report[name][label] = dict(why.most_common())
    report["withdrawn"] = {
        "segments": len(out), "hours": sum(s["hours"] for s in out),
        "share_of_hours_pct": 100 * sum(s["hours"] for s in out) / hours,
        "at_marking": sum(s["compliant"] for s in out), "unmarked": sum(s["jaywalking"] for s in out),
        "audit_windows": sum(k in listed for k in windows)}
    report["audit_windows_drawn"] = len(windows)
    if a.gemma:  # answers of the second audit model, without the withdrawn segments
        coded = {f.stem for f in a.gemma.glob("*.json")}
        report["windows_coded_by_second_model"] = sum(
            r["clip_id"] in coded and r["video_key"] not in listed for r in rows)
    a.output_dir.mkdir(parents=True, exist_ok=True)
    (a.output_dir / "run_counts.json").write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n",
                                                  encoding="utf-8")
    write(a.output_dir / "planned_by_country.csv",
          [{"country": c, "group": "first_sixteen" if c in FIRST else "others", "planned": len(k),
            "finished": len(k & set(done)), "unfinished": len(k - set(done))}
           for c, k in sorted(planned.items())])
    write(a.output_dir / "withdrawn_segments.csv",
          [{"video_key": s["video_key"], "country": s["country"], "hours": s["hours"]} for s in out])
    if review:
        write(a.output_dir / "crossing_check_review.csv", review_table(review))
    print(json.dumps(report, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
