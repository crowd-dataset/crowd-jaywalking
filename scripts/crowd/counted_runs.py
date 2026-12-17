"""The run each summary counted: one definition for every script that reads the per-person table.

The per-person table (``results_all.pkl`` per_person, one row per tracked person and run) holds every run of a
segment that was run more than once, and lacks the rows of a few runs whose per_person_results.csv was written before
the run finished (their rows are rebuilt from the runs' details into a second file next to the pickle, see
scripts/crowd/rebuild_missing_rows.py). The reported counts come from the run summaries
(run_summaries/summary_*.json, the first summary that has a segment); each summary names its machine (file name)
and its runs (``failed_by_run``). Per segment:

  in_table   the summary's own run (machine and run named by the summary) when it is in the table and its counts of
             stage 1 crossings (predicted_crossing), unmarked (JAYWALKING) and at a marking (COMPLIANT) equal the
             summary's (detected, jaywalking, compliant): ``by`` = "summary's run". Otherwise a run of the table with
             those counts (``by`` = "all counts"), or with the unmarked and at-a-marking counts only (``by`` =
             "judged counts"); several such runs: the last in (machine, run) order
  zero       the summary counted no judged crossing and no run of the table matches: the segment stays in with no
             judged crossing
  missing    the summary counted crossings and no run of the table matches: the segment is unavailable, never zero

For zero and missing, ``fallback`` is the last run of the table that has the segment, if any: the release file has
always given the rows of that run for such a segment, flagged as not matching the summary.

    summaries, runs_of = load_summaries(paths)         # first summary per segment, its (machine, run)s
    status = counted_runs(per_person, summaries, runs_of)   # {video_key: Counted}
    people = counted_people(per_person, summaries, status)  # rows of the counted runs only
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from exclusions import load_summary

MISSING_ROWS = Path.home() / "crowd-jaywalking-results" / "per_person_missing_rows.csv"
JUDGED = ("JAYWALKING", "COMPLIANT")


@dataclass(frozen=True)
class Counted:
    status: str                      # "in_table", "zero" or "missing"
    run: tuple[str, str] | None      # (machine, run) whose rows are the counted ones (in_table only)
    by: str = ""                     # "summary's run", "all counts" or "judged counts" (in_table)
    fallback: tuple[str, str] | None = None  # zero or missing: the last run of the table that has the segment


def with_missing_rows(per_person: pd.DataFrame, missing_rows: Path | None = MISSING_ROWS) -> pd.DataFrame:
    """The per-person table plus the rebuilt rows of runs whose table was written before they finished (only rows of
    (video_key, machine, run) not already in the table)."""
    if missing_rows is None or not Path(missing_rows).is_file():
        return per_person
    extra = pd.read_csv(missing_rows, low_memory=False)
    have = set(zip(per_person.video_key, per_person.machine, per_person.run))
    extra = extra[[(k, m, r) not in have for k, m, r in zip(extra.video_key, extra.machine, extra.run)]]
    return pd.concat([per_person, extra], ignore_index=True) if len(extra) else per_person


def load_summaries(paths) -> tuple[dict, dict]:
    """({video_key: summary segment}, {video_key: {(machine, run), ...}}) from the first summary (sorted by path)
    that has each segment, as the analyses take them. The machine is the word after "summary_" in the file name, the
    runs are the summary's ``failed_by_run`` keys."""
    segments: dict[str, dict] = {}
    runs_of: dict[str, set] = {}
    for path in sorted(Path(p) for p in paths):
        machine = re.match(r"summary_([a-z0-9]+)", path.name).group(1)
        runs = {(machine, run) for run in json.loads(path.read_text(encoding="utf-8")).get("failed_by_run", {})}
        for s in load_summary(path)["segments"]:
            if s["video_key"] not in segments:
                segments[s["video_key"]] = s
                runs_of[s["video_key"]] = runs
    return segments, runs_of


def counted_runs(per_person: pd.DataFrame, summaries: dict, runs_of: dict | None = None) -> dict[str, Counted]:
    """{video_key: Counted} for every segment of `summaries` ({video_key: summary segment}); `runs_of` ({video_key:
    {(machine, run)}}, from load_summaries) names the summary's own runs."""
    rows = per_person[per_person.video_key.isin(summaries) & (per_person.predicted_crossing == True)]  # noqa: E712
    counts = rows.groupby(["video_key", "machine", "run"]).jaywalking_label.agg(
        j=lambda x: int((x == "JAYWALKING").sum()), c=lambda x: int((x == "COMPLIANT").sum()), d="size")
    runs: dict[str, list] = {}
    for (key, machine, run), r in counts.iterrows():
        runs.setdefault(key, []).append(((machine, run), (r.j, r.c, r.d)))
    out = {}
    for key, s in summaries.items():
        want = (int(s["jaywalking"]), int(s["compliant"]), int(s["detected"]))
        have = sorted(runs.get(key, []))
        own = [run for run, got in have if got == want and run in (runs_of or {}).get(key, ())]
        full = [run for run, got in have if got == want]
        judged = [run for run, got in have if got[:2] == want[:2]]
        if own:
            out[key] = Counted("in_table", own[-1], "summary's run")
        elif full:
            out[key] = Counted("in_table", full[-1], "all counts")
        elif judged and want[:2] != (0, 0):
            out[key] = Counted("in_table", judged[-1], "judged counts")
        else:
            out[key] = Counted("zero" if want[:2] == (0, 0) else "missing", None,
                               fallback=have[-1][0] if have else None)
    return out


def counted_people(per_person: pd.DataFrame, summaries: dict, status: dict | None = None) -> pd.DataFrame:
    """The rows of the per-person table that belong to the counted run of their segment (in_table only)."""
    status = status if status is not None else counted_runs(per_person, summaries)
    pick = {k: c.run for k, c in status.items() if c.status == "in_table"}
    keep = [pick.get(k) == (m, r) for k, m, r in zip(per_person.video_key, per_person.machine, per_person.run)]
    return per_person[keep]
