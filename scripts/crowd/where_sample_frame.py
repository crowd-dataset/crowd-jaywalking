"""The sample of crossings coded for where they take place, against the data it was drawn from and the final data.

The sample was drawn from the release's per-crossing table of 2026-12-09 (--frame), which holds the run as counted.
  where_sample.json            crossings drawn, countries, countries kept whole, pictures drawn again, crossings coded,
                               and how many of them are no unmarked crossings of the final data, by reason
  where_sample_changes.csv     those crossings, with the reason
  where_frame_gap.json, .csv   candidates of the run as counted that the per-crossing table lacks. Counted run: the
                               per-person table with the rebuilt rows (counted_runs.with_missing_rows), the run
                               each summary counted, without the withdrawn segments, labels JAYWALKING, COMPLIANT and
                               UNCERTAIN. A row is missing when the table has no row of its segment and person; rows
                               that are there under another run of the segment are counted apart

The rules of the final data are those in force (configs/final_rules.json or CROWD_FINAL_RULES); the frame gap is taken
with the rules off.

    uv run --no-project -p 3.12 --with 'pandas>=3' python scripts/crowd/where_sample_frame.py \\
        --sample sample.csv --items main_sample_items.csv --answers answers_all.csv --pickle results_all.pkl \\
        --summaries run_summaries/summary_*.json --output-dir OUT
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exclusions  # noqa: E402
from counted_runs import counted_people, counted_runs, load_summaries, with_missing_rows  # noqa: E402

FRAME = Path.home() / "crowd-jaywalking-results/release_4tu/crossings.csv"
LABELS = ("JAYWALKING", "COMPLIANT", "UNCERTAIN")
NEW_LABEL = {"REJECTED": "rejected", "UNCERTAIN": "undecided", "COMPLIANT": "at a marking"}


def why_gone(row, state: dict, excluded: frozenset[str]) -> str:
    segment = exclusions._key(row.video_key)
    key = (row.machine, row.run, row.video_key, int(row.person_id))
    if segment in excluded:
        return "segment left out: " + state["rule2"].get(segment, "withdrawn")
    if key in state["relabel"]:
        return "relabelled by the timing correction: " + state["relabel"][key][0]
    if key in state["drop_people"]:
        return "cut out with a sped-up or slowed stretch"
    return "unknown"


def sample_changes(sample: pd.DataFrame, items: pd.DataFrame, answers: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    state, excluded = exclusions.state(), exclusions.excluded_keys()
    coded = set(items[items.item_id.isin(answers.item_id)].crossing_id)
    kept = exclusions.where_sample(sample)
    gone = sample[~sample.crossing_id.isin(kept.crossing_id)].copy()
    gone["why"] = [why_gone(r, state, excluded) for r in gone.itertuples()]
    gone["coded"] = gone.crossing_id.isin(coded)
    g = gone[gone.coded]
    relabelled = g.why[g.why.str.startswith("relabelled")].str.split(": ").str[-1]
    per_country = sample.groupby("country").size()
    report = {
        "drawn": len(sample), "countries": int(sample.country.nunique()),
        "most_per_country": int(per_country.max()),
        "countries_kept_whole": int((per_country < per_country.max()).sum()),
        "coded": int(sample.crossing_id.isin(coded).sum()),
        "not_shown": int((~sample.crossing_id.isin(coded)).sum()),
        "not_final_unmarked": len(g), "coded_final_unmarked": int(sample.crossing_id.isin(coded).sum()) - len(g),
        "relabelled": len(relabelled),
        "relabelled_to": {v: int((relabelled == k).sum()) for k, v in NEW_LABEL.items()},
        "in_segments_left_out": int(g.why.str.startswith("segment left out").sum()),
        "in_stretches_cut_out": int(g.why.str.startswith("cut out").sum()),
    }
    return gone[["crossing_id", "country", "video_key", "person_id", "why", "coded"]], report


def part(d: pd.DataFrame) -> dict:
    unmarked = d[d.jaywalking_label == "JAYWALKING"]
    return {"rows": len(d), "unmarked": len(unmarked), "segments": int(d.video_key.nunique()),
            "unmarked_by_country": {k: int(v) for k, v in unmarked.groupby("country").size().items()}}


def frame_gap(pickle: Path, summary_files: list[Path], frame: Path) -> tuple[pd.DataFrame, dict]:
    raw = exclusions.load_results(pickle)["per_person"]
    people = with_missing_rows(raw)
    summaries, runs_of = load_summaries(summary_files)
    people = counted_people(people, summaries, counted_runs(people, summaries, runs_of))
    people = people[~people.video_key.map(exclusions._key).isin(exclusions.excluded_keys())]
    cand = people[people.jaywalking_label.isin(LABELS)].copy()
    table = pd.read_csv(frame, low_memory=False)
    by_run = set(zip(table.machine, table.run, table.video_key, table.person_id.astype(int)))
    by_segment = set(zip(table.video_key, table.person_id.astype(int)))
    keys = list(zip(cand.machine, cand.run, cand.video_key, cand.person_id.astype(int)))
    cand["key_in_release"] = [t in by_run for t in keys]
    cand["other_run_in_release"] = [t not in by_run and t[2:] in by_segment for t in keys]
    raw_keys = set(zip(raw.machine, raw.run, raw.video_key, raw.person_id.astype(int)))
    cand["in_table_before_rebuild"] = [t in raw_keys for t in keys]
    cand["segment_in_release"] = cand.video_key.isin(set(table.video_key))
    miss = cand[~cand.key_in_release & ~cand.other_run_in_release]
    report = {
        "frame_rows": len(table), "frame_unmarked": int((table.jaywalking_label == "JAYWALKING").sum())
        if "jaywalking_label" in table else None,
        "counted_candidates_not_rejected": len(cand), "missing": part(miss),
        "missing_rows_only_among_rebuilt": part(miss[~miss.in_table_before_rebuild]),
        "missing_rows_of_segments_given_from_another_run": part(miss[miss.segment_in_release]),
        "same_segment_and_person_from_another_run": part(cand[cand.other_run_in_release]),
    }
    return miss[["machine", "run", "video_key", "person_id", "country", "jaywalking_label",
                 "in_table_before_rebuild", "segment_in_release"]], report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("sample", "items", "answers", "pickle"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--summaries", type=Path, nargs="+", required=True)
    p.add_argument("--frame", type=Path, default=FRAME, help="the per-crossing table the sample was drawn from")
    p.add_argument("--output-dir", type=Path, required=True)
    a = p.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    items = pd.read_csv(a.items)
    gone, report = sample_changes(pd.read_csv(a.sample), items, pd.read_csv(a.answers))
    report["drawn_again"] = int(items.redraw_item.notna().sum()) if "redraw_item" in items else None
    gone.to_csv(a.output_dir / "where_sample_changes.csv", index=False)
    (a.output_dir / "where_sample.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=1))
    os.environ[exclusions.ENV] = "off"
    exclusions._STATE = None
    miss, gap = frame_gap(a.pickle, sorted(a.summaries), a.frame)
    miss.to_csv(a.output_dir / "where_frame_gap.csv", index=False)
    (a.output_dir / "where_frame_gap.json").write_text(json.dumps(gap, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v if not isinstance(v, dict) else {x: y for x, y in v.items() if x != "unmarked_by_country"}
                      for k, v in gap.items()}, indent=1))


if __name__ == "__main__":
    main()
