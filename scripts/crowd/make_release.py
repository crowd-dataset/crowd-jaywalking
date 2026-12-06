"""Data package for the paper (to archive with a DOI, e.g. 4TU.ResearchData): no video, no boxes, no people's images.

Writes into <output>:
  crossings.csv        one row per person stage 1 proposed as crossing in a counted segment: segment, CROWD person ID,
                       track and step-onto-road frames, stage 2 label (COMPLIANT = at a marking, JAYWALKING =
                       unmarked, NOT_EVALUATED = rejected as not crossing, UNCERTAIN) and the marking-check answers.
                       For each segment the run whose counts the run summaries used (segments run twice, e.g. by a
                       refresh, appear once); a segment no run matches exactly takes the last run (flag column).
  law.csv              stage 3 per unmarked crossing: country rule set, label, reason, per-condition answers.
  audit_windows.csv    the random street-audit windows; audit_qwen.csv and audit_gemma.csv the models' crossing,
                       road and footway answers per window.
  countries.csv, cities.csv, segments.csv   the per-country, per-city and per-segment tables of the paper.
  README.md            what each file holds.

    uv run --no-project -p 3.12 --with 'pandas>=3' python scripts/crowd/make_release.py \
        ~/crowd-jaywalking-results/results_all.pkl paper_data/stats/summary_*.json --output <folder> \
        --windows results/audit_windows.csv --qwen <answers>/qwen3.8-27b --gemma <answers>/gemma4-31b
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd

CROSSING = ["video_key", "video_id", "start_second", "end_second", "continent", "country", "iso3", "city", "state",
            "person_id", "track_start_frame", "track_end_frame", "transition_start_frame", "transition_end_frame",
            "track_duration_seconds", "jaywalking_label", "marked_crosswalk", "permissive_pedestrian_signal",
            "authorised_crossing_sign", "prohibitive_pedestrian_signal", "visibility", "decision_reason", "machine",
            "run"]
LAW = ["video_id", "person_id", "country", "state", "locality", "label", "reason", "verdicts", "verdict_sources",
       "legal_basis", "machine", "run"]


def audit_answers(windows: pd.DataFrame, folder: Path) -> pd.DataFrame:
    rows = []
    for clip in windows.clip_id:
        path = folder / f"{clip}.json"
        if not path.is_file():
            continue
        answer = json.loads(path.read_text(encoding="utf-8")).get("answer")
        if not answer:
            continue
        row = {"clip_id": clip}
        for part in ("scene", "road", "left_side", "right_side", "crossing"):
            for key, value in answer.get(part, {}).items():
                row[f"{part}.{key}"] = value
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pickle", type=Path)
    parser.add_argument("summaries", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--windows", type=Path, default=Path("results/audit_windows.csv"))
    parser.add_argument("--qwen", type=Path, required=True)
    parser.add_argument("--gemma", type=Path, required=True)
    parser.add_argument("--docs", type=Path, default=Path("docs"))
    arguments = parser.parse_args()
    arguments.output.mkdir(parents=True, exist_ok=True)

    data = pd.read_pickle(arguments.pickle)
    segments = {}
    for path in sorted(arguments.summaries):
        for s in json.loads(path.read_text(encoding="utf-8"))["segments"]:
            segments.setdefault(s["video_key"], s)
    people = data["per_person"]
    people = people[people.video_key.isin(segments) & (people.predicted_crossing == True)].copy()  # noqa: E712
    counts = people.groupby(["video_key", "machine", "run"]).jaywalking_label.agg(
        unmarked=lambda x: int((x == "JAYWALKING").sum()), marked=lambda x: int((x == "COMPLIANT").sum()),
        detected="size").reset_index()
    counts["exact"] = [r.unmarked == segments[r.video_key]["jaywalking"] and r.marked == segments[r.video_key][
        "compliant"] and r.detected == segments[r.video_key]["detected"] for r in counts.itertuples()]
    exact = counts[counts.exact].drop_duplicates("video_key", keep="last")
    rest = counts[~counts.video_key.isin(exact.video_key)].drop_duplicates("video_key", keep="last")
    pick = pd.concat([exact, rest])
    crossings = people.merge(pick[["video_key", "machine", "run", "exact"]], on=["video_key", "machine", "run"])
    crossings = crossings.drop_duplicates(["video_key", "person_id"], keep="last")
    crossings = crossings[CROSSING + ["exact"]].rename(columns={"exact": "segment_counts_match_summary"})
    crossings.to_csv(arguments.output / "crossings.csv", index=False)

    law = data["law"]
    keys = crossings[["video_key", "person_id", "machine", "run"]].rename(columns={"video_key": "video_id"})
    law = law.merge(keys, on=["video_id", "person_id", "machine", "run"])
    law[LAW].to_csv(arguments.output / "law.csv", index=False)

    windows = pd.read_csv(arguments.windows)
    windows.to_csv(arguments.output / "audit_windows.csv", index=False)
    for name, folder in (("qwen", arguments.qwen), ("gemma", arguments.gemma)):
        audit_answers(windows, folder).to_csv(arguments.output / f"audit_{name}.csv", index=False)
    for source, target in (("audit_by_country.csv", "countries.csv"), ("audit_by_city.csv", "cities.csv"),
                           ("crossings_by_country.csv", "crossings_by_country.csv")):
        if (arguments.docs / source).is_file():
            shutil.copy(arguments.docs / source, arguments.output / target)
    pd.DataFrame(segments.values()).to_csv(arguments.output / "segments.csv", index=False)

    labels = crossings.jaywalking_label.value_counts().to_dict()
    split = ", ".join(f"{k} {v}" for k, v in labels.items())
    rows = [
        ("crossings.csv", len(crossings), "Every person stage 1 proposed as crossing in front of the camera car, with "
         f"stage 2's label (COMPLIANT: at a zebra crossing, traffic light or crossing sign; JAYWALKING: unmarked; "
         f"NOT_EVALUATED: rejected as not crossing; UNCERTAIN): {split}; the marking-check answers; 0-based frames"),
        ("law.csv", len(law), "Stage 3 per unmarked crossing in the countries with a rule set: label, reason, "
         "answer and source per condition"),
        ("segments.csv", len(segments), "Counted segments: country, locality, hours, people tracked, crossings "
         "detected, rejected, at a marking, unmarked, uncertain"),
        ("audit_windows.csv", len(windows), "The random 10-second street-audit windows (segment, start second)"),
        ("audit_qwen.csv, audit_gemma.csv", "", "The two models' audit answers per window"),
        ("countries.csv, cities.csv", "", "Per-country and per-city tables of the audit models"),
    ]
    table = "\n".join(f"| {a} | {b} | {c} |" for a, b, c in rows)
    text = (
        "# Missing crossings and unmarked pedestrian crossings in 67 countries: data\n\n"
        "Data of the paper (code: https://github.com/crowd-dataset/crowd-jaywalking). The footage is the CROWD "
        "dataset (https://github.com/crowd-dataset/crowd); no video, image or box is included, only the identifiers "
        "needed to find each crossing in CROWD (video_key = crowd_<YouTube id>_s<start>_e<end>, person_id = CROWD "
        "track ID).\n\n| File | Rows | Content |\n|---|---|---|\n" + table + "\n\n"
        "segment_counts_match_summary is false for the few segments whose rows could not be matched exactly to the "
        "run the paper's counts come from (the last run is used for them). Licence: CC BY 4.0.\n")
    (arguments.output / "README.md").write_text(text, encoding="utf-8")
    print(len(crossings), labels, "segments exact", int(pick.exact.sum()), "of", len(pick), "law", len(law))


if __name__ == "__main__":
    main()
