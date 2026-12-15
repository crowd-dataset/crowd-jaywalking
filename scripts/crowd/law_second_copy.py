"""Stage-3 records made on a second copy of a counted segment: may they count for the counted copy? (read only)

A few segments were processed twice under the same run name on two machines; the summary counts one copy, but stage 3
(the law check) ran on the other. A record of the other copy is linked to the counted crossing (same segment and
person) only when, for that person, both copies read the same detection file (same precomputed track file, same trim,
same fps) and gave the same stage-2 result (label and the frames of the crossing event, from the run details). This
script makes the check for every final unmarked crossing without a stage-3 record of its own copy and writes
configs/law_second_copy.csv: one row per crossing with the copy that has the record and the outcome of each check;
scripts/crowd/exclusions.py links the records of the rows whose check holds when the rules of the final data are in
force.

    uv run --no-project -p 3.12 --with 'pandas>=3' python scripts/crowd/law_second_copy.py \\
        --missing <final_data output>/law_missing.csv --output configs/law_second_copy.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

FRAMES = ["start_frame", "end_frame", "transition_start_frame", "transition_end_frame"]


def decision(detail: dict | None, person: int) -> dict | None:
    """The stage-2 decision of a person in a copy's run details (label and crossing event); the per-person table
    holds only the counted copy, the run details hold both."""
    if not detail:
        return None
    found = [d for d in (detail.get("result") or {}).get("person_decisions") or [] if int(d["person_id"]) == person]
    return found[0] if len(found) == 1 else None


def detection(detail: dict) -> tuple:
    trim = detail.get("trim") or {}
    return (Path(str(detail.get("precomputed_tracks", ""))).name, detail.get("tracks_source"), detail.get("fps"),
            trim.get("requested_start_second"), trim.get("requested_end_second"), trim.get("output_frames"))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--missing", type=Path, required=True, help="law_missing.csv of scripts/crowd/final_data.py")
    p.add_argument("--pickle", type=Path, default=Path("~/crowd-jaywalking-results/results_all.pkl").expanduser())
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    data = pd.read_pickle(args.pickle)  # the run outputs as written: this compares two copies of the raw run
    details = data["details"]
    law = data["law"]
    law = law[law["source"] == "."]
    missing = pd.read_csv(args.missing)
    missing = missing[~missing["unmarked_only_after_correction"].astype(bool)]
    rows = []
    for m in missing.itertuples(index=False):
        rec = law[(law["video_id"].astype(str) == m.video_key) & (law["person_id"].astype(int) == int(m.person_id))
                  & (law["run"] == m.run) & (law["machine"] != m.machine)]
        row = {"video_key": m.video_key, "person_id": int(m.person_id), "counted_machine": m.machine,
               "run": m.run, "record_machine": "", "law_label": "", "same_detection_file": False,
               "same_stage2_label": False, "same_track_frames": False, "linked": False}
        if len(rec) == 1:
            other = rec["machine"].iloc[0]
            row.update(record_machine=other, law_label=rec["label"].iloc[0])
            a, b = details.get((m.machine, m.run, m.video_key)), details.get((other, m.run, m.video_key))
            row["same_detection_file"] = bool(a and b and detection(a) == detection(b))
            da, db = decision(a, int(m.person_id)), decision(b, int(m.person_id))
            if da and db:
                row["same_stage2_label"] = da["label"] == db["label"]
                row["same_track_frames"] = all(da["event"].get(f) == db["event"].get(f) for f in FRAMES)
            row["linked"] = row["same_detection_file"] and row["same_stage2_label"] and row["same_track_frames"]
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(args.output, index=False)
    print(f"{len(out)} crossings; record on another copy {int((out.record_machine != '').sum())}; same detection "
          f"file {int(out.same_detection_file.sum())}; same stage-2 label {int(out.same_stage2_label.sum())}; same "
          f"track frames {int(out.same_track_frames.sum())}; linked {int(out.linked.sum())}")


if __name__ == "__main__":
    main()
