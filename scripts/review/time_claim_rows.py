"""Rows for claims to be cut by time, part-aware (spike/marking_stills.py through spike/missing_clips_job.sh), with
the columns of scripts/review/missing_clip_lists.py's time_claims.csv. The part is found by the cutter from the
current mapping (current_spans): the part's own box file, frames shifted by the part's start.

    uv run --no-project -p 3.12 --with 'pandas>=3' python scripts/review/time_claim_rows.py OUT.csv c039 c064 ...
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "review"))
from missing_clip_lists import HOME, TIME_FIELDS  # noqa: E402
from scripts.core import box_timing  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("claims", nargs="+")
    parser.add_argument("--mapping", type=Path, default=box_timing.helper_root() / "mapping.csv")
    args = parser.parse_args()
    segments = box_timing.mapping_segments(args.mapping)
    claims = {r["claim_id"]: r for r in csv.DictReader((HOME / "validation/sample.csv").open(encoding="utf-8"))}
    details = pd.read_pickle(HOME / "results_all.pkl")["details"]
    rows = []
    for item in args.claims:
        claim = claims[item]
        payload = details[(claim["machine"], claim["run"], claim["video_key"])]
        person = next(p for p in payload["result"]["person_decisions"] if str(p["person_id"]) == claim["person_id"])
        event, segment = person["event"], payload["segment"]
        rows.append({"claim_id": item, "video_id": segment["video_id"], "segment_start": segment["start_second"],
                     "fps": payload["fps"], "person_id": person["person_id"],
                     "track_start_frame": event["start_frame"], "track_end_frame": event["end_frame"],
                     "transition_start_frame": event["transition_start_frame"],
                     "event": json.dumps(event, sort_keys=True),
                     "output_frames": (payload.get("trim") or {}).get("output_frames", ""),
                     "crossing_method": payload.get("crossing_method", ""), "video_key": claim["video_key"],
                     "part_status": "", "status_by": "", "part_start": "", "frame_shift": "",
                     "current_spans": json.dumps(segments.get(segment["video_id"], []))})
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=TIME_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), "rows")


if __name__ == "__main__":
    main()
