"""Cutter rows for a list of claims, with what the run recorded about its box file (for spike/repair_clips.py).

Columns as scripts/review/clip_box_audit.py writes them, plus output_frames (the run read the box file's first
output_frames frames only), the run's own copy of the tracks (tracking_csv) and of the box file it read
(precomputed_tracks), both paths on the Spike volume.

    uv run --no-project -p 3.12 --with 'pandas>=3' python scripts/review/track_check_lists.py OUT.csv c001 c002 ...
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import pandas as pd

HOME = Path.home() / "crowd-jaywalking-results"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("claims", nargs="+")
    args = parser.parse_args()
    claims = {r["claim_id"]: r for r in csv.DictReader((HOME / "validation/sample.csv").open(encoding="utf-8"))}
    details = pd.read_pickle(HOME / "results_all.pkl")["details"]
    rows = []
    for item in args.claims:
        claim = claims[item]
        payload = details[(claim["machine"], claim["run"], claim["video_key"])]
        person = next(p for p in payload["result"]["person_decisions"] if str(p["person_id"]) == claim["person_id"])
        event, segment = person["event"], payload["segment"]
        rows.append({"claim_id": item, "video_id": segment["video_id"], "segment_start": segment["start_second"],
                     "fps": payload["fps"], "person_id": claim["person_id"],
                     "track_start_frame": event["start_frame"], "track_end_frame": event["end_frame"],
                     "transition_start_frame": event["transition_start_frame"],
                     "crossing_method": payload.get("crossing_method", ""),
                     "run_track_frames": int(event["features"].get("track_frames") or 0),
                     "output_frames": (payload.get("trim") or {}).get("output_frames", ""),
                     "tracking_csv": payload.get("tracking_csv", ""),
                     "precomputed_tracks": payload.get("precomputed_tracks", ""),
                     "machine": claim["machine"], "run": claim["run"], "video_key": claim["video_key"]})
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), "rows")


if __name__ == "__main__":
    main()
