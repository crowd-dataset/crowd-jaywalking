"""Item lists for drawing again the pictures of sampled unmarked crossings that kept none (spike/missing_clips_job.sh).

For each crossing of pictures_missing.csv (where_pictures.py): the crossing event and segment from the run's details
(results_all.pkl), in the columns of the cutter's time_claims.csv (scripts/review/time_claim_rows.py), so
spike/marking_stills.py draws them by time and part-aware: the box file of the part that holds the frames now
(current_spans from the current mapping), the run's joined id, the pictures drawn with the pipeline's evidence code.
item ids w001... in the order of the missing list; the other three lists of the job are written empty.

    uv run --no-project -p 3.12 --with 'pandas>=3' python scripts/crowd/where_redraw_rows.py \
        work/where_sample/pictures_missing.csv work/where_sample/redraw
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "review"))
from missing_clip_lists import CLIP_FIELDS, HOME, TIME_FIELDS  # noqa: E402
from scripts.core import box_timing  # noqa: E402


def row_of(item: str, crossing: dict, payload: dict, segments: dict) -> dict:
    person = next(p for p in payload["result"]["person_decisions"]
                  if str(p["person_id"]) == crossing["person_id"])
    event, segment = person["event"], payload["segment"]
    return {"claim_id": item, "video_id": segment["video_id"], "segment_start": segment["start_second"],
            "fps": payload["fps"], "person_id": person["person_id"],
            "track_start_frame": event["start_frame"], "track_end_frame": event["end_frame"],
            "transition_start_frame": event["transition_start_frame"],
            "event": json.dumps(event, sort_keys=True),
            "output_frames": (payload.get("trim") or {}).get("output_frames", ""),
            "crossing_method": payload.get("crossing_method", ""), "video_key": crossing["video_key"],
            "part_status": "", "status_by": "", "part_start": "", "frame_shift": "",
            "current_spans": json.dumps(segments.get(segment["video_id"], []))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("missing", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--mapping", type=Path, default=box_timing.helper_root() / "mapping.csv")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    segments = box_timing.mapping_segments(args.mapping)
    sys.path.insert(0, str(ROOT / "scripts" / "crowd"))
    from exclusions import load_results
    details = load_results(HOME / "results_all.pkl")["details"]
    rows, keys = [], []
    for n, r in enumerate(csv.DictReader(args.missing.open(encoding="utf-8")), start=1):
        machine, run, video_key, person_id = r["crossing_id"].split("/")
        crossing = {"video_key": video_key, "person_id": person_id}
        rows.append(row_of(f"w{n:03d}", crossing, details[(machine, run, video_key)], segments))
        keys.append({"item_id": f"w{n:03d}", "crossing_id": r["crossing_id"]})
    for name, fields, data in (("time_claims.csv", TIME_FIELDS, rows), ("claims_clips.csv", CLIP_FIELDS, []),
                               ("recut_claims.csv", TIME_FIELDS, []),
                               ("audit_clips.csv", ["window_id", "video_id", "start_second", "seconds"], []),
                               ("items_key.csv", ["item_id", "crossing_id"], keys)):
        with (args.output_dir / name).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(data)
    changed = sum(1 for r in rows if len(json.loads(r["current_spans"])) > 1)
    print(len(rows), "rows;", changed, "on videos with more than one current segment")


if __name__ == "__main__":
    main()
