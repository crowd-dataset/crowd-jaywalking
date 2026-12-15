"""Item lists for cutting the clips the review form still lacks, and the check of each claim's box timing.

Items of the form without a clip (an ids-only list: task, check, item, has_clip, ...) are split into
  claims_clips.csv   task A claims whose box can be drawn as the form's other clips were (spike/review_clips.py):
                     same columns and values as that cutter's list (from the run's details)
  audit_clips.csv    task B windows (window_id, video_id, start_second, seconds): only the 10 s of the upload matter
  time_claims.csv    task A claims to be cut with every frame placed by time, part-aware (spike/marking_stills.py
                     rows, as scripts/crowd/box_parts.py --gate writes them), because
                       (i)  their box file was changed by the data set's cuts (listed in the changed-box list, or the
                            run's segment is no longer a segment of the current mapping), or
                       (ii) the upload's stored rate is irregular (the run's average rate is not a standard rate:
                            24000/1001, 24, 25, 30000/1001, 30, 50, 60000/1001, 60, within 0.01), or MoviePy did not
                            seek to the segment start (start x rate at most 100 frames and not a whole number)
  recut_claims.csv   extra claims (--recut) cut by time into a separate folder, whatever the check says
  check.csv          every claim with the findings and the decision

    uv run --no-project -p 3.12 --with 'pandas>=3' python scripts/review/missing_clip_lists.py \
        items.csv changed_bbox.csv <out> --recut c189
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
sys.path.insert(0, str(ROOT / "scripts" / "crowd"))
from scripts.core import box_timing  # noqa: E402

HOME = Path.home() / "crowd-jaywalking-results"
STANDARD = [24000 / 1001, 24.0, 25.0, 30000 / 1001, 30.0, 50.0, 60000 / 1001, 60.0]
CLIP_FIELDS = ["claim_id", "video_id", "segment_start", "fps", "person_id", "track_start_frame", "track_end_frame",
               "transition_start_frame"]
TIME_FIELDS = CLIP_FIELDS + ["event", "output_frames", "crossing_method", "video_key", "part_status", "status_by",
                             "part_start", "frame_shift", "current_spans"]


def standard(rate: float) -> float | None:
    return next((s for s in STANDARD if abs(rate - s) < 0.01), None)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("items", type=Path)
    parser.add_argument("changed", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--recut", nargs="*", default=[])
    parser.add_argument("--mapping", type=Path, default=box_timing.helper_root() / "mapping.csv")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    items = list(csv.DictReader(args.items.open(encoding="utf-8")))
    claims_ids = [r["item"] for r in items if r["has_clip"] == "0" and r["task"] == "A"]
    window_ids = [r["item"] for r in items if r["has_clip"] == "0" and r["task"] == "B"]
    changed = {}
    for r in csv.DictReader(args.changed.open(encoding="utf-8")):
        start = int(r["file"][len(r["video_id"]) + 1:].split("_")[0])
        changed.setdefault((r["video_id"], start), set()).add(r["change"])
    segments = box_timing.mapping_segments(args.mapping)
    claims = {r["claim_id"]: r for r in csv.DictReader((HOME / "validation/sample.csv").open(encoding="utf-8"))}
    details = pd.read_pickle(HOME / "results_all.pkl")["details"]

    def row_of(claim_id: str) -> dict:
        claim = claims[claim_id]
        payload = details[(claim["machine"], claim["run"], claim["video_key"])]
        person = next(p for p in payload["result"]["person_decisions"] if str(p["person_id"]) == claim["person_id"])
        event, segment = person["event"], payload["segment"]
        return {"claim_id": claim_id, "video_id": segment["video_id"], "segment_start": segment["start_second"],
                "fps": payload["fps"], "person_id": person["person_id"], "track_start_frame": event["start_frame"],
                "track_end_frame": event["end_frame"], "transition_start_frame": event["transition_start_frame"],
                "event": json.dumps(event, sort_keys=True),
                "output_frames": (payload.get("trim") or {}).get("output_frames", ""),
                "crossing_method": payload.get("crossing_method", ""), "video_key": claim["video_key"],
                "part_status": "", "status_by": "", "part_start": "", "frame_shift": "",
                "current_spans": json.dumps(segments.get(segment["video_id"], []))}

    plain, timed, checks = [], [], []
    for claim_id in claims_ids:
        row = row_of(claim_id)
        video, start = row["video_id"], int(row["segment_start"])
        end = int(row["video_key"].rsplit("_e", 1)[1])
        average = float(row["fps"])
        nominal = standard(average)
        reasons = []
        if (video, start) in changed:
            reasons.append("box file in the changed-box list (" + ", ".join(sorted(changed[(video, start)])) + ")")
        if (start, end) not in [tuple(s) for s in segments.get(video, [])]:
            reasons.append("segment not in the current mapping")
        if nominal is None:
            reasons.append(f"irregular stored rate (average {average:.4f})")
        elif 0 < start and not box_timing.helper().moviepy_seeks(start, nominal) \
                and abs(start * nominal - round(start * nominal)) > 1e-6:
            reasons.append(f"MoviePy did not seek (start {start} s x {nominal:.3f})")
        (timed if reasons else plain).append(row)
        checks.append({"claim_id": claim_id, "video_key": row["video_key"], "average_rate": round(average, 4),
                       "findings": "; ".join(reasons) or "none", "cut_by": "time (marking_stills.py)" if reasons
                       else "review_clips.py as before"})
    windows = {r["window_id"]: r for r in csv.DictReader((HOME / "audit_check/sample.csv").open(encoding="utf-8"))}

    def write(name: str, fields: list, rows: list) -> None:
        with (args.output / name).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)

    write("claims_clips.csv", CLIP_FIELDS, plain)
    write("audit_clips.csv", ["window_id", "video_id", "start_second", "seconds"], [windows[w] for w in window_ids])
    write("time_claims.csv", TIME_FIELDS, timed)
    write("recut_claims.csv", TIME_FIELDS, [row_of(c) for c in args.recut])
    write("check.csv", ["claim_id", "video_key", "average_rate", "findings", "cut_by"], checks)
    print(f"claims {len(claims_ids)}: {len(plain)} as before, {len(timed)} by time; windows {len(window_ids)}; "
          f"recut {args.recut}")


if __name__ == "__main__":
    main()
