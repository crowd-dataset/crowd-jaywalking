"""Box audit of the task A clips: is the person's red box on the frames where the person's track says it should be?

For each clip the cutter (spike/review_clips.py) logged "box on D of N frames". The clip covers segment frames
start..start+N-1 (the cutter's range: 2 s before the track to 2 s after, at most 14 s centred on the step onto the
road); the box is drawn where the track file has the person. Without reading the track file, the frames the track
gives in that range are estimated from the run's saved event: the matched frames of the track (features
track_frames) spread evenly over the track's span, times the part of the span inside the clip. Verdict:
  no box      D = 0 where the track gives frames: wrong (the track file was not read)
  low         D below half the estimate: wrong or a gappy track, to be cut again with the track checked
  short       D below the estimate by more than a tenth (and 5 frames): to be cut again with the track checked
  ok          otherwise

    uv run --no-project -p 3.12 --with 'pandas>=3' python scripts/review/clip_box_audit.py \
        work/review_form/box_frames_2026-12-05.csv <out.csv>

The estimate counts the run's confident rows; the cutter draws every row of the id, so D above it is normal.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import pandas as pd

HOME = Path.home() / "crowd-jaywalking-results"
PAD_SECONDS, MAX_SECONDS = 2.0, 14.0  # as spike/review_clips.py


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("box_frames", type=Path, help="item, frames with box, frames (from the cutter's log)")
    parser.add_argument("output", type=Path)
    parser.add_argument("--repair-list", type=Path, help="write the cutter's rows of every item that is not ok")
    parser.add_argument("--verify-list", type=Path, help="write the cutter's rows of the items that are ok")
    parser.add_argument("--new-claims", type=Path, help="claim ids (column claim_id) of clips still to be made")
    parser.add_argument("--new-list", type=Path, help="write the cutter's rows of those claims")
    args = parser.parse_args()
    claims = {r["claim_id"]: r for r in csv.DictReader((HOME / "validation/sample.csv").open(encoding="utf-8"))}
    details = pd.read_pickle(HOME / "results_all.pkl")["details"]
    rows, repair, verify, new = [], [], [], []

    def cutter_row(item: str, verdict: str, drawn, frames) -> dict:
        claim = claims[item]
        payload = details[(claim["machine"], claim["run"], claim["video_key"])]
        person = next(p for p in payload["result"]["person_decisions"] if str(p["person_id"]) == claim["person_id"])
        event, segment = person["event"], payload["segment"]
        return {"claim_id": item, "video_id": segment["video_id"], "segment_start": segment["start_second"],
                "fps": payload["fps"], "person_id": claim["person_id"], "track_start_frame": event["start_frame"],
                "track_end_frame": event["end_frame"], "transition_start_frame": event["transition_start_frame"],
                "crossing_method": payload.get("crossing_method", ""),
                "run_track_frames": int(event["features"].get("track_frames") or 0),
                "verdict_before": verdict, "drawn_before": drawn, "frames_before": frames}

    for item, drawn, frames in csv.reader(args.box_frames.open(encoding="utf-8")):
        claim = claims[item]
        payload = details[(claim["machine"], claim["run"], claim["video_key"])]
        person = next(p for p in payload["result"]["person_decisions"] if str(p["person_id"]) == claim["person_id"])
        event, fps = person["event"], float(payload["fps"])
        first, last, step_on = event["start_frame"], event["end_frame"], event["transition_start_frame"]
        start = max(0, first - int(PAD_SECONDS * fps))
        end = last + int(PAD_SECONDS * fps)
        if (end - start) / fps > MAX_SECONDS:
            start = max(start, step_on - int(MAX_SECONDS * fps / 2))
            end = start + int(MAX_SECONDS * fps)
        read_end = start + int(frames) - 1
        span = last - first + 1
        inside = max(0, min(last, read_end) - max(first, start) + 1)
        matched = int(event["features"].get("track_frames") or span)
        expected = round(matched * inside / span)
        drawn = int(drawn)
        verdict = ("no box" if drawn == 0 and expected > 0 else "low" if drawn < 0.5 * expected
                   else "short" if drawn < expected - max(5, 0.1 * expected) else "ok")
        rows.append({"item": item, "drawn": drawn, "frames": int(frames), "expected": expected,
                     "track_span": f"{first}-{last}", "matched_frames": matched, "clip_range": f"{start}-{read_end}",
                     "frames_of_span_in_clip": inside, "average_fps": round(fps, 4), "verdict": verdict})
        (verify if verdict == "ok" else repair).append(cutter_row(item, verdict, drawn, int(frames)))
    if args.new_claims:
        new = [cutter_row(r["claim_id"], "not cut yet", "", "")
               for r in csv.DictReader(args.new_claims.open(encoding="utf-8"))]
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for path, items in ((args.repair_list, repair), (args.verify_list, verify), (args.new_list, new)):
        if path and items:
            with path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(items[0]))
                writer.writeheader()
                writer.writerows(items)
    counts = pd.Series([r["verdict"] for r in rows]).value_counts().to_dict()
    print(len(rows), counts)
    print(json.dumps({v: [r["item"] for r in rows if r["verdict"] == v] for v in ("no box", "low", "short")}))


if __name__ == "__main__":
    main()
