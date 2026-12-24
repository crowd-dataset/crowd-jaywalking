"""The crossing items of the hand check (unmarked-crossing claims and "at a marking" labels), with what is needed to
judge them again with other stage-2 settings (laptop; reads the runs' details and the CROWD checkout's mapping).

Per item (claims: claims/sample.csv of the hand check; "at a marking": marking/marking_sample.csv, items served in
marking/sample.csv): the run's segment, crossing event, rate and output frames, as make_marking_check.py lists them
(spike/marking_stills.py's columns), where its boxes are in the current box files (scripts/crowd/box_parts.py's
place(), with the checkout's mapping.csv and rate table; a withdrawn segment is "withdrawn"), the run's own stage-2
answers (label, context, crossing check) and the other judged crossings of the segment with their context and
crossing interval (the policy joins cues of crossings at most 10 s apart: scripts/core/policy.py, scene scope).
Reads no answer of the hand check.

    uv run --no-project -p 3.12 --with 'pandas>=3' python scripts/review/label_tuning_items.py \\
        --answers DIR --root ~/crowd-jaywalking-results --output OUT/crossing_items.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path, PureWindowsPath

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent / "crowd"))

FIELDS = ["task", "claim_id", "machine", "run", "video_id", "segment_start", "fps", "person_id", "track_start_frame",
          "track_end_frame", "transition_start_frame", "event", "output_frames", "crossing_method", "video_key",
          "part_status", "status_by", "part_start", "frame_shift", "current_spans", "run_label", "run_context",
          "run_check", "neighbours", "stored_evidence"]


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def item_row(root: Path, task: str, item: str, machine: str, run: str, video_key: str, person_id: int) -> dict:
    """The item's columns from the run's details of its segment."""
    payload = json.loads((root / machine / run / "details" / f"{video_key}.json").read_text(encoding="utf-8"))
    result = payload["result"]
    decisions = result["person_decisions"]
    person = next(d for d in decisions if int(d["person_id"]) == person_id)
    event = person["event"]
    segment = payload.get("segment", {})
    fps = float(payload["fps"])
    check = next((c for c in result.get("crossing_checks", []) if int(c.get("person_id", -1)) == person_id), None)
    neighbours = [{"person_id": int(d["person_id"]), "context": d["context"],
                   "interval": [d["event"]["transition_start_frame"] / fps, d["event"]["transition_end_frame"] / fps]}
                  for d in decisions if int(d["person_id"]) != person_id]
    video_path = result["video_path"]
    stem = (PureWindowsPath(video_path) if "\\" in video_path else Path(video_path)).stem
    folder = (root / machine / run / "evidence" / stem /
              f"person_{person_id}_transition_{event['transition_start_frame']}_{event['transition_end_frame']}")
    return {"task": task, "claim_id": item, "machine": machine, "run": run, "video_id": segment.get("video_id", ""),
            "segment_start": segment.get("start_second", ""), "fps": payload["fps"], "person_id": person_id,
            "track_start_frame": event["start_frame"], "track_end_frame": event["end_frame"],
            "transition_start_frame": event["transition_start_frame"], "event": json.dumps(event, sort_keys=True),
            "output_frames": (payload.get("trim") or {}).get("output_frames", ""),
            "crossing_method": payload.get("crossing_method", ""), "video_key": video_key,
            "run_label": person["label"], "run_context": json.dumps(person["context"], sort_keys=True),
            "run_check": json.dumps(check, sort_keys=True, default=str) if check else "",
            "neighbours": json.dumps(neighbours, sort_keys=True),
            "stored_evidence": str(folder.relative_to(root)) if any(folder.glob("frame_*_context.jpg")) else ""}


def annotate(rows: list[dict], excluded: set[str]) -> None:
    """Part columns as box_parts.py --annotate writes them (current mapping and rates of the CROWD checkout)."""
    import box_parts
    from scripts.core import box_timing

    checkout = box_timing.helper_root()
    segments = box_timing.mapping_segments(checkout / "mapping.csv")
    rates = box_parts.read_rates(checkout / "_output" / "rates.csv")
    for r in rows:
        if r["video_key"] in excluded:
            s = {"status": "withdrawn", "part_start": "", "frame_shift": ""}
        else:
            s = box_parts.place(r["video_key"], int(r["track_start_frame"]) + 1, int(r["track_end_frame"]) + 1,
                                segments, rates)
        r.update({"part_status": s["status"], "status_by": s.get("by", ""), "part_start": s["part_start"],
                  "frame_shift": s["frame_shift"], "current_spans": json.dumps(segments.get(r["video_id"], []))})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--answers", type=Path, required=True, help="the hand check's folder (item lists only)")
    parser.add_argument("--root", type=Path, required=True, help="the runs' results (machine/run/details)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = [item_row(args.root, "claims", r["claim_id"], r["machine"], r["run"], r["video_key"], int(r["person_id"]))
            for r in read_csv(args.answers / "claims" / "sample.csv")]
    served = {r["claim_id"] for r in read_csv(args.answers / "marking" / "sample.csv")}
    rows += [item_row(args.root, "marking", r["claim_id"], r["machine"], r["run"], r["video_key"],
                      int(r["person_id"]))
             for r in read_csv(args.answers / "marking" / "marking_sample.csv") if r["claim_id"] in served]
    from box_parts import box_exclusions

    annotate(rows, set(box_exclusions()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    counts = {}
    for r in rows:
        key = f"{r['task']}_{r['part_status']}"
        counts[key] = counts.get(key, 0) + 1
    print(json.dumps({"items": len(rows), **counts,
                      "claims_with_stored_evidence": sum(bool(r["stored_evidence"]) for r in rows
                                                         if r["task"] == "claims")}, indent=1))


if __name__ == "__main__":
    main()
