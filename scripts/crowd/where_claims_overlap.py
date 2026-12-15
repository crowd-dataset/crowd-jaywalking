"""Which claims of the hand-check form's claim task are among the crossings sampled for where people cross.

Item lists only: no reviewer answer is read. Inputs:
- the claim task's sample (scripts/crowd/make_validation_sample.py: 50 claims per continent, all where a continent has
  fewer, Python random.Random(seed 0), then shuffled; claim ids c001..), <results>/validation/sample.csv;
- the form's item list (task, item, has_clip; ids and flags only), work/review_form/items_*.csv;
- the sample of crossings (scripts/crowd/where_sample.py) and its picture list (main_sample_items.csv: a folder when
  the kept context pictures were found, a redraw item when they are redrawn);
- the release table of crossings (track and step-on frames) for the clip window of spike/review_clips.py: from 2 s
  (PAD_SECONDS) before the track starts to 2 s after it ends, at most 14 s (MAX_SECONDS), then centred on the step
  onto the road. "before" = step-on frame - clip start, "after" = clip end - end of the step onto the road, in
  seconds; the frame rate is the run's (picture list) or the track's frames over its duration. Clips recut later
  by time (part-aware) follow the same window. Optionally the duration of the local copies of the clips (ffprobe)
  as a check.

    uv run --no-project -p 3.12 python scripts/crowd/where_claims_overlap.py --output-dir OUT [--clips DIR]
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
from collections import Counter
from pathlib import Path
from statistics import median

HOME = Path.home() / "crowd-jaywalking-results"
REPO = Path(__file__).resolve().parents[2]
PAD_SECONDS, MAX_SECONDS = 2.0, 14.0  # spike/review_clips.py (not imported: it needs OpenCV and the file server)


def read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def window(track_start: int, track_end: int, step_on: int, fps: float) -> tuple[int, int]:
    start = max(0, track_start - int(PAD_SECONDS * fps))
    end = track_end + int(PAD_SECONDS * fps)
    if (end - start) / fps > MAX_SECONDS:
        start = max(start, step_on - int(MAX_SECONDS * fps / 2))
        end = start + int(MAX_SECONDS * fps)
    return start, end


def duration(path: Path) -> float | None:
    if not path.is_file():
        return None
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                         capture_output=True, text=True)
    try:
        return round(float(out.stdout.strip()), 2)
    except ValueError:
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--claims", type=Path, default=HOME / "validation/sample.csv")
    parser.add_argument("--form-items", type=Path,
                        default=REPO / "work/review_form/items_2026-12-09.csv")
    parser.add_argument("--sample", type=Path, default=REPO / "work/where_sample/sample.csv")
    parser.add_argument("--pictures", type=Path, default=REPO / "work/where_sample/main_sample_items.csv")
    parser.add_argument("--crossings", type=Path, default=HOME / "release_4tu/crossings.csv")
    parser.add_argument("--clips", type=Path, default=None, help="local copies of the claim clips (<claim_id>.mp4)")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    claims = read(args.claims)
    has_clip = {r["item"]: r["has_clip"] == "1" for r in read(args.form_items) if r["task"] == "A"}
    sample = {r["crossing_id"]: r for r in read(args.sample)}
    pictures = {r["crossing_id"]: r for r in read(args.pictures)}
    crossings = {"/".join(r[k] for k in ("machine", "run", "video_key", "person_id")): r
                 for r in read(args.crossings)}
    rows = []
    for c in claims:
        cid = "/".join(c[k] for k in ("machine", "run", "video_key", "person_id"))
        x = crossings.get(cid)
        row = {"claim_id": c["claim_id"], "crossing_id": cid, "continent": c["continent"], "country": c["country"],
               "on_form": c["claim_id"] in has_clip, "has_clip": has_clip.get(c["claim_id"], False),
               "in_release_table": x is not None, "label": x["jaywalking_label"] if x else "",
               "in_sample": cid in sample,
               "kept_pictures": bool(pictures.get(cid, {}).get("folder")),
               "redraw": bool(pictures.get(cid, {}).get("redraw_item"))}
        seconds = float(x["track_duration_seconds"] or 0) if x else 0
        fps = float(pictures.get(cid, {}).get("fps") or 0) or (
            (int(x["track_end_frame"]) - int(x["track_start_frame"])) / seconds if seconds > 0 else 0)
        if x and fps:
            t0, t1 = int(x["track_start_frame"]), int(x["track_end_frame"])
            s0, s1 = int(x["transition_start_frame"]), int(x["transition_end_frame"])
            start, end = window(t0, t1, s0, fps)
            row.update({"fps": round(fps, 3), "clip_seconds": round((end - start) / fps, 2),
                        "before_step_on_s": round((s0 - start) / fps, 2), "after_step_s": round((end - s1) / fps, 2)})
        if args.clips:
            row["local_clip_seconds"] = duration(args.clips / f"{c['claim_id']}.mp4")
        rows.append(row)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fields = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
    with (args.output_dir / "task_a_claims.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, restval="")
        writer.writeheader()
        writer.writerows(rows)

    def stats(values):
        values = sorted(v for v in values if v is not None)
        return {"n": len(values), "median": median(values), "min": values[0], "max": values[-1]} if values else {}

    both = [r for r in rows if r["in_sample"]]
    summary = {
        "claims": len(rows), "on_form": sum(r["on_form"] for r in rows),
        "with_clip_on_form": sum(r["has_clip"] for r in rows),
        "by_continent": dict(Counter(r["continent"] for r in rows)),
        "in_release_table": sum(r["in_release_table"] for r in rows),
        "labels": dict(Counter(r["label"] for r in rows)),
        "in_sample": len(both), "in_sample_with_kept_pictures": sum(r["kept_pictures"] for r in both),
        "in_sample_redraw": sum(r["redraw"] for r in both),
        "in_sample_with_clip": sum(r["has_clip"] for r in both),
        "in_sample_with_clip_and_pictures": sum(r["has_clip"] and r["kept_pictures"] for r in both),
        "in_sample_by_country": dict(Counter(r["country"] for r in both)),
        "clip_window_in_sample": {k: stats([r.get(k) for r in both]) for k in
                                  ("clip_seconds", "before_step_on_s", "after_step_s")},
        "clip_window_in_sample_with_clip": {k: stats([r.get(k) for r in both if r["has_clip"]]) for k in
                                            ("clip_seconds", "before_step_on_s", "after_step_s")},
    }
    if args.clips:
        summary["local_clip_seconds_with_clip"] = stats([r["local_clip_seconds"] for r in rows if r["has_clip"]])
    (args.output_dir / "task_a_claims_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
