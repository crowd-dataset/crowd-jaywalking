"""Why is a claim's run track not in the current box file? A diagnostic, nothing for the form.

Per claim of LIST (scripts/review/track_check_lists.py) it compares three things:
  - the run's own copy of what it read (tracking_csv on the volume, written by the run; and the box file it
    downloaded, precomputed_tracks, when that copy still exists),
  - the current box file from the file server, read as the run read it (first output_frames frames) and whole,
  - stage 1's joining applied to each.
It writes OUT/<claim>.json and OUT/summary.csv:
  run_copy            whether the run's copy exists, rows; the person's joined span and rows in it (does our joining
                      reproduce the run's event from the run's own rows?)
  same_rows           the run's rows against the current file's (limited) rows: equal, or the first frame that differs
                      and the counts of rows only in one of them
  current_limited / current_whole: the run's person id in the current file after joining: confident span and rows
  carrier             the joined id(s) of the current file whose boxes are the run's person's boxes (same frame, IoU >=
                      0.9), with the share of the run's rows each carries: this identifies the person by the boxes;
                      carrier_shifted: the same one frame later or earlier
  tracks_at_event     the joined tracks of the current file present at the step onto the road, with span, rows, box
and OUT/<claim>.jpg: the frame at the step onto the road (cut as the form's clips are), every joined track of the
current file in yellow with its id, the run's person (from the run's copy) in red.

    python spike/track_diagnose.py LIST.csv OUT [--attempts 5] [--timeout 300]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from audit_frames import remote  # noqa: E402
from marking_stills import PERSON, joined  # noqa: E402
from repair_clips import Failed, patient  # noqa: E402
from review_clips import ffmpeg, source_args  # noqa: E402
from scripts.core.config import ProjectConfig  # noqa: E402
from scripts.core.tracking import load_observations_csv  # noqa: E402
from scripts.crossing.crowd_city_crossing import MIN_CONFIDENCE  # noqa: E402
from scripts.crowd.crowd_source import CrowdVideoDownloader, ftp_credentials  # noqa: E402
from scripts.crowd.crowd_tracks import load_crowd_tracks  # noqa: E402

YELLOW, RED = (0, 220, 255), (40, 40, 230)


def iou(a, b) -> float:
    w = max(0.0, min(a.x2, b.x2) - max(a.x1, b.x1))
    h = max(0.0, min(a.y2, b.y2) - max(a.y1, b.y1))
    inter = w * h
    union = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter
    return inter / union if union > 0 else 0.0


def person_span(observations, person: int) -> dict:
    rows = sorted(o.frame_index for o in observations if o.track_id == person and o.class_id == PERSON
                  and o.confidence >= MIN_CONFIDENCE)
    return {"span": f"{rows[0]}-{rows[-1]}" if rows else "none", "confident_rows": len(rows)}


def key(o) -> tuple:
    return (o.frame_index, o.track_id, o.class_id, round(o.box.x1, 4), round(o.box.y1, 4), round(o.box.x2, 4),
            round(o.box.y2, 4))


def same_rows(run, current) -> dict:
    a, b = {key(o) for o in run}, {key(o) for o in current}
    only_run, only_current = a - b, b - a
    first = min([k[0] for k in only_run | only_current], default=None)
    return {"equal": not only_run and not only_current, "run_rows": len(a), "current_rows": len(b),
            "only_in_run": len(only_run), "only_in_current": len(only_current), "first_differing_frame": first}


def carriers(run_person, current_joined, offset: int = 0) -> list:
    by_frame = {}
    for o in current_joined:
        if o.class_id == PERSON:
            by_frame.setdefault(o.frame_index, []).append(o)
    counts = {}
    for o in run_person:
        best = max(by_frame.get(o.frame_index + offset, []), key=lambda c: iou(o.box, c.box), default=None)
        if best is not None and iou(o.box, best.box) >= 0.9:
            counts[best.track_id] = counts.get(best.track_id, 0) + 1
    total = max(len(run_person), 1)
    return [{"joined_id": k, "rows": v, "share": round(v / total, 3)}
            for k, v in sorted(counts.items(), key=lambda kv: -kv[1])]


def tracks_at(current_joined, frame: int) -> list:
    spans = {}
    for o in current_joined:
        if o.class_id == PERSON:
            spans.setdefault(o.track_id, []).append(o)
    out = []
    for track, rows in spans.items():
        at = [o for o in rows if o.frame_index == frame]
        if at:
            frames = sorted(o.frame_index for o in rows if o.confidence >= MIN_CONFIDENCE)
            b = at[0].box
            out.append({"joined_id": track, "span": f"{frames[0]}-{frames[-1]}" if frames else "none",
                        "confident_rows": len(frames), "box": [round(b.x1, 4), round(b.y1, 4), round(b.x2, 4),
                                                               round(b.y2, 4)]})
    return out


def picture(row, settings, secrets, frame: int, current_joined, run_person, target: Path, folder: Path) -> str:
    found = remote(row["video_id"], settings, secrets)
    if not found:
        return "no byte-range source"
    url, headers = found
    fps = float(row["fps"])
    still = folder / "frame.png"
    if not ffmpeg([*source_args(url, headers, int(row["segment_start"]) + frame / fps, 1.0 / fps), "-frames:v",
                   "1", str(still)]) or not still.is_file():
        return "cut failed"
    image = cv2.imread(str(still))
    height, width = image.shape[:2]
    for o in current_joined:
        if o.frame_index == frame and o.class_id == PERSON:
            p1, p2 = (int(o.box.x1 * width), int(o.box.y1 * height)), (int(o.box.x2 * width), int(o.box.y2 * height))
            cv2.rectangle(image, p1, p2, YELLOW, 2)
            cv2.putText(image, str(o.track_id), (p1[0], max(p1[1] - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, YELLOW, 2)
    for o in run_person:
        if o.frame_index == frame:
            cv2.rectangle(image, (int(o.box.x1 * width), int(o.box.y1 * height)),
                          (int(o.box.x2 * width), int(o.box.y2 * height)), RED, 3)
    cv2.putText(image, f"{row['claim_id']} frame {frame}: yellow = current file, joined ids; red = the run's person",
                (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.imwrite(str(target), image, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return "ok"


def diagnose(row, out, downloader, settings, secrets, attempts, pause) -> dict:
    fps, person = float(row["fps"]), int(row["person_id"])
    limit = int(row["output_frames"]) if row.get("output_frames") else None
    report = {"claim_id": row["claim_id"], "run_span": f"{row['track_start_frame']}-{row['track_end_frame']}",
              "run_track_frames": row.get("run_track_frames"), "output_frames": limit}
    run_rows = []
    tracking = Path(row.get("tracking_csv") or "/nonexistent")
    report["run_copy"] = {"path": str(tracking), "exists": tracking.is_file()}
    if tracking.is_file():
        run_rows = load_observations_csv(tracking)
        report["run_copy"].update({"rows": len(run_rows), "person_joined": person_span(joined(run_rows, fps), person),
                                   "person_raw": person_span(run_rows, person)})
    pre = Path(row.get("precomputed_tracks") or "/nonexistent")
    report["run_download"] = {"path": str(pre), "exists": pre.is_file()}
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        path, tries = patient(lambda: downloader.download_track_file(
            row["video_id"], int(row["segment_start"]), int(fps), settings["bbox_ftp_folder"],
            settings["bbox_ftp_aliases"], folder), attempts, pause, "track file")
        report["attempts"] = tries
        if pre.is_file():
            report["run_download"]["same_bytes_as_current"] = pre.read_bytes() == Path(path).read_bytes()
        limited = load_crowd_tracks(path, max_frames=limit)
        whole = load_crowd_tracks(path)
        joined_limited, joined_whole = joined(limited, fps), joined(whole, fps)
        report["current_limited"] = {"rows": len(limited), "person_joined": person_span(joined_limited, person),
                                     "person_raw": person_span(limited, person),
                                     "max_raw_id": max((o.track_id for o in limited), default=None)}
        report["current_whole"] = {"rows": len(whole), "person_joined": person_span(joined_whole, person),
                                   "max_raw_id": max((o.track_id for o in whole), default=None)}
        if run_rows:
            report["same_rows"] = same_rows(run_rows, limited)
            run_person = [o for o in joined(run_rows, fps) if o.track_id == person and o.class_id == PERSON]
            report["carrier"] = carriers(run_person, joined_limited)
            report["carrier_raw"] = carriers(run_person, limited)
            # the same boxes one frame later or earlier in the current file (a track shifted as a whole)
            report["carrier_shifted"] = {d: carriers(run_person, joined_limited, d) for d in (-1, 1)}
        else:
            run_person = []
        step = int(row["transition_start_frame"])
        report["tracks_at_event"] = tracks_at(joined_limited, step)
        report["picture"] = picture(row, settings, secrets, step, joined_limited, run_person,
                                    out / f"{row['claim_id']}.jpg", folder)
    (out / f"{row['claim_id']}.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("items", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--attempts", type=int, default=5)
    parser.add_argument("--attempt-pause", type=float, default=30)
    parser.add_argument("--timeout", type=int, default=300)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    settings = ProjectConfig.load().crowd_settings()
    secrets = ftp_credentials()
    downloader = CrowdVideoDownloader(
        base_url=settings["ftp_server"], username=secrets.username, password=secrets.password, token=secrets.token,
        aliases=settings["ftp_aliases"], timeout_seconds=max(args.timeout, int(settings["download_timeout_seconds"])),
        max_pages=int(settings["download_max_pages"]))
    summary = []
    for row in csv.DictReader(args.items.open(encoding="utf-8")):
        try:
            r = diagnose(row, args.output, downloader, settings, secrets, args.attempts, args.attempt_pause)
            line = {"claim_id": r["claim_id"], "status": "ok", "run_span": r["run_span"],
                    "run_copy": r["run_copy"].get("person_joined", {}).get("span", "no copy"),
                    "same_rows": (r.get("same_rows") or {}).get("equal", ""),
                    "first_differing_frame": (r.get("same_rows") or {}).get("first_differing_frame", ""),
                    "current_limited": r["current_limited"]["person_joined"]["span"],
                    "current_whole": r["current_whole"]["person_joined"]["span"],
                    "carrier": " ".join(f"{c['joined_id']}:{c['share']}" for c in r.get("carrier", [])),
                    "carrier_shifted": " ".join(f"{d:+d}:{c['joined_id']}:{c['share']}"
                                                for d, found in r.get("carrier_shifted", {}).items() for c in found),
                    "picture": r["picture"]}
        except Failed as error:
            line = {"claim_id": row["claim_id"], "status": f"failed: {error.args[0]}"}
        print(time.strftime("%F %T"), json.dumps(line), flush=True)
        summary.append(line)
    fields = ["claim_id", "status", "run_span", "run_copy", "same_rows", "first_differing_frame", "current_limited",
              "current_whole", "carrier", "carrier_shifted", "picture"]
    with (args.output / "summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, restval="")
        writer.writeheader()
        writer.writerows(summary)


if __name__ == "__main__":
    main()
