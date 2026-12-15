"""Cut task A claim clips again with the person's box guaranteed (repair of clips that came out without it).

The form's cutter (review_clips.py) drew the rows of the person's raw track id and made the clip even when the
track file could not be read. The run, however, judged the person under stage 1's joined id: crowd-city joins
broken pieces of one person's track, and the chain takes its head's id, or a fresh id when the head's id was used
twice. So a clip showed no box when the track file failed, and only the head piece when the track was joined.

This cutter makes the clip exactly as review_clips.py does (same frames, same cut and encoding, red box of the
same width), but
  - the track file is fetched with patience (several attempts with a pause, a long read timeout);
  - the person is the run's joined id (stage 1's joining, as rebuild_evidence.py);
  - the box file is read as the run read it (its first output_frames frames, when the list gives them);
  - the run's track must be in the file: the confident rows (confidence >= the run's threshold) of the joined id
    span the run's first..last frame, exactly or within one frame (box_timing.span_tolerance: the end alone, or
    the whole track shifted; recorded per item; the boxes stay on the frames the current file gives them), and
    are as many as the run matched;
  - a clip is accepted only if the box is drawn on every frame of the clip where the joined id has a row, and
    on at least one frame. Otherwise the item is tried again in the next pass, and listed as not repaired.

    python spike/repair_clips.py LIST.csv OUT [--passes 6] [--pause 600] [--attempts 5] [--status status.csv]

Writes OUT/claims/clips/<claim_id>.mp4 and OUT/<status> (item, status, drawn, expected, frames, ...); items the
status file already gives as repaired are kept. With --verify no video is read: for clips already made (the list's
frames_before frames) it counts, from the track file, the frames the joined id has in the clip (expected) and those
of the raw id (what the form's cutter drew), and writes the status "complete" or "incomplete".
"""

from __future__ import annotations

import argparse
import csv
import sys
import tempfile
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from audit_frames import remote  # noqa: E402
from marking_stills import PERSON, draw, joined  # noqa: E402
from review_clips import MAX_SECONDS, PAD_SECONDS, encode, ffmpeg, source_args  # noqa: E402
from scripts.core import box_timing  # noqa: E402
from scripts.core.config import ProjectConfig  # noqa: E402
from scripts.crossing.crowd_city_crossing import MIN_CONFIDENCE  # noqa: E402
from scripts.crowd.crowd_source import CrowdVideoDownloader, ftp_credentials  # noqa: E402
from scripts.crowd.crowd_tracks import load_crowd_tracks  # noqa: E402

STATUS_FIELDS = ["item", "status", "drawn", "expected", "frames", "raw_id_frames_in_clip", "file_span_confident",
                 "file_rows_confident", "run_span", "run_track_frames", "end_tolerance_used", "span_tolerance",
                 "frames_read", "attempts",
                 "verdict_before", "drawn_before", "frames_before", "time"]


class Failed(Exception):
    """The item is not accepted in this pass."""


def patient(call, attempts: int, pause: float, what: str):
    """call() with up to `attempts` tries; a None result counts as a failure."""
    last = "no result"
    for attempt in range(1, attempts + 1):
        try:
            value = call()
            if value:
                return value, attempt
            last = "no result"
        except Exception as error:  # noqa: BLE001 - reported
            last = type(error).__name__
        if attempt < attempts:
            time.sleep(pause * attempt)
    raise Failed(f"{what}: {last} after {attempts} attempts")


def clip_frames(row: dict) -> tuple[int, int]:
    """The clip's segment frames, as review_clips.claim_clip chooses them."""
    fps = float(row["fps"])
    first, last = int(row["track_start_frame"]), int(row["track_end_frame"])
    step_on = int(row["transition_start_frame"])
    start = max(0, first - int(PAD_SECONDS * fps))
    end = last + int(PAD_SECONDS * fps)
    if (end - start) / fps > MAX_SECONDS:
        start = max(start, step_on - int(MAX_SECONDS * fps / 2))
        end = start + int(MAX_SECONDS * fps)
    return start, end


def track_of(downloader, settings, row: dict, folder: Path, attempts: int, pause: float):
    """The person's observations by segment frame under the run's joined id, after the span check."""
    path, tries = patient(lambda: downloader.download_track_file(
        row["video_id"], int(row["segment_start"]), int(float(row["fps"])), settings["bbox_ftp_folder"],
        settings["bbox_ftp_aliases"], folder), attempts, pause, "track file")
    limit = int(row["output_frames"]) if row.get("output_frames") else None  # the run read these frames only
    raw = load_crowd_tracks(path, max_frames=limit)
    person = int(row["person_id"])
    observations = joined(raw, float(row["fps"])) if row.get("crossing_method", "crowd_city") == "crowd_city" else raw
    mine = [o for o in observations if o.track_id == person and o.class_id == PERSON]
    confident = sorted(o.frame_index for o in mine if o.confidence >= MIN_CONFIDENCE)
    first, last = int(row["track_start_frame"]), int(row["track_end_frame"])
    tolerance = box_timing.span_tolerance((first, last), (confident[0], confident[-1]) if confident else None)
    facts = {"file_span_confident": f"{confident[0]}-{confident[-1]}" if confident else "none",
             "file_rows_confident": len(confident), "run_span": f"{first}-{last}",
             "run_track_frames": row.get("run_track_frames", ""), "attempts": tries,
             "end_tolerance_used": int(tolerance == "end+1"), "span_tolerance": tolerance or "",
             "frames_read": limit or "all"}
    if tolerance is None:
        raise Failed(f"the run's track is not in the current box file ({facts['file_span_confident']} against "
                     f"{first}-{last})", facts)
    if row.get("run_track_frames") and len(confident) != int(row["run_track_frames"]):
        raise Failed(f"{len(confident)} confident rows, the run matched {row['run_track_frames']}", facts)
    by_frame = {}
    for o in mine:
        by_frame.setdefault(o.frame_index, []).append(o)
    raw_frames = {o.frame_index for o in raw if o.track_id == person and o.class_id == PERSON}
    return by_frame, raw_frames, facts


def repair(row, out, downloader, settings, secrets, attempts, pause) -> dict:
    target = out / "claims" / "clips" / f"{row['claim_id']}.mp4"
    before = ("verdict_before", "drawn_before", "frames_before")
    status = {"item": row["claim_id"], **{k: row.get(k, "") for k in before}}
    fps = float(row["fps"])
    start, end = clip_frames(row)
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        try:
            by_frame, raw_frames, facts = track_of(downloader, settings, row, folder, attempts, pause)
        except Failed as error:
            status.update(error.args[1] if len(error.args) > 1 else {})
            return {**status, "status": f"not repaired: {error.args[0]}"}
        status.update(facts)
        (url, headers), _ = patient(lambda: remote(row["video_id"], settings, secrets), attempts, pause,
                                    "byte-range source")
        cut = folder / "cut.mp4"
        if not ffmpeg([*source_args(url, headers, int(row["segment_start"]) + start / fps, (end - start) / fps),
                       "-an", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "16", str(cut)]):
            return {**status, "status": "not repaired: cut failed"}
        capture = cv2.VideoCapture(str(cut))
        width, height = int(capture.get(3)), int(capture.get(4))
        raw = folder / "raw.mp4"
        writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        frame, drawn = start, 0
        while True:
            ok, image = capture.read()
            if not ok:
                break
            drawn += int(draw(image, by_frame, frame, int(row["person_id"])))
            writer.write(image)
            frame += 1
        writer.release()
        capture.release()
        expected = sum(1 for f in by_frame if start <= f < frame)
        status.update({"drawn": drawn, "expected": expected, "frames": frame - start,
                       "raw_id_frames_in_clip": sum(1 for f in raw_frames if start <= f < frame)})
        if drawn == 0 or drawn != expected:
            return {**status, "status": f"not repaired: box on {drawn} frames, the track has {expected}"}
        # encode() writes beside the target and renames it there: the temporary folder is on another device
        target.parent.mkdir(parents=True, exist_ok=True)
        if not encode(raw, target):
            return {**status, "status": "not repaired: encode failed"}
    return {**status, "status": "repaired"}


def verify(row, downloader, settings, attempts, pause) -> dict:
    """Track file only: would the form's clip of this row (frames_before frames) carry the whole box?"""
    before = ("verdict_before", "drawn_before", "frames_before")
    status = {"item": row["claim_id"], **{k: row.get(k, "") for k in before}}
    start, _ = clip_frames(row)
    end = start + int(row["frames_before"])
    with tempfile.TemporaryDirectory() as folder:
        try:
            by_frame, raw_frames, facts = track_of(downloader, settings, row, Path(folder), attempts, pause)
        except Failed as error:
            status.update(error.args[1] if len(error.args) > 1 else {})
            return {**status, "status": f"not verified: {error.args[0]}"}
    status.update(facts)
    expected = sum(1 for f in by_frame if start <= f < end)
    raw = sum(1 for f in raw_frames if start <= f < end)
    status.update({"expected": expected, "raw_id_frames_in_clip": raw, "frames": end - start, "drawn": ""})
    return {**status, "status": "complete" if raw == expected and expected > 0 else "incomplete"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("items", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--passes", type=int, default=6)
    parser.add_argument("--pause", type=float, default=600, help="seconds between passes")
    parser.add_argument("--attempts", type=int, default=5, help="tries of each download in one pass")
    parser.add_argument("--attempt-pause", type=float, default=30)
    parser.add_argument("--timeout", type=int, default=300, help="read timeout of the track file download")
    parser.add_argument("--status", default="status.csv", help="status file name in OUT")
    parser.add_argument("--verify", action="store_true", help="check clips already made; read no video")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    status_path = args.output / args.status
    done = ("complete", "incomplete") if args.verify else ("repaired",)
    settings = ProjectConfig.load().crowd_settings()
    secrets = ftp_credentials()
    downloader = CrowdVideoDownloader(
        base_url=settings["ftp_server"], username=secrets.username, password=secrets.password, token=secrets.token,
        aliases=settings["ftp_aliases"], timeout_seconds=max(args.timeout, int(settings["download_timeout_seconds"])),
        max_pages=int(settings["download_max_pages"]))
    rows = list(csv.DictReader(args.items.open(encoding="utf-8")))
    final = {}
    if status_path.is_file():
        final = {r["item"]: r for r in csv.DictReader(status_path.open(encoding="utf-8")) if r["status"] in done}
    for n in range(1, args.passes + 1):
        todo = [r for r in rows if final.get(r["claim_id"], {}).get("status") not in done]
        if not todo:
            break
        print(time.strftime("%F %T"), f"pass {n}: {len(todo)} items", flush=True)
        for row in todo:
            try:
                if args.verify:
                    status = verify(row, downloader, settings, args.attempts, args.attempt_pause)
                else:
                    status = repair(row, args.output, downloader, settings, secrets, args.attempts,
                                    args.attempt_pause)
            except Failed as error:
                status = {"item": row["claim_id"], "status": f"not repaired: {error.args[0]}"}
            status["time"] = time.strftime("%F %T")
            final[row["claim_id"]] = status
            print(status["time"], f"{row['claim_id']}: {status['status']} (drawn {status.get('drawn', '')}, "
                  f"expected {status.get('expected', '')}, raw id {status.get('raw_id_frames_in_clip', '')})",
                  flush=True)
            with status_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=STATUS_FIELDS, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(final[r["claim_id"]] for r in rows if r["claim_id"] in final)
        if n < args.passes and any(s["status"] not in done for s in final.values()):
            time.sleep(args.pause)
    left = [r["claim_id"] for r in rows if final.get(r["claim_id"], {}).get("status") not in done]
    print(time.strftime("%F %T"), f"{args.status}: {len(rows) - len(left)} of {len(rows)} settled; left: "
          f"{' '.join(left) or 'none'}", flush=True)


if __name__ == "__main__":
    main()
