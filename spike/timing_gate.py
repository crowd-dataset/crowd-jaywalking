"""A check of the box timing on a few real items before the task D clips are made (on Spike, file server read).

For each item (rows as spike/marking_stills.py reads them, from scripts/crowd/box_parts.py --gate), the frames
around the step onto the road are read twice from the upload on the file server:

  OLD  as task A's clips were cut (spike/review_clips.py): ffmpeg seeks to segment_start + f0 / average rate and
       the frames after it are counted at the run's average rate
  NEW  box frame-count k is the frame on screen at segment_start + (k - 1) / r (scripts/core/box_timing.py, the
       CROWD timing helper), r from the video header

and the person's box of the current box file (the part the frames are in now) is drawn on both. Written per item to
<out>/<claim_id>/: old_new.jpg (six frames, OLD left, NEW right), old_new.mp4 (both side by side, written at r) and
timing.json (r, the average rate, the times used, the part, and for every frame the shift of OLD against NEW that
makes the two pictures most alike, in frames: 0 means both pairings give the same picture). The pictures are a
check only; none of them goes into the review form.

    python spike/timing_gate.py gate_items.csv <out>
"""

import argparse
import csv
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from audit_frames import remote  # noqa: E402
from marking_stills import (NotShown, crossing_event, draw, observations_of, placement, run_segment,  # noqa: E402
                            timed_frames)
from review_clips import ffmpeg, source_args  # noqa: E402
from scripts.core import box_timing  # noqa: E402
from scripts.core.config import ProjectConfig  # noqa: E402
from scripts.crowd.crowd_source import CrowdVideoDownloader, ftp_credentials  # noqa: E402

SECONDS = 2.0  # around the step onto the road
SEARCH = 40  # frames either way when matching OLD to NEW
HALF_WIDTH = 640


def old_frames(url, headers, row, fps, first, last, folder):
    """Segment frames first..last as task A's clips paired them: seek to S + first / fps, count frames."""
    start, _ = run_segment(row)
    seek = start + first / fps
    cut = folder / "old.mp4"
    if not ffmpeg([*source_args(url, headers, seek, (last - first + 1) / fps), "-an", "-c:v", "libx264",
                   "-preset", "ultrafast", "-crf", "16", str(cut)]):
        raise box_timing.TimingError("the old cut failed")
    capture = cv2.VideoCapture(str(cut))
    frames = {}
    frame = first
    while frame <= last:
        ok, image = capture.read()
        if not ok:
            break
        frames[frame] = image
        frame += 1
    capture.release()
    return seek, frames


def small(image):
    height, width = image.shape[:2]
    return cv2.resize(image, (HALF_WIDTH, int(height * HALF_WIDTH / width)))


def likeness(a, b) -> float:
    a = cv2.cvtColor(cv2.resize(a, (160, 90)), cv2.COLOR_BGR2GRAY).astype(np.float32)
    b = cv2.cvtColor(cv2.resize(b, (160, 90)), cv2.COLOR_BGR2GRAY).astype(np.float32)
    return float(np.abs(a - b).mean())


def caption(image, text):
    cv2.rectangle(image, (0, 0), (image.shape[1], 30), (0, 0, 0), -1)
    cv2.putText(image, text, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return image


def gate_item(row, out, downloader, settings, secrets):
    item = row["claim_id"]
    folder_out = out / item
    folder_out.mkdir(parents=True, exist_ok=True)
    fps = float(row["fps"])
    event = crossing_event(json.loads(row["event"]))
    found = remote(row["video_id"], settings, secrets)
    if not found:
        return item, "no byte-range source"
    url, headers = found
    rate = box_timing.url_rate(url, headers)
    part_start, shift, part_frames = placement(row, rate, event.start_frame, event.end_frame)
    step = event.transition_start_frame
    first = max(event.start_frame, step - int(SECONDS * rate), shift)
    last = min(event.end_frame, step + int(SECONDS * rate), shift + part_frames - 1)
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        observations, tolerance = observations_of(downloader, settings, row, part_start, shift, folder, fps,
                                                  event)
        by_frame = {}
        for o in observations:
            by_frame.setdefault(o.frame_index, []).append(o)
        o0 = max(first - SEARCH, 0)
        seek, old = old_frames(url, headers, row, fps, o0, last + SEARCH, folder)
        new = {f: (image, t) for f, image, t in timed_frames(url, headers, row, rate, first, last, folder)}
    shifts, pairs = {}, []
    for f, (image, t) in new.items():
        scores = {d: likeness(image, old[f + d]) for d in range(-SEARCH, SEARCH + 1) if f + d in old}
        if scores:
            shifts[f] = min(scores, key=scores.get)
        if f in old:
            left = caption(small(old[f].copy()), f"OLD f{f}: frame {f - o0} after seek {seek:.3f}s, avg {fps:.4f}")
            right = small(image.copy())
            draw(left, by_frame, f, event.person_id)
            draw(right, by_frame, f, event.person_id)
            caption(right, f"NEW f{f} (k {f + 1}) t {t:.4f}s, r {rate:.5f}"
                           + (f", span {tolerance}" if tolerance else ""))
            pairs.append((f, np.hstack([left, right])))
    if not pairs:
        return item, "no frames to compare"
    writer = cv2.VideoWriter(str(folder_out / "old_new_raw.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), rate,
                             pairs[0][1].shape[1::-1])
    for _, image in pairs:
        writer.write(image)
    writer.release()
    ffmpeg(["-i", str(folder_out / "old_new_raw.mp4"), "-c:v", "libx264", "-crf", "23", "-pix_fmt", "yuv420p",
            "-an", str(folder_out / "old_new.mp4")])
    (folder_out / "old_new_raw.mp4").unlink(missing_ok=True)
    picks = [pairs[round(i * (len(pairs) - 1) / 5)][1] for i in range(6)]
    cv2.imwrite(str(folder_out / "old_new.jpg"), np.vstack(picks), [cv2.IMWRITE_JPEG_QUALITY, 85])
    values = list(shifts.values())
    report = {"claim_id": item, "video_id": row["video_id"], "segment_start": run_segment(row)[0],
              "r": rate, "average_fps": fps, "part_start": part_start, "frame_shift": shift,
              "span_tolerance": tolerance, "frames": [first, last], "step_onto_road": step, "old_seek_seconds": seek,
              "new_times": [new[first][1], new[max(new)][1]] if new else None,
              "provenance": box_timing.provenance("time", rate),
              "old_minus_new_frames": {"median": float(np.median(values)) if values else None,
                                       "min": min(values, default=None), "max": max(values, default=None),
                                       "at_step": shifts.get(step), "per_frame": shifts}}
    (folder_out / "timing.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return item, (f"ok, r {rate:.5f}, average {fps:.5f}, OLD - NEW median {report['old_minus_new_frames']['median']}"
                  + (f", span tolerance {tolerance}" if tolerance else ""))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("items", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--passes", type=int, default=1, help="passes over the items a transient failure left")
    parser.add_argument("--pause", type=float, default=600, help="seconds between passes")
    parser.add_argument("--timeout", type=int, default=0, help="read timeout of the track file (0: the setting's)")
    arguments = parser.parse_args()
    if not shutil.which("ffmpeg"):
        raise SystemExit("ffmpeg is needed")
    box_timing.provenance("time", None)  # the helper must be there
    settings = ProjectConfig.load().crowd_settings()
    secrets = ftp_credentials()
    downloader = CrowdVideoDownloader(
        base_url=settings["ftp_server"], username=secrets.username, password=secrets.password, token=secrets.token,
        aliases=settings["ftp_aliases"],
        timeout_seconds=max(arguments.timeout, int(settings["download_timeout_seconds"])),
        max_pages=int(settings["download_max_pages"]),
    )
    with arguments.items.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    transient = ("no byte-range source", "not shown: track file failed")
    todo = rows
    for done_passes in range(1, arguments.passes + 1):
        again = []
        for n, row in enumerate(todo, start=1):  # one reader at a time
            try:
                item, status = gate_item(row, arguments.output, downloader, settings, secrets)
            except NotShown as reason:
                item, status = row["claim_id"], f"not shown: {reason}"
            except box_timing.TimingError as error:
                item, status = row["claim_id"], f"timing failed: {error}"
            print(time.strftime("%F %T"), f"pass {done_passes} {n}/{len(todo)} {item}: {status}", flush=True)
            if status.startswith(transient):
                again.append(row)
        todo = again
        if not todo:
            break
        if done_passes < arguments.passes:
            time.sleep(arguments.pause)
    if todo:
        print(time.strftime("%F %T"), "left after every pass: " + " ".join(r["claim_id"] for r in todo), flush=True)
    print("GATE_DONE", flush=True)


if __name__ == "__main__":
    main()
