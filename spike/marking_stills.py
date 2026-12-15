"""Clips and still pictures of the "at a marking" hand check (task D of the review form), on Spike.

Stage 2 deleted the evidence pictures of people it labelled COMPLIANT (crowd_keep_evidence: false) and the claim
clips are gone, so both are made here from the upload on the file server, read by byte ranges (two short pieces per
item, spike/audit_frames.py's remote()), with every frame placed by time through scripts/core/box_timing.py (the
CROWD repo's timing helper): box frame-count k of the run's segment is the upload's frame on screen at
segment_start + (k - 1) / r, r read from the video header. Nothing falls back to the average rate.

Per item (rows of marking_clips_parts.csv from scripts/crowd/box_parts.py --annotate):
  claims/<claim_id>.mp4        from 2 s before the track to 2 s after it (at most 14 s, centred on the step onto the
                               road), the person's box in red, written at r (as spike/review_clips.py draws task A's)
  stills/<claim_id>_<k>.jpg    task A's eight pictures, drawn as scripts/law/rebuild_evidence.py draws them
                               (EvidenceBuilder on the crossing event saved with the label and the segment's track
                               file with stage 1's joined ids): context frames 0 to 5, close-up 6, path of the feet 7
  not_shown.csv                items that cannot be shown from the current data set, with the reason
  timing.json                  box timing provenance (mode, helper commit) and r per item

The box file is the one of the current data set: CROWD split box files at cuts (the part that starts where the old
file started keeps its name and frame-counts, a later part counts from 1 again, rows inside a cut are in no file).
The run's frames are found in the current part with the current mapping (column current_spans) and r; an item whose
track lies (partly) in a cut, or whose segment was withdrawn, is listed in not_shown.csv. The person's track in the
current file must span exactly the frames of the saved event, or the item is not shown either (never a guess).

Items whose pictures and clip exist are skipped, so a second pass retries only the failed ones. --workers readers
at once (the file server takes at most 8 readers in all).

    python spike/marking_stills.py marking_clips_parts.csv <out> --workers 2
"""

import argparse
import csv
import json
import re
import shutil
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from audit_frames import remote  # noqa: E402
from review_clips import MAX_SECONDS, PAD_SECONDS, RED, encode  # noqa: E402
from scripts.core import box_timing  # noqa: E402
from scripts.core.config import ProjectConfig  # noqa: E402
from scripts.core.evidence import EvidenceBuilder  # noqa: E402
from scripts.core.models import CrossingEvent, CrossingFeatures, RejectionReason  # noqa: E402
from scripts.crowd.crowd_source import CrowdVideoDownloader, ftp_credentials  # noqa: E402
from scripts.crossing.crowd_city_crossing import MIN_CONFIDENCE  # noqa: E402
from scripts.crowd.crowd_tracks import load_crowd_tracks  # noqa: E402

KEY = re.compile(r"_s(\d{6})_e(\d{6})$")
PERSON = 0
LOCK = threading.Lock()


class NotShown(Exception):
    """The item cannot be shown from the current data set (the reason is listed, nothing is improvised)."""


# The file server did not answer for the box file: nothing is known about the item, so it is not listed in
# not_shown.csv and the next pass tries it again.
NOT_FETCHED = "not shown: track file failed"


def crossing_event(event: dict) -> CrossingEvent:
    """The saved crossing event, as scripts/law/rebuild_evidence.py reads it."""
    return CrossingEvent(
        person_id=int(event["person_id"]), start_frame=int(event["start_frame"]), end_frame=int(event["end_frame"]),
        transition_start_frame=int(event["transition_start_frame"]),
        transition_end_frame=int(event["transition_end_frame"]), valid=bool(event["valid"]),
        rejection_reason=RejectionReason(event["rejection_reason"]), features=CrossingFeatures(**event["features"]))


def joined(observations: list, fps: float) -> list:
    """Stage 1's track ids: crowd-city joins broken tracks of one person under a new id (as rebuild_evidence.py)."""
    from scripts.crossing.crowd_city_crossing import CrowdCityCrossingDetector

    detector = CrowdCityCrossingDetector()
    detector._joined([o for o in observations if o.confidence >= detector.min_confidence], fps)
    return detector.relabel(observations)


def window(event: CrossingEvent, fps: float, context_seconds: float) -> tuple[int, int]:
    """The evidence window of EvidenceBuilder.build (span "transition"), in segment frames."""
    context = max(0, int(round(context_seconds * max(float(fps), 1.0))))
    return (max(event.start_frame, event.transition_start_frame - context),
            min(event.end_frame, event.transition_end_frame + context))


def clip_range(event: CrossingEvent, rate: float) -> tuple[int, int]:
    """Segment frames of the clip, chosen as spike/review_clips.py chooses task A's, in frames of rate r."""
    start = max(0, event.start_frame - int(PAD_SECONDS * rate))
    end = event.end_frame + int(PAD_SECONDS * rate)
    if (end - start) / rate > MAX_SECONDS:  # keep the step onto the road in view
        start = max(start, event.transition_start_frame - int(MAX_SECONDS * rate / 2))
        end = start + int(MAX_SECONDS * rate)
    return start, end


def shifted(event: CrossingEvent, observations: list, first: int, last: int) -> tuple[CrossingEvent, list]:
    """Event and observations in the frame numbers of a cut that starts at segment frame `first`."""
    moved = replace(event, start_frame=event.start_frame - first, end_frame=event.end_frame - first,
                    transition_start_frame=event.transition_start_frame - first,
                    transition_end_frame=event.transition_end_frame - first)
    return moved, [replace(o, frame_index=o.frame_index - first) for o in observations
                   if first <= o.frame_index <= last]


def pictures(folder: Path) -> list[Path]:
    """Task A's eight pictures from an evidence folder (make_validation_sample.py's choice)."""
    frames = sorted(folder.glob("frame_*_context.jpg"))
    if not frames:
        return []
    middle = frames[len(frames) // 2].name.replace("_context", "_focus")
    trajectory = frames[-1].name.replace("_context", "_trajectory")
    return [folder / name for name in [f.name for f in frames] + [middle, trajectory] if (folder / name).is_file()]


def run_segment(row: dict) -> tuple[int, int]:
    match = KEY.search(row["video_key"])
    return int(match.group(1)), int(match.group(2))


def placement(row: dict, rate: float, first: int, last: int) -> tuple[int, int, int]:
    """(part start, shift, frames of the part) for the run's segment frames first..last (0-based): the part's
    frame-count is the run's frame-count - shift. Raises NotShown when they are not all in one current part."""
    if row.get("part_status") == "withdrawn":
        raise NotShown("segment withdrawn: its box file is gone from the data set")
    start, end = run_segment(row)
    spans = [tuple(span) for span in json.loads(row["current_spans"])]
    if (start, end) in spans:
        return start, 0, box_timing.frames_in(start, end, rate)
    segments = {row["video_id"]: spans}
    a = box_timing.part_of(row["video_id"], start, first + 1, rate, segments)
    b = box_timing.part_of(row["video_id"], start, last + 1, rate, segments)
    if a["status"] == "in_cut" or b["status"] == "in_cut" or a["part_start"] != b["part_start"]:
        raise NotShown("the track lies (partly) inside a cut: those frames are in no box file of the data set")
    part_end = next(e for s, e in spans if s == a["part_start"])
    return a["part_start"], first + 1 - a["frame_count"], box_timing.frames_in(a["part_start"], part_end, rate)


def observations_of(downloader, settings, row: dict, part_start: int, shift: int, folder: Path, fps: float,
                    event: CrossingEvent) -> list:
    """(observations, tolerance): the current box file's observations in the run's frame numbers, with stage 1's
    joined ids. The person's confident rows must span the saved event's frames, exactly or within one frame
    (box_timing.span_tolerance; its label is returned, "" when exact). The boxes stay on the frames the current
    file gives them."""
    try:
        track_file = downloader.download_track_file(
            row["video_id"], int(part_start), int(float(row["fps"])), settings["bbox_ftp_folder"],
            settings["bbox_ftp_aliases"], folder)
    except Exception as error:  # noqa: BLE001 - reported, the item is not shown
        raise NotShown(f"track file failed: {type(error).__name__}") from error
    if not track_file:
        raise NotShown(f"no box file for the part that starts at {part_start} s")
    limit = (int(row["output_frames"]) or None) if shift == 0 else None  # the run read its first output_frames
    raw = [replace(o, frame_index=o.frame_index + shift) for o in load_crowd_tracks(track_file, max_frames=limit)]
    observations = joined(raw, fps) if row.get("crossing_method", "crowd_city") == "crowd_city" else raw
    # the run's span counts only rows it judged (confidence at least the threshold, MIN_CONFIDENCE); a weaker last
    # or first row of the person is in the file but not in the run's span
    frames = [o.frame_index for o in observations if o.track_id == event.person_id and o.class_id == PERSON
              and o.confidence >= MIN_CONFIDENCE]
    tolerance = box_timing.span_tolerance((event.start_frame, event.end_frame),
                                          (min(frames), max(frames)) if frames else None)
    if tolerance is None:
        span = f"{min(frames)}-{max(frames)}" if frames else "none"
        raise NotShown(f"person {event.person_id} spans frames {span} in the current box file, not the run's "
                       f"{event.start_frame}-{event.end_frame}")
    return observations, tolerance


def draw(image, observations_by_frame: dict, frame: int, person: int):
    """The person's box of segment frame `frame` in red, as task A's clips."""
    height, width = image.shape[:2]
    for o in observations_by_frame.get(frame, []):
        if o.track_id == person and o.class_id == PERSON:
            cv2.rectangle(image, (int(o.box.x1 * width), int(o.box.y1 * height)),
                          (int(o.box.x2 * width), int(o.box.y2 * height)), RED, 3)
            return True
    return False


def timed_frames(url: str, headers: str, row: dict, rate: float, first: int, last: int, folder: Path):
    """Segment frames first..last (0-based) read by time, one at a time: (frame, image, time in the upload)."""
    start, _ = run_segment(row)
    frames = box_timing.RemoteBoxFrames(url, headers, start, rate, first + 1, last + 1, folder)
    try:
        for frame in range(first, last + 1):
            image = frames.frame(frame + 1)
            if image is None:
                return
            yield frame, image, frames.last_time
    finally:
        frames.close()


class Writer:
    """An mp4v file at rate r, opened at the first frame."""

    def __init__(self, path: Path, rate: float) -> None:
        self.path, self.rate, self.writer, self.count = path, rate, None, 0

    def write(self, image) -> None:
        if self.writer is None:
            height, width = image.shape[:2]
            self.writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), self.rate, (width, height))
        self.writer.write(image)
        self.count += 1

    def close(self) -> None:
        if self.writer is not None:
            self.writer.release()


def item_media(row, out, downloader, settings, secrets, builder) -> tuple[str, str, dict]:
    item = row["claim_id"]
    clip_path = out / "claims" / f"{item}.mp4"
    if (out / "stills" / f"{item}_0.jpg").is_file() and clip_path.is_file():
        return item, "exists", {}
    fps = float(row["fps"])  # the run's rate: the evidence window in frames, as task A's pictures
    event = crossing_event(json.loads(row["event"]))
    if row.get("part_status") == "withdrawn":  # known without reading anything
        return item, "not shown: segment withdrawn: its box file is gone from the data set", {}
    found = remote(row["video_id"], settings, secrets)
    if not found:
        return item, "no byte-range source", {}
    url, headers = found
    try:
        rate = box_timing.url_rate(url, headers)
        part_start, shift, part_frames = placement(row, rate, event.start_frame, event.end_frame)
        first, last = window(event, fps, builder.context_seconds)
        c0, c1 = clip_range(event, rate)
        low, high = shift, shift + part_frames - 1  # the part's frames in the run's numbering (0-based)
        c0, c1 = max(c0, low), min(c1, high)
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            observations, tolerance = observations_of(downloader, settings, row, part_start, shift, folder, fps,
                                                      event)
            if tolerance.startswith("shift"):  # the event follows the track as the current file places it
                delta = 1 if tolerance == "shift+1" else -1
                event = replace(event, start_frame=event.start_frame + delta, end_frame=event.end_frame + delta,
                                transition_start_frame=event.transition_start_frame + delta,
                                transition_end_frame=event.transition_end_frame + delta)
            c1 = min(c1, max(o.frame_index for o in observations))  # not past the box file's last row
            by_frame = {}
            for o in observations:
                by_frame.setdefault(o.frame_index, []).append(o)
            base = min(c0, first)
            cut, raw = Writer(folder / "cut.mp4", rate), Writer(folder / "raw.mp4", rate)
            times, drawn, frame = [], 0, base - 1
            for frame, image, t in timed_frames(url, headers, row, rate, base, max(c1, last), folder):
                times.append(t)
                cut.write(image)  # frame 0 of the cut is segment frame `base`
                if c0 <= frame <= c1:
                    picture = image.copy()
                    drawn += draw(picture, by_frame, frame, event.person_id)
                    raw.write(picture)
            cut.close()
            raw.close()
            if not times:
                return item, "no frames read", {}
            info = {"r": rate, "average_fps": fps, "part_start": part_start, "frame_shift": shift,
                    "span_tolerance": tolerance,
                    "clip_frames": [c0, c1], "evidence_frames": [first, last], "frames_read": [base, frame],
                    "first_time": times[0], "last_time": times[-1]}
            # stills: EvidenceBuilder on the cut, event and tracks shifted to its frame numbers
            moved, local = shifted(event, observations, base, frame)
            builder.build(cut.path, moved, local, folder / "evidence", fps)
            made = pictures(next((folder / "evidence" / "cut").glob("person_*"), folder))
            if not made:
                return item, "no pictures", info
            for k, source in enumerate(made):
                shutil.copyfile(source, out / "stills" / f"{item}_{k}.jpg")
            if not encode(raw.path, clip_path):  # the clip at r with the box drawn
                return item, "encode failed", info
    except NotShown as reason:
        return item, f"not shown: {reason}", {}
    except box_timing.TimingError as error:
        return item, f"timing failed: {error}", {}
    return item, f"ok, {len(made)} pictures, box on {drawn} of {raw.count} clip frames", info


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("items", type=Path, help="marking_clips_parts.csv from scripts/crowd/box_parts.py --annotate")
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--only", nargs="*", help="only these claim ids")
    arguments = parser.parse_args()
    if not shutil.which("ffmpeg"):
        raise SystemExit("ffmpeg is needed")
    provenance = box_timing.provenance("time", None)  # fails here, not per item, if the helper is missing
    config = ProjectConfig.load()
    settings = config.crowd_settings()
    builder = EvidenceBuilder(config.evidence_settings())
    secrets = ftp_credentials()
    downloader = CrowdVideoDownloader(
        base_url=settings["ftp_server"], username=secrets.username, password=secrets.password, token=secrets.token,
        aliases=settings["ftp_aliases"], timeout_seconds=int(settings["download_timeout_seconds"]),
        max_pages=int(settings["download_max_pages"]),
    )
    for kind in ("stills", "claims"):
        (arguments.output / kind).mkdir(parents=True, exist_ok=True)
    with arguments.items.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if arguments.only:
        rows = [r for r in rows if r["claim_id"] in set(arguments.only)]
    print(time.strftime("%F %T"), f"{len(rows)} items", flush=True)
    timing_path = arguments.output / "timing.json"
    timing = json.loads(timing_path.read_text()) if timing_path.is_file() else {"items": {}}
    timing.update({k: v for k, v in provenance.items() if k != "rate"})
    not_shown = {}
    with ThreadPoolExecutor(arguments.workers) as pool:
        jobs = pool.map(lambda r: item_media(r, arguments.output, downloader, settings, secrets, builder), rows)
        for n, (item, status, info) in enumerate(jobs, start=1):
            print(time.strftime("%F %T"), f"{n}/{len(rows)} {item}: {status}", flush=True)
            with LOCK:
                if info:
                    timing["items"][item] = info
                if status.startswith("not shown") and not status.startswith(NOT_FETCHED):
                    not_shown[item] = status[len("not shown: "):]
    timing_path.write_text(json.dumps(timing, indent=1), encoding="utf-8")
    with (arguments.output / "not_shown.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["claim_id", "reason"])
        writer.writerows(sorted(not_shown.items()))
    print("STILLS_DONE", flush=True)


if __name__ == "__main__":
    main()
