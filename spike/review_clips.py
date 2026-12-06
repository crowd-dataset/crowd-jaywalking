"""Cut the short videos of the jaywalking hand checks (scripts/review/review_server.py) from the CROWD videos.

claims  one clip per unmarked-crossing claim of the validation sample: from 2 s before the person's track starts to
        2 s after it ends (at most 14 s, centred on the step onto the road when the track is longer), the person's
        box drawn in red from the CROWD track file of the segment, as in the evidence frames.
audit   one clip per street-audit window: the 10 seconds the five audit frames come from, no drawing.

Each video is read from the file server by byte ranges (ffmpeg seeks over HTTP, spike/audit_frames.py's remote()),
with --workers readers at once (the file server takes at most 8 in all: CROWD notes, rule of 2026-12-03). Clips are
H.264, longer side at most 1280 px, no sound, faststart. A clip that exists is skipped, so a restarted job goes on.
With --wait-for, the job first waits until all those marker files exist (the Gemma audit's frame jobs end), so the
two never read the file server at the same time.

    python spike/review_clips.py claims_clips.csv audit_clips.csv <out> --wait-for <work>/audit/frames_done_gemma_*
"""

import argparse
import csv
import glob
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from audit_frames import remote  # noqa: E402
from scripts.core.config import ProjectConfig  # noqa: E402
from scripts.crowd.crowd_source import CrowdVideoDownloader, ftp_credentials  # noqa: E402

PAD_SECONDS = 2.0
MAX_SECONDS = 14.0
RED = (40, 40, 230)
SCALE = "scale='if(gt(iw,ih),min(1280,iw),-2)':'if(gt(iw,ih),-2,min(1280,ih))'"


def ffmpeg(args, timeout=600):
    """Run ffmpeg quietly; False on an error or a stalled read (its message would show the auth header)."""
    try:
        return subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *args], check=False, capture_output=True,
                              timeout=timeout).returncode == 0
    except subprocess.TimeoutExpired:
        return False


def source_args(url, headers, start, seconds):
    return ["-headers", headers, "-rw_timeout", "60000000", "-ss", f"{start:.3f}", "-i", url, "-t", f"{seconds:.3f}"]


def encode(raw, target):
    part = target.with_suffix(".part.mp4")
    ok = ffmpeg(["-i", str(raw), "-vf", SCALE, "-c:v", "libx264", "-preset", "veryfast", "-crf", "26",
                 "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", str(part)])
    if ok and part.is_file():
        part.rename(target)
        return True
    part.unlink(missing_ok=True)
    return False


def boxes_of(downloader, settings, row, folder):
    """{frame-count: (x, y, w, h) as fractions} of the person, from the CROWD track file; {} if not found."""
    try:
        path = downloader.download_track_file(row["video_id"], int(row["segment_start"]), int(float(row["fps"])),
                                              settings["bbox_ftp_folder"], settings["bbox_ftp_aliases"], folder)
    except Exception:  # noqa: BLE001 - the clip is still made, without the box
        return {}
    boxes = {}
    if path:
        with open(path, encoding="utf-8", newline="") as handle:
            for item in csv.DictReader(handle):
                if item["yolo-id"] == "0" and str(int(float(item["unique-id"]))) == row["person_id"]:
                    boxes[int(item["frame-count"])] = tuple(float(item[k]) for k in
                                                            ("x-center", "y-center", "width", "height"))
    return boxes


def claim_clip(row, out, downloader, settings, secrets):
    target = out / "claims" / f"{row['claim_id']}.mp4"
    if target.is_file():
        return row["claim_id"], "exists"
    fps = float(row["fps"])
    first, last = int(row["track_start_frame"]), int(row["track_end_frame"])
    step_on = int(row["transition_start_frame"])
    start = max(0, first - int(PAD_SECONDS * fps))
    end = last + int(PAD_SECONDS * fps)
    if (end - start) / fps > MAX_SECONDS:  # keep the step onto the road in view
        start = max(start, step_on - int(MAX_SECONDS * fps / 2))
        end = start + int(MAX_SECONDS * fps)
    found = remote(row["video_id"], settings, secrets)
    if not found:
        return row["claim_id"], "no byte-range source"
    url, headers = found
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        boxes = boxes_of(downloader, settings, row, folder)
        cut = folder / "cut.mp4"
        # segment frame f (0-based, as the pipeline counts) is at segment_start + f / fps in the source video
        if not ffmpeg([*source_args(url, headers, int(row["segment_start"]) + start / fps, (end - start) / fps),
                       "-an", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "16", str(cut)]):
            return row["claim_id"], "cut failed"
        capture = cv2.VideoCapture(str(cut))
        width, height = int(capture.get(3)), int(capture.get(4))
        raw = folder / "raw.mp4"
        writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        frame, drawn = start, 0
        while True:
            ok, image = capture.read()
            if not ok:
                break
            box = boxes.get(frame + 1)  # CROWD's frame-count is 1-based
            if box:
                x, y, w, h = box
                cv2.rectangle(image, (int((x - w / 2) * width), int((y - h / 2) * height)),
                              (int((x + w / 2) * width), int((y + h / 2) * height)), RED, 3)
                drawn += 1
            writer.write(image)
            frame += 1
        writer.release()
        capture.release()
        if not encode(raw, target):
            return row["claim_id"], "encode failed"
    return row["claim_id"], f"ok, box on {drawn} of {frame - start} frames"


def audit_clip(row, out, settings, secrets):
    target = out / "audit" / f"{row['window_id']}.mp4"
    if target.is_file():
        return row["window_id"], "exists"
    found = remote(row["video_id"], settings, secrets)
    if not found:
        return row["window_id"], "no byte-range source"
    url, headers = found
    with tempfile.TemporaryDirectory() as folder:
        raw = Path(folder) / "raw.mp4"
        if not ffmpeg([*source_args(url, headers, int(row["start_second"]), float(row["seconds"])),
                       "-an", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "16", str(raw)]):
            return row["window_id"], "cut failed"
        if not encode(raw, target):
            return row["window_id"], "encode failed"
    return row["window_id"], "ok"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("claims", type=Path)
    parser.add_argument("audit", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--wait-for", default="", help="glob of marker files to wait for")
    parser.add_argument("--wait-count", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0, help="only this many of each kind (a test)")
    arguments = parser.parse_args()
    if not shutil.which("ffmpeg"):
        raise SystemExit("ffmpeg is needed")
    while arguments.wait_for and len(glob.glob(arguments.wait_for)) < arguments.wait_count:
        print(time.strftime("%F %T"), f"waiting: {len(glob.glob(arguments.wait_for))} of {arguments.wait_count} "
              "markers", flush=True)
        time.sleep(600)
    settings = ProjectConfig.load().crowd_settings()
    secrets = ftp_credentials()
    downloader = CrowdVideoDownloader(
        base_url=settings["ftp_server"], username=secrets.username, password=secrets.password, token=secrets.token,
        aliases=settings["ftp_aliases"], timeout_seconds=int(settings["download_timeout_seconds"]),
        max_pages=int(settings["download_max_pages"]),
    )
    for kind in ("claims", "audit"):
        (arguments.output / kind).mkdir(parents=True, exist_ok=True)
    with arguments.claims.open(encoding="utf-8", newline="") as handle:
        claims = list(csv.DictReader(handle))
    with arguments.audit.open(encoding="utf-8", newline="") as handle:
        windows = list(csv.DictReader(handle))
    if arguments.limit:
        claims, windows = claims[:arguments.limit], windows[:arguments.limit]
    print(time.strftime("%F %T"), f"{len(claims)} claims, {len(windows)} windows", flush=True)
    jobs = [(claim_clip, (r, arguments.output, downloader, settings, secrets)) for r in claims]
    jobs += [(audit_clip, (r, arguments.output, settings, secrets)) for r in windows]
    with ThreadPoolExecutor(arguments.workers) as pool:
        for n, (item, status) in enumerate(pool.map(lambda job: job[0](*job[1]), jobs), start=1):
            print(time.strftime("%F %T"), f"{n}/{len(jobs)} {item}: {status}", flush=True)
    print("CLIPS_DONE", flush=True)


if __name__ == "__main__":
    main()
