"""Frames and clips of the hand check's street-audit windows for the comparison of audit settings (CPU, file server).

For each window of the hand check's audit list (window_id, clip_id, video_id, start_second), frames are cut from the
CROWD upload exactly as spike/audit_frames.py cuts the audit's (ffmpeg seek over HTTP by byte ranges, longer side at
most 1280 px), at the times every setting needs, and the window's 10 seconds are cut once as a clip for the models
that take video. Times are seconds from the window's start s; the window's centre is s + 5:

  len10    s + 2, 4, 6, 8, 10         the audit's own five frames (frame_002 ... frame_010)
  len5     s + 3.5, 4.5, 5.5, 6.5, 7.5   five frames over 5 s around the same centre
  len20    s - 1, 3, 7, 11, 15        five frames over 20 s around the same centre
  frames10 s + 1, 2, ..., 10          ten frames over the 10 s

The rule s + 5 - L/2 + L k / 5 (k = 1..5) gives the audit's own times for L = 10. A time before the video's start is
not cut and the window has no frames for that setting (listed in media_status.csv). Output:
<out>/frames/<window_id>/t_<ms>.jpg (time in ms from s, may be negative), <out>/video/<window_id>.mp4,
<out>/media_status.csv. Existing files are skipped, so a second run retries only what failed. --workers videos are
read at once (the file server takes at most 8 readers in all).

    python spike/label_tuning_audit_media.py audit_sample.csv <out> --workers 3
"""

from __future__ import annotations

import argparse
import csv
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from audit_frames import cut, remote  # noqa: E402
from review_clips import SCALE, ffmpeg  # noqa: E402

SETTINGS = {
    "len10": (10.0, 5),
    "len5": (5.0, 5),
    "len20": (20.0, 5),
    "frames10": (10.0, 10),
}
CENTRE = 5.0
VIDEO_GLOB = "/media/salam/crowd-tue-*/pedestrians-in-youtube/videos"


def disk_source(video_id: str, host: str, address: str) -> tuple[str, None] | None:
    """The upload on the disk the file server serves it from, read by ffmpeg over sftp (byte ranges, read only;
    an ssh agent must hold the host's key), or None. Used first, because the file server answered HTTP 524 and
    timed out on 2026-12-22."""
    import subprocess

    if not host or any(c in video_id for c in "/\\ *?'\""):
        return None
    try:
        done = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", host,
                               f"ls {VIDEO_GLOB}/{video_id}.mp4"], capture_output=True, text=True, timeout=60)
    except subprocess.TimeoutExpired:
        return None
    paths = [line for line in done.stdout.splitlines() if line.endswith(".mp4")]
    return (f"sftp://{address}{paths[0]}", None) if paths else None


def times(setting: str) -> list[float]:
    """Seconds from the window's start of the frames of a setting."""
    length, n = SETTINGS[setting]
    if n == 5:
        return [round(CENTRE - length / 2 + length * k / n, 3) for k in range(1, n + 1)]
    return [round(length * k / n, 3) for k in range(1, n + 1)]


def frame_name(t: float) -> str:
    return f"t_{int(round(t * 1000)):+06d}.jpg"


def frame_paths(out: Path, window_id: str, setting: str) -> list[Path]:
    return [out / "frames" / window_id / frame_name(t) for t in times(setting)]


def all_times() -> list[float]:
    return sorted({t for s in SETTINGS for t in times(s)})


def window_media(row: dict, out: Path, settings: dict, secrets, host: str = "", address: str = "") -> dict:
    status = {"window_id": row["window_id"], "frames_cut": 0, "frames_failed": 0, "before_start": 0, "video": ""}
    start = float(row["start_second"])
    wanted = [(t, out / "frames" / row["window_id"] / frame_name(t)) for t in all_times()]
    video = out / "video" / f"{row['window_id']}.mp4"
    todo = [(t, p) for t, p in wanted if not p.is_file() and start + t >= 0]
    status["before_start"] = sum(start + t < 0 for t, _ in wanted)
    if not todo and video.is_file():
        status["video"] = "exists"
        return status
    found = disk_source(row["video_id"], host, address) or remote(row["video_id"], settings, secrets)
    if not found:
        status["video"] = "no byte-range source"
        return status
    url, headers = found
    for t, path in todo:
        if cut(url, start + t, path, headers):
            status["frames_cut"] += 1
        else:
            status["frames_failed"] += 1
    if not video.is_file():
        part = video.with_suffix(".part.mp4")
        source = ["-headers", headers, "-rw_timeout", "60000000"] if headers else []
        ok = ffmpeg([*source, "-ss", f"{start:.3f}", "-i", url, "-t", "10",
                     "-vf", SCALE, "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
                     "-movflags", "+faststart", "-an", str(part)])
        if ok and part.is_file():
            part.rename(video)
            status["video"] = "cut"
        else:
            part.unlink(missing_ok=True)
            status["video"] = "failed"
    else:
        status["video"] = "exists"
    return status


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("windows", type=Path, help="the hand check's audit/sample.csv")
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--video-host", default="", help="ssh host whose disk holds the uploads (read first)")
    parser.add_argument("--video-address", default="", help="user@address of that host for sftp")
    args = parser.parse_args()
    from scripts.core.config import ProjectConfig
    from scripts.crowd.crowd_source import ftp_credentials

    settings = ProjectConfig.load().crowd_settings()
    secrets = ftp_credentials()
    (args.output / "video").mkdir(parents=True, exist_ok=True)
    with args.windows.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    print(f"{len(rows)} windows", flush=True)
    results = []
    with ThreadPoolExecutor(args.workers) as pool:
        def one(r):
            return window_media(r, args.output, settings, secrets, args.video_host, args.video_address)
        for n, status in enumerate(pool.map(one, rows), 1):
            results.append(status)
            if n % 25 == 0:
                print(f"{n} of {len(rows)} windows", flush=True)
    with (args.output / "media_status.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    complete = sum(all(p.is_file() for s in SETTINGS for p in frame_paths(args.output, r["window_id"], s))
                   for r in rows)
    print(f"windows with every setting's frames: {complete} of {len(rows)}; videos: "
          f"{sum((args.output / 'video' / (r['window_id'] + '.mp4')).is_file() for r in rows)}", flush=True)
    print("MEDIA_DONE", flush=True)


if __name__ == "__main__":
    main()
