"""Cut the five frames of each audit window (scripts/crowd/sample_audit_windows.py) from the CROWD videos.

Each frame is read from the file server by byte ranges (ffmpeg seeks in the video over HTTP), so only a few
MB per window travel; a video that cannot be read that way is downloaded once instead. Frames are written at 2,
4, 6, 8 and 10 s into the window (as
frame_002.jpg ... frame_010.jpg, longer side at most 1280 px, like vlm-street-audit's snippets), and a downloaded
video is deleted. A window whose five frames exist is skipped, so a restarted job goes on where it stopped. Videos are
handled by --workers processes at once; --shard/--shards split the videos between several jobs, and each
shard marks its end with frames_done_<shard>_of_<shards> next to the frames folder.

    python spike/audit_frames.py <work>/audit/audit_windows.csv <work>/audit/frames --downloads <work>/audit/dl
"""

import argparse
import base64
import csv
import shutil
import subprocess
import sys
import zlib
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import quote, urljoin

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.core.config import ProjectConfig  # noqa: E402
from scripts.crowd.crowd_source import CrowdVideoDownloader, ftp_credentials  # noqa: E402

OFFSETS = (2, 4, 6, 8, 10)
ALIASES = ["tue4", "tue5", "tue3", "tue2", "tuecoco"]


def frame_paths(frames: Path, clip_id: str) -> list[Path]:
    return [frames / clip_id / f"frame_{o:03d}.jpg" for o in OFFSETS]


def cut(source: str, second: float, target: Path, headers: str | None = None) -> bool:
    """One frame at `second` of a local file or, with `headers`, of the file server's URL (read by byte ranges)."""
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".part.jpg")
    command = ["ffmpeg", "-loglevel", "error", "-y"]
    if headers:
        command += ["-headers", headers, "-rw_timeout", "60000000"]
    command += ["-ss", f"{second:.3f}", "-i", source, "-frames:v", "1",
                "-vf", "scale='if(gt(iw,ih),min(1280,iw),-2)':'if(gt(iw,ih),-2,min(1280,ih))'", "-q:v", "2",
                str(temporary)]
    try:
        ok = subprocess.run(command, capture_output=True, timeout=300).returncode == 0 and temporary.is_file()
    except subprocess.TimeoutExpired:  # a stalled read fails this frame only; its message would show the auth header
        temporary.unlink(missing_ok=True)
        return False
    if ok:
        temporary.rename(target)
    return ok


def remote(video_id: str, settings: dict, secrets) -> tuple[str, str] | None:
    """The video's URL on the first alias that serves byte ranges, and the auth header for ffmpeg."""
    session = requests.Session()
    if secrets.username and secrets.password:
        session.auth = (secrets.username, secrets.password)
    name = quote(f"{video_id}.mp4", safe="._-")
    for alias in ALIASES:
        url = urljoin(settings["ftp_server"], f"v/{alias}/files/{name}")
        try:
            response = session.get(url, headers={"Range": "bytes=0-0"}, stream=True, timeout=60)
        except requests.RequestException:
            continue
        response.close()
        if response.status_code == 206:
            token = base64.b64encode(f"{secrets.username}:{secrets.password}".encode()).decode()
            return url, f"Authorization: Basic {token}\r\n"
    return None


def one_video(video_id: str, windows: list[dict], frames: Path, downloads: Path) -> tuple[str, int, str]:
    settings = ProjectConfig.load().crowd_settings()
    secrets = ftp_credentials()

    def all_windows(source: str, headers: str | None) -> int:
        done = 0
        for window in windows:
            start = int(window["start_second"])
            paths = frame_paths(frames, window["clip_id"])
            if all(p.is_file() or cut(source, start + o, p, headers) for o, p in zip(OFFSETS, paths)):
                done += 1
        return done

    # Read only the needed frames over HTTP; download the whole video only if that fails.
    found = remote(video_id, settings, secrets) if secrets.username and secrets.password else None
    if found and all_windows(*found) == len(windows):
        return video_id, len(windows), ""
    downloader = CrowdVideoDownloader(
        base_url=settings["ftp_server"], username=secrets.username, password=secrets.password, token=secrets.token,
        aliases=ALIASES, timeout_seconds=int(settings["download_timeout_seconds"]),
        max_pages=int(settings["download_max_pages"]),
    )
    folder = downloads / video_id
    try:
        video = downloader.download(video_id, folder).path
    except Exception as error:  # noqa: BLE001 - reported per video, the others go on
        shutil.rmtree(folder, ignore_errors=True)
        return video_id, 0, f"download: {type(error).__name__}: {error}"
    done = all_windows(str(video), None)
    shutil.rmtree(folder, ignore_errors=True)
    return video_id, done, "" if done == len(windows) else f"frames: {len(windows) - done} windows failed"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("windows", type=Path)
    parser.add_argument("frames", type=Path)
    parser.add_argument("--downloads", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--shard", type=int, default=0, help="this job's share of the videos (0-based)")
    parser.add_argument("--shards", type=int, default=1, help="jobs sharing the videos")
    arguments = parser.parse_args()

    by_video = defaultdict(list)
    with arguments.windows.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if zlib.crc32(row["video_id"].encode()) % arguments.shards != arguments.shard:
                continue
            if not all(p.is_file() for p in frame_paths(arguments.frames, row["clip_id"])):
                by_video[row["video_id"]].append(row)
    print(f"{sum(map(len, by_video.values()))} windows left in {len(by_video)} videos", flush=True)
    errors = arguments.frames.parent / "frame_errors.csv"
    with ProcessPoolExecutor(arguments.workers) as pool, errors.open("a", encoding="utf-8", newline="") as log:
        writer = csv.writer(log)
        jobs = [pool.submit(one_video, v, w, arguments.frames, arguments.downloads) for v, w in by_video.items()]
        for n, job in enumerate(as_completed(jobs), start=1):
            video_id, done, error = job.result()
            if error:
                writer.writerow([video_id, done, error])
                log.flush()
            if n % 50 == 0:
                print(f"{n} of {len(jobs)} videos", flush=True)
    # The marker carries the window list's suffix (audit_windows_<run>.csv -> frames_done_<run>_...).
    run = arguments.windows.stem.removeprefix("audit_windows")
    (arguments.frames.parent / f"frames_done{run}_{arguments.shard}_of_{arguments.shards}").touch()
    print("FRAMES_DONE", flush=True)


if __name__ == "__main__":
    main()
