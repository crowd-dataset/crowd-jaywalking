"""Where a CROWD box row is in the video: the only module of this project that uses the CROWD timing helper.

A CROWD box file was made by YOLO on a clip that CROWD cut with MoviePy 1.0.3. The rows with frame-count k belong to
the k-th frame of that clip. The clip runs at r, the video stream's nominal rate (r_frame_rate in the header, never
OpenCV's average rate), and starts with the upload's first frame at or after the segment start when MoviePy seeks to
it, or with frame int(start x r), the frame at or before the start, when start x r is at most 100 frames (MoviePy then
reads from the upload's start and does not seek). Frame-count k is then about the frame at segment_start + (k - 1) / r.
Where frames are missing in a variable-rate upload, the clip fills the gap as ffmpeg's constant-rate conversion does
(the helper follows ffmpeg 7.1: the frame before the gap only in the first round(gap + e - 0.6) slots, none for a
one-frame gap, and the frame after it in the rest). The data set's maintainers state that the detection clips were
made with ffmpeg 7.0.2, whose rate conversion is the same code; this project has not checked that, so at a gap of a
variable-rate upload the pairing holds to within one frame. On synthetic uploads checked against MoviePy 1.0.3's own
clip (tests/test_box_timing.py) no frame is more than one frame off.

The functions that say this live in the CROWD repository (pedestrians-in-youtube, ``utils/core/video_timing.py``) and
are imported from a checkout of it, never copied here; the commit and blob tested with are TESTED_COMMIT and
TESTED_BLOB below:

  CROWD_TIMING_REPO   path of the checkout (default: the folder ``pedestrians-in-youtube`` next to this repository)

The commit of the checkout is read with git (``git rev-parse HEAD``, read-only) or, for a copy without .git (as on
the compute cluster), from a file ``COMMIT`` in its root; a helper file that differs from that commit is marked
``+modified``. Every output that depends on the timing records ``provenance()``, which also says whether the
loaded helper is the tested blob (``helper_tested``).

Two modes for everything that pairs boxes with frames:

  time   (default) frame-count k is the frame on screen at the time of the rule above (the helper's FrameReader,
         fed the rate r read from the header; never a silent fallback to the average rate)
  index  frame-count k is the k-th frame decoded from round(start x average rate) on: the pairing of the runs
         reported so far, kept to reproduce and compare them (each script keeps its own code for it)

Reading over HTTP (the CROWD file server): ``cut_piece`` copies a few seconds of the upload with their own
timestamps (ffmpeg with byte-range requests, ``-copyts``, no frame dropped or repeated, NUT container), and
``BoxFrames`` reads them through the helper's FrameReader(path, rate=r, offset=piece start); when MoviePy seeks to
the segment start, the helper's segment_lead is measured on a second short piece that holds the segment start and
passed to frame_at(..., start_lead=) of the piece with the frames. Only the helper's public interface is used.
"""

from __future__ import annotations

import functools
import hashlib
import importlib.util
import inspect
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

MODES = ("time", "index")
DEFAULT_MODE = "time"
REPO_ENV = "CROWD_TIMING_REPO"
HELPER_FILE = Path("utils") / "core" / "video_timing.py"
# The helper this module is tested with (tests/test_box_timing.py): pedestrians-in-youtube commit and git blob id of
# utils/core/video_timing.py. Another helper still runs, and its outputs say helper_tested: false.
TESTED_COMMIT = "696d5487ef5cdd01e9b6bcf9a3b1a4e376e5e20b"
TESTED_BLOB = "a20199b18a7c78429f5267548820c74b88a25666"
PIECE_LEAD_SECONDS = 1.0  # a piece starts this long before the first time asked for (gaps of a variable rate)


class TimingError(RuntimeError):
    """The timing helper, the rate r or a piece of video could not be had; nothing falls back silently."""


def check_mode(mode: str) -> str:
    if mode not in MODES:
        raise ValueError(f"box timing mode must be one of {MODES}, not {mode!r}")
    return mode


def helper_root() -> Path:
    root = os.environ.get(REPO_ENV)
    return Path(root).expanduser() if root else Path(__file__).resolve().parents[3] / "pedestrians-in-youtube"


@functools.lru_cache(maxsize=1)
def helper() -> Any:
    """The CROWD repo's ``video_timing`` module, loaded from its file (its package is not imported)."""
    path = helper_root() / HELPER_FILE
    if not path.is_file():
        raise TimingError(f"the CROWD timing helper is not at {path}: set {REPO_ENV} to a checkout of "
                          "pedestrians-in-youtube (crowd-dataset/crowd) that has utils/core/video_timing.py")
    spec = importlib.util.spec_from_file_location("crowd_video_timing", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@functools.lru_cache(maxsize=1)
def helper_commit() -> str:
    """Commit of the checkout the helper comes from, '+modified' if the helper file differs from it."""
    root = helper_root()
    if (root / ".git").exists():
        env = dict(os.environ, GIT_OPTIONAL_LOCKS="0")  # nothing is written in the checkout

        def git(*args: str) -> str:
            done = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, env=env)
            if done.returncode:
                raise TimingError(f"git {' '.join(args)} failed in {root}: {done.stderr.strip()}")
            return done.stdout.strip()

        commit = git("rev-parse", "HEAD")
        committed = git("rev-parse", f"HEAD:{HELPER_FILE.as_posix()}")
        current = git("hash-object", str(root / HELPER_FILE))
        return commit if committed == current else commit + "+modified"
    marker = root / "COMMIT"
    if marker.is_file():
        return marker.read_text(encoding="utf-8").strip()
    raise TimingError(f"cannot tell the commit of {root}: no .git and no COMMIT file")


@functools.lru_cache(maxsize=1)
def helper_blob() -> str:
    """git blob id of the helper file that is loaded (computed from its bytes, no git needed)."""
    data = (helper_root() / HELPER_FILE).read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def provenance(mode: str, rate: float | None = None) -> dict[str, Any]:
    """What a summary records: the mode, and in time mode r, the helper's commit and blob, and whether that blob is
    the one this module is tested with (TESTED_BLOB)."""
    check_mode(mode)
    if mode == "index":
        return {"mode": "index"}
    return {"mode": "time", "rate": rate, "helper_commit": helper_commit(), "helper_blob": helper_blob(),
            "helper_tested": helper_blob() == TESTED_BLOB,
            "helper": f"pedestrians-in-youtube/{HELPER_FILE.as_posix()}"}


def _ffprobe() -> str:
    return shutil.which("ffprobe") or "ffprobe"


def file_rate(path: str | Path) -> float:
    """r of a local video file, by the helper's clip_fps."""
    try:
        rate = float(helper().clip_fps(str(path)))
    except (OSError, ValueError) as error:
        raise TimingError(f"no frame rate r for {path}: {error}") from error
    if not rate > 0:
        raise TimingError(f"no frame rate r for {path}")
    return rate


def url_rate(url: str, headers: str | None) -> float:
    """r of a video on the file server: r_frame_rate from its header (ffprobe with the request headers), parsed with
    the helper's parse_rate. The headers are passed to ffprobe and never printed."""
    command = [_ffprobe(), "-v", "error"] + (["-headers", headers] if headers else []) + [
        "-rw_timeout", "60000000", "-select_streams", "v:0", "-show_entries", "stream=r_frame_rate",
        "-of", "default=nw=1:nk=1", url]
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=180)
    except subprocess.TimeoutExpired as error:
        raise TimingError("reading the video header timed out") from error
    lines = done.stdout.strip().splitlines()
    rate = helper().parse_rate(lines[0]) if done.returncode == 0 and lines else None
    if not rate:
        raise TimingError(f"no r_frame_rate in the video header (ffprobe exit {done.returncode})")
    return float(rate)


def rate_of(source: str | Path, headers: str | None = None) -> float:
    text = str(source)
    return url_rate(text, headers) if text.startswith(("http://", "https://")) else file_rate(source)


def box_time(segment_start: float, frame_count: float, rate: float) -> float:
    """Time in the upload of frame-count k of the segment's box file (the helper's detection_time)."""
    return float(helper().detection_time(segment_start, frame_count, rate))


def frames_in(segment_start: float, segment_end: float, rate: float) -> int:
    """Frames of the upload from the one a CROWD clip of [start, end) starts with to the last before the end (the
    helper's first_frame_at at both ends): the frames of a split part [start, end) of a longer file. For a clip that
    MoviePy did not seek to (start x r at most 100) this is one more than the rows of its box file; the extra last
    frame has no boxes."""
    first_frame_at = helper().first_frame_at
    return max(0, first_frame_at(segment_end, rate) - first_frame_at(segment_start, rate))


def stream_start(source: str | Path, headers: str | None = None) -> float:
    """start_time of the upload's video stream (s): ffmpeg's -ss, OpenCV's and MoviePy's times count from it."""
    command = [_ffprobe(), "-v", "error"] + (["-headers", headers] if headers else []) + [
        "-rw_timeout", "60000000", "-select_streams", "v:0", "-show_entries", "stream=start_time",
        "-of", "default=nw=1:nk=1", str(source)]
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=180)
    except subprocess.TimeoutExpired as error:
        raise TimingError("reading the video header timed out") from error
    lines = done.stdout.strip().splitlines()
    if done.returncode or not lines:
        raise TimingError(f"no start time in the video header (ffprobe exit {done.returncode})")
    try:
        return float(lines[0])
    except ValueError:
        return 0.0  # "N/A": no start time, times count from 0


def cut_piece(source: str | Path, headers: str | None, start: float, end: float, target: Path,
              origin: float = 0.0) -> float:
    """Copy the upload's frames from `start` to `end` (s) with their own timestamps into `target` (.nut); returns the
    piece's first timestamp in the upload's time (s from the stream's start, `origin` = stream_start of the upload).
    Re-encoded near-losslessly, no frame dropped, repeated or moved."""
    start = max(0.0, float(start))
    command = ["ffmpeg", "-nostdin", "-loglevel", "error", "-y"] + (["-headers", headers] if headers else []) + [
        "-rw_timeout", "60000000", "-ss", f"{start:.6f}", "-t", f"{max(float(end) - start, 0.05):.6f}",
        "-i", str(source), "-copyts", "-fps_mode", "passthrough", "-an", "-sn",
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "12", "-pix_fmt", "yuv420p", "-f", "nut", str(target)]
    try:
        done = subprocess.run(command, capture_output=True, timeout=900)
    except subprocess.TimeoutExpired as error:
        raise TimingError("cutting a piece of the video timed out") from error
    if done.returncode or not target.is_file() or target.stat().st_size == 0:
        raise TimingError(f"cutting a piece of the video failed (ffmpeg exit {done.returncode})")  # no stderr: headers
    probe = subprocess.run([_ffprobe(), "-v", "error", "-select_streams", "v:0", "-show_entries",
                            "stream=start_time", "-of", "default=nw=1:nk=1", str(target)],
                           capture_output=True, text=True)
    try:
        return float(probe.stdout.strip().splitlines()[0]) - float(origin)
    except (ValueError, IndexError) as error:
        raise TimingError(f"no start time in the piece {target}") from error


def _reader_class() -> type:
    """The helper's FrameReader, after checking that it has the public interface this module uses."""
    module = helper()
    base = module.FrameReader
    init = inspect.signature(base.__init__).parameters
    frame_at = inspect.signature(base.frame_at).parameters
    if ("rate" not in init or "offset" not in init or "start_lead" not in frame_at
            or not hasattr(base, "segment_lead") or not hasattr(module, "moviepy_seeks")):
        raise TimingError(f"the CROWD timing helper in {helper_root()} is too old: FrameReader(path, rate=, offset=), "
                          "FrameReader.segment_lead, frame_at(..., start_lead=) and moviepy_seeks are needed "
                          "(pedestrians-in-youtube commit 696d5487 or later)")
    return base


class BoxFrames:
    """Frame-count k of the box file of one segment, read by time (time mode) from a local video file that holds
    the upload, or a piece of it with `offset` = the piece's first timestamp in the upload.

        frames = BoxFrames(path, segment_start, rate)          # the whole upload
        image = frames.frame(k)                                  # BGR, None past the end
        frames.close()

    A piece that starts after the segment start needs `start_lead` from ``segment_lead()`` of a file that holds
    it (only when MoviePy seeks to the segment start; otherwise the clip is counted from the upload's start). Both
    are the helper's public interface (FrameReader.segment_lead, frame_at(..., start_lead=)).
    """

    def __init__(self, path: str | Path, segment_start: float, rate: float, offset: float = 0.0,
                 start_lead: float | None = None) -> None:
        if not rate or rate <= 0:
            raise TimingError("BoxFrames needs the rate r")
        self.segment_start = float(segment_start)
        self.rate = float(rate)
        self.offset = float(offset)
        self.start_lead = None if start_lead is None else float(start_lead)
        self.reader = _reader_class()(path, rate=self.rate, offset=self.offset)
        self.last_time: float | None = None  # time in the upload of the frame returned last

    def segment_lead(self) -> float | None:
        """The helper's segment_lead of the segment start, measured in this file (which must hold the start)."""
        return self.reader.segment_lead(self.segment_start - self.offset)

    def frame(self, frame_count: int):
        t = box_time(self.segment_start, frame_count, self.rate) - self.offset
        image = self.reader.frame_at(t, segment_start=self.segment_start - self.offset, start_lead=self.start_lead)
        self.last_time = None if self.reader.last_time is None else self.reader.last_time + self.offset
        return image

    def close(self) -> None:
        self.reader.close()


class RemoteBoxFrames(BoxFrames):
    """Frame-counts `first`..`last` of a segment's box file from a video read by byte ranges (or a local file): a
    short piece around the frames is copied into `folder`, and, when MoviePy seeks to the segment start, a second one
    at the segment start, where the helper's segment_lead is measured."""

    def __init__(self, source: str | Path, headers: str | None, segment_start: float, rate: float,
                 first: int, last: int, folder: Path) -> None:
        segment_start = float(segment_start)
        Path(folder).mkdir(parents=True, exist_ok=True)
        origin = stream_start(source, headers)
        lead = None
        if helper().moviepy_seeks(segment_start, rate):
            start_piece = Path(folder) / "segment_start.nut"
            offset = cut_piece(source, headers, segment_start - PIECE_LEAD_SECONDS,
                               segment_start + PIECE_LEAD_SECONDS, start_piece, origin)
            probe = BoxFrames(start_piece, segment_start, rate, offset=offset)
            try:
                lead = probe.segment_lead()
            finally:
                probe.close()
        piece = Path(folder) / "frames.nut"
        begin = box_time(segment_start, first, rate) - PIECE_LEAD_SECONDS
        end = box_time(segment_start, last, rate) + PIECE_LEAD_SECONDS
        offset = cut_piece(source, headers, begin, end, piece, origin)
        super().__init__(piece, segment_start, rate, offset=offset, start_lead=lead)


# Box files split by the CROWD repo's cuts (2026-12-08 and 2026-12-09): a part that starts where the old file
# started keeps its name and frame-counts; a part that starts later counts from 1 again; rows inside a cut are in no
# file; unique-id is never renumbered. A record of this project (video, segment start at run time, frame-count of
# the unsplit file) is found in the current part through the current mapping and the helper's first_frame_at.

def mapping_segments(mapping: str | Path) -> dict[str, list[tuple[int, int]]]:
    """{video id: sorted [(start, end)]} of a CROWD mapping file (every row, every vehicle type)."""
    from scripts.crowd.crowd_source import load_crowd_mapping

    segments: dict[str, list[tuple[int, int]]] = {}
    for segment in load_crowd_mapping(Path(mapping)):
        segments.setdefault(segment.video_id, []).append((int(segment.start_second), int(segment.end_second)))
    return {video: sorted(set(spans)) for video, spans in segments.items()}


def part_of(video_id: str, run_start: float, frame_count: int, rate: float,
            segments: dict[str, list[tuple[int, int]]]) -> dict[str, Any]:
    """Where frame-count `frame_count` of the box file of the segment that started at `run_start` is now.

    The row is upload frame F = first_frame_at(run_start, r) + k - 1; a current segment [s, e) holds it when
    first_frame_at(s, r) <= F < first_frame_at(e, r) (the helper's first_frame_at, as for the cut itself). Returns
    {"status", "part_start", "frame_count", "time"}: status "same" (the part starts where the old file started: same
    name and frame-count), "later_part" (another part file; k_part = F - first_frame_at(s, r) + 1, which is
    k - (first_frame_at(s, r) - first_frame_at(run_start, r))), or "in_cut" (no current segment holds it: not in the
    data set, nothing is guessed; part_start and frame_count None).
    """
    first_frame_at = helper().first_frame_at
    upload_frame = first_frame_at(run_start, rate) + int(frame_count) - 1
    t = box_time(run_start, frame_count, rate)
    for start, end in segments.get(video_id, []):
        first = first_frame_at(start, rate)
        if first <= upload_frame < first_frame_at(end, rate):
            return {"status": "same" if float(start) == float(run_start) else "later_part", "part_start": start,
                    "frame_count": upload_frame - first + 1, "time": t}
    return {"status": "in_cut", "part_start": None, "frame_count": None, "time": t}


def part_file_name(video_id: str, part_start: int, name_fps: int) -> str:
    """CROWD's box file name of a part: {video}_{start}_{fps}.csv (fps as in the old file's name)."""
    return f"{video_id}_{int(part_start)}_{int(name_fps)}.csv"


# The run's span of a person against the span the current box file gives (both first..last segment frame, 0-based,
# confident rows only). One frame either way is accepted (decision of the CROWD data set, 2026-12-09): the
# end alone one frame off, or the whole track shifted by one frame. The label is recorded per item.
SPAN_TOLERANCES = {(0, 0): "", (0, 1): "end+1", (0, -1): "end-1", (1, 1): "shift+1", (-1, -1): "shift-1"}


def span_tolerance(run_span: tuple[int, int], file_span: tuple[int, int] | None) -> str | None:
    """"" when the spans are equal, the tolerance's label when they differ within it, None otherwise."""
    if not file_span:
        return None
    return SPAN_TOLERANCES.get((file_span[0] - run_span[0], file_span[1] - run_span[1]))
