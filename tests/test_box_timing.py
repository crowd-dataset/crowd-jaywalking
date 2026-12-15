"""Tests of the box timing (scripts/core/box_timing.py) on synthetic uploads whose pictures code their frame number.

Run with MoviePy 1.0.3, the version CROWD writes its detection clips with, and a checkout of the CROWD repository
(pedestrians-in-youtube) next to this one or at CROWD_TIMING_REPO:

    uv run --with moviepy==1.0.3 --with imageio-ffmpeg==0.6.0 --with pytest \
        python -m pytest tests/test_box_timing.py -s -rxX

(imageio-ffmpeg 0.6.0 is the version in the CROWD repo's lock file, so MoviePy runs the same ffmpeg build.)

Truth: the clip MoviePy 1.0.3 writes for (start, end) with CROWD's calls (VideoFileClip(...).subclip(start,
min(end, max(duration - 1, start + 1))).write_videofile(..., codec="libx264", audio_codec="aac")), read frame by
frame: its frame f is what CROWD's detector saw as frame-count f + 1. helper_script.trim_video itself is not called,
because importing the CROWD repo's helper_script loads its downloader and detector modules.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import math
import os
import subprocess
import sys
import threading
from fractions import Fraction
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
moviepy = pytest.importorskip("moviepy")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "spike"))

from scripts.core import box_timing  # noqa: E402

try:
    box_timing.helper()
except box_timing.TimingError as missing:  # pragma: no cover - only without the CROWD checkout
    pytest.skip(str(missing), allow_module_level=True)
if moviepy.__version__ != "1.0.3":  # pragma: no cover
    pytest.skip("the truth is MoviePy 1.0.3's clip", allow_module_level=True)

W, H, BITS = 320, 160, 14  # rows 0-95: the frame number in 14 blocks; rows 96-159: a square at a coded x
UPLOADS = {  # name: (rate given to ffmpeg, frames, frame filter)
    "c25": ("25", 750, None),
    "c2997": ("30000/1001", 900, None),
    "c60": ("60", 1800, None),
    "vfr": ("30", 900, "not(eq(mod(n\\,7)\\,3))"),  # every 7th slot missing: r 30, average 25.7
    "odd": ("29807/1000", 900, None),
}
STARTS = (0, 1, 2, 3, 4, 7, 17)
SECONDS = 6
TEST_HEADER = ("X-Test-Key", "test-value-not-a-secret")


def ordinal(name: str, code: int) -> int:
    """Position of the frame with this number among the upload's frames (the variable-rate one lacks slots 3 mod 7),
    so that offsets are counted in frames of the upload."""
    return code - (code + 3) // 7 if name == "vfr" else code


def mark_x(n: int) -> int:
    return 8 + (n * 37) % 288


def picture(n: int) -> np.ndarray:
    image = np.zeros((H, W, 3), np.uint8)
    for bit in range(BITS):
        if (n >> bit) & 1:
            image[:96, bit * (W // BITS):(bit + 1) * (W // BITS)] = 255
    image[120:136, mark_x(n):mark_x(n) + 16] = 255
    return image


def decode(image: np.ndarray) -> int:
    if image.shape[:2] != (H, W):
        image = cv2.resize(image, (W, H))
    gray = image.mean(axis=2)
    return sum(1 << b for b in range(BITS) if gray[24:72, b * (W // BITS) + 4:(b + 1) * (W // BITS) - 4].mean() > 128)


def mark_left(image: np.ndarray) -> int:
    band = image[122:134].min(axis=2).mean(axis=0)  # white only: every channel high
    columns = np.flatnonzero(band > 160)
    return int(columns[0]) if len(columns) else -1


def read_all(path: Path) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, image = capture.read()
        if not ok:
            break
        frames.append(image)
    capture.release()
    return frames


@pytest.fixture(scope="module")
def uploads(tmp_path_factory) -> dict[str, tuple[Path, float]]:
    folder = tmp_path_factory.mktemp("uploads")
    made = {}
    for name, (rate, count, keep) in UPLOADS.items():
        path = folder / f"{name}.mp4"
        command = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                   "-r", rate, "-i", "-"]
        if keep:
            command += ["-vf", f"select='{keep}'", "-fps_mode", "passthrough"]
        command += ["-c:v", "libx264", "-crf", "12", "-g", "60", "-pix_fmt", "yuv420p", str(path)]
        process = subprocess.Popen(command, stdin=subprocess.PIPE)
        for n in range(count):
            process.stdin.write(picture(n).tobytes())
        process.stdin.close()
        assert process.wait() == 0
        made[name] = (path, float(Fraction(rate)))
    return made


TRUTH: dict = {}


def truth(path: Path, start: float, end: float, folder: Path) -> list[int]:
    """Frame numbers of the clip MoviePy 1.0.3 writes for (start, end), CROWD's way."""
    key = (str(path), start, end)
    if key not in TRUTH:
        from moviepy.video.io.VideoFileClip import VideoFileClip

        out = folder / f"truth_{path.stem}_{start}_{end}.mp4"
        clip = VideoFileClip(str(path))
        clip = clip.subclip(start, min(end, max(clip.duration - 1, start + 1)))
        clip.write_videofile(str(out), codec="libx264", audio_codec="aac", logger=None)
        clip.close()
        TRUTH[key] = [decode(image) for image in read_all(out)]
    return TRUTH[key]


# One-frame differences that are accepted (the tolerance is one frame; no test may differ by more): (test, upload,
# start) -> reason. Filled from measurement; each is a strict expected failure, so it turns red when it goes away.
ONE_FRAME: dict[tuple[str, str, int], str] = {}


def cases(test: str = ""):
    return [pytest.param(name, start, marks=pytest.mark.xfail(strict=True, reason=ONE_FRAME[(test, name, start)]))
            if (test, name, start) in ONE_FRAME else (name, start)
            for name in UPLOADS for start in STARTS]


def test_the_starts_include_round_unlike_ceil(uploads):
    """Some starts put round(start x r) and the first frame at or after the start on different frames."""
    differ = [(n, s) for n, s in cases() if round(s * uploads[n][1]) != math.ceil(s * uploads[n][1] - 1e-3)]
    assert differ, "no start where round and ceil differ"


def test_rate_is_r_never_the_average(uploads):
    path, rate = uploads["vfr"]
    capture = cv2.VideoCapture(str(path))
    average = capture.get(cv2.CAP_PROP_FPS)
    capture.release()
    assert abs(average - rate) > 1, "the variable-rate upload must have an average unlike r"
    assert box_timing.file_rate(path) == pytest.approx(30.0)
    frames = box_timing.BoxFrames(path, 0, box_timing.file_rate(path))
    assert frames.reader.rate == pytest.approx(30.0)
    frames.close()
    with pytest.raises(box_timing.TimingError):
        box_timing.BoxFrames(path, 0, None)


def test_no_rate_fails_loudly(tmp_path):
    junk = tmp_path / "junk.mp4"
    junk.write_bytes(b"not a video at all" * 100)
    with pytest.raises(box_timing.TimingError):
        box_timing.file_rate(junk)


@pytest.mark.parametrize("name,start", cases("box_frames"))
def test_box_frames_match_crowd_clip(uploads, tmp_path_factory, name, start):
    """Frame-count k read by time from the whole upload is the frame of CROWD's clip, every frame."""
    path, _ = uploads[name]
    expected = truth(path, start, start + SECONDS, tmp_path_factory.getbasetemp())
    frames = box_timing.BoxFrames(path, start, box_timing.file_rate(path))
    got = [decode(frames.frame(k)) for k in range(1, len(expected) + 1)]
    frames.close()
    assert got == expected


@pytest.mark.parametrize("name,start", cases("segment_video"))
def test_segment_video_time_mode_is_crowd_clip(uploads, tmp_path_factory, tmp_path, name, start):
    """In time mode the segment video's frame f is the CROWD clip's frame f (frame-count f + 1), at r."""
    from scripts.crowd.crowd_source import extract_video_segment, segment_timing_mode

    path, _ = uploads[name]
    expected = truth(path, start, start + SECONDS, tmp_path_factory.getbasetemp())
    segment = extract_video_segment(path, tmp_path / "seg.mp4", start, start + SECONDS, 0.0, timing="time")
    got = [decode(image) for image in read_all(segment.path)]
    assert abs(len(got) - len(expected)) <= 1
    common = min(len(got), len(expected))
    assert got[:common] == expected[:common]
    assert segment.source_fps == pytest.approx(box_timing.file_rate(path))
    assert segment.timing["mode"] == "time" and segment.timing["helper_commit"]
    assert segment_timing_mode(segment.path) == "time"


def head_extract():
    """extract_video_segment as committed (HEAD): the pairing of the runs reported so far."""
    source = subprocess.run(["git", "-C", str(ROOT), "show", "HEAD:scripts/crowd/crowd_source.py"],
                            capture_output=True, text=True, check=True, env=dict(os.environ, GIT_OPTIONAL_LOCKS="0"))
    spec = importlib.util.spec_from_loader("crowd_source_head", loader=None)
    module = importlib.util.module_from_spec(spec)
    sys.modules["crowd_source_head"] = module  # dataclasses look their module up
    exec(compile(source.stdout, "crowd_source_head.py", "exec"), module.__dict__)  # noqa: S102 - our own file
    return module.extract_video_segment


@pytest.mark.parametrize("name,start", cases("index"))
def test_index_mode_is_head(uploads, tmp_path, name, start):
    from scripts.crowd.crowd_source import extract_video_segment

    path, _ = uploads[name]
    ours = extract_video_segment(path, tmp_path / "ours.mp4", start, start + SECONDS, 0.0, timing="index")
    theirs = head_extract()(path, tmp_path / "head.mp4", start, start + SECONDS, 0.0)
    assert [decode(i) for i in read_all(ours.path)] == [decode(i) for i in read_all(theirs.path)]
    assert ours.timing == {"mode": "index"}


def test_cached_segment_of_other_mode_is_not_reused(uploads, tmp_path):
    from scripts.crowd.crowd_source import extract_video_segment

    path, _ = uploads["vfr"]
    destination = tmp_path / "seg.mp4"
    index = extract_video_segment(path, destination, 7, 13, 0.0, timing="index")
    index_frames = [decode(i) for i in read_all(destination)]
    timed = extract_video_segment(path, destination, 7, 13, 0.0, timing="time")
    timed_frames = [decode(i) for i in read_all(destination)]
    assert index.timing["mode"] == "index" and timed.timing["mode"] == "time"
    assert index_frames != timed_frames  # cut again, not the cached index clip
    again = extract_video_segment(path, destination, 7, 13, 0.0, timing="index")
    assert [decode(i) for i in read_all(destination)] == index_frames and again.timing["mode"] == "index"


@pytest.mark.parametrize("name", list(UPLOADS))
def test_new_pairing_measured(uploads, tmp_path_factory, name):
    """The new pairing (helper, by time) against the truth, every start: frames wrong and offsets, printed."""
    path, rate = uploads[name]
    offsets = []
    for start in STARTS:
        expected = truth(path, start, start + SECONDS, tmp_path_factory.getbasetemp())
        frames = box_timing.BoxFrames(path, start, box_timing.file_rate(path))
        offsets += [ordinal(name, decode(frames.frame(k))) - ordinal(name, e) for k, e in enumerate(expected, start=1)]
        frames.close()
    wrong = sum(o != 0 for o in offsets)
    print(f"\nnew pairing {name}: {wrong} of {len(offsets)} frames wrong; offsets min {min(offsets)} "
          f"median {sorted(offsets)[len(offsets) // 2]} max {max(offsets)}")
    assert max(abs(o) for o in offsets) <= 1  # never more than one frame


@pytest.mark.parametrize("name", list(UPLOADS))
def test_old_pairing_measured(uploads, tmp_path_factory, tmp_path, name):
    """The old pairing (HEAD, by index) against the truth: it must differ on the variable-rate upload (so these tests
    can fail), and the offsets are printed."""
    path, _ = uploads[name]
    offsets = []
    for start in STARTS:
        expected = truth(path, start, start + SECONDS, tmp_path_factory.getbasetemp())
        old = head_extract()(path, tmp_path / f"old_{start}.mp4", start, start + SECONDS, 0.0)
        got = [decode(i) for i in read_all(old.path)]
        offsets += [ordinal(name, g) - ordinal(name, e) for g, e in zip(got, expected)]  # in frames of the upload
    wrong = sum(o != 0 for o in offsets)
    print(f"\nold pairing {name}: {wrong} of {len(offsets)} frames wrong; offsets min {min(offsets)} "
          f"median {sorted(offsets)[len(offsets) // 2]} max {max(offsets)}")
    if name == "vfr":
        assert wrong > 0


@pytest.mark.parametrize("name,start", cases("pieces"))
def test_pieces_match_whole_upload(uploads, tmp_path_factory, tmp_path, name, start):
    """Frame-counts read from two copied pieces (as over HTTP) equal the CROWD clip's frames."""
    path, _ = uploads[name]
    expected = truth(path, start, start + SECONDS, tmp_path_factory.getbasetemp())
    first, last = 40, len(expected)
    frames = box_timing.RemoteBoxFrames(path, None, start, box_timing.file_rate(path), first, last, tmp_path)
    got = [decode(frames.frame(k)) for k in range(first, last + 1)]
    frames.close()
    assert got == expected[first - 1:last]


def write_box_file(path: Path, codes: list[int], person: int = 1) -> None:
    """A CROWD box file whose box of frame-count k sits on the mark of the frame CROWD saw at k."""
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["yolo-id", "x-center", "y-center", "width", "height", "unique-id", "confidence",
                         "frame-count"])
        for k, n in enumerate(codes, start=1):
            x1, x2 = mark_x(n) - 4, mark_x(n) + 20
            writer.writerow([0, (x1 + x2) / 2 / W, 128 / H, (x2 - x1) / W, 32 / H, person, 0.9, k])


@pytest.mark.parametrize("name,start", cases("segment_cutter"))
def test_end_to_end_segment_cutter(uploads, tmp_path_factory, tmp_path, name, start):
    """Pipeline: the box of frame-count f + 1 on segment frame f sits on the coded mark, every frame."""
    from scripts.crowd.crowd_source import extract_video_segment
    from scripts.crowd.crowd_tracks import load_crowd_tracks

    path, _ = uploads[name]
    expected = truth(path, start, start + SECONDS, tmp_path_factory.getbasetemp())
    write_box_file(tmp_path / "boxes.csv", expected)
    boxes = {o.frame_index: o.box for o in load_crowd_tracks(tmp_path / "boxes.csv")}
    segment = extract_video_segment(path, tmp_path / "seg.mp4", start, start + SECONDS, 0.0, timing="time")
    frames = read_all(segment.path)
    assert frames
    for f, image in enumerate(frames[:len(expected)]):
        assert round(boxes[f].x1 * W) + 4 == mark_left(image), f"frame {f}"


@pytest.mark.parametrize("name,start", cases("marking_cutter"))
def test_end_to_end_marking_cutter(uploads, tmp_path_factory, tmp_path, monkeypatch, name, start):
    """Task D cutter (spike/marking_stills.py) on a local upload: the red box sits on the coded mark in every clip
    frame, and the stills are made."""
    import marking_stills
    from scripts.core.evidence import EvidenceBuilder
    from scripts.core.method import METHOD_SETTINGS

    path, rate = uploads[name]
    expected = truth(path, start, start + SECONDS, tmp_path_factory.getbasetemp())
    write_box_file(tmp_path / "boxes.csv", expected)
    capture = cv2.VideoCapture(str(path))
    average = capture.get(cv2.CAP_PROP_FPS)
    capture.release()
    n = len(expected)
    event = {"person_id": 1, "start_frame": 0, "end_frame": n - 1, "transition_start_frame": n // 3,
             "transition_end_frame": n // 2, "valid": True, "rejection_reason": "NONE",
             "features": {"track_frames": n, "x_range": 0.5, "relative_x_range": 0.0, "static_x_range": 0.0,
                          "static_shared_frames": 0, "camera_motion_ratio": 0.0, "median_height": 0.2,
                          "median_width": 0.1, "road_frames": 5, "x_speed_per_frame": 0.01,
                          "y_gross_motion": 0.1}}
    row = {"claim_id": "t001", "video_id": "vid", "segment_start": str(start), "fps": str(average),
           "person_id": "1", "event": json.dumps(event), "output_frames": str(n), "crossing_method": "test",
           "video_key": f"crowd_vid_s{start:06d}_e{start + SECONDS:06d}", "part_status": "same",
           "current_spans": json.dumps([[start, start + SECONDS]])}

    class Downloader:
        def download_track_file(self, *args, **kwargs):
            return tmp_path / "boxes.csv"

    monkeypatch.setattr(marking_stills, "remote", lambda *args: (str(path), None))
    settings = {key[len("evidence_"):]: value for key, value in METHOD_SETTINGS.items() if key.startswith("evidence_")}
    out = tmp_path / "out"
    for kind in ("claims", "stills"):
        (out / kind).mkdir(parents=True)
    item, status, info = marking_stills.item_media(row, out, Downloader(), {"bbox_ftp_folder": "", "bbox_ftp_aliases":
                                                   []}, None, EvidenceBuilder(settings))
    assert status.startswith("ok"), status
    assert info["r"] == pytest.approx(rate)
    assert (out / "stills" / "t001_0.jpg").is_file()
    clip = read_all(out / "claims" / "t001.mp4")
    assert len(clip) == info["clip_frames"][1] - info["clip_frames"][0] + 1
    for f, image in enumerate(clip):
        red = (image[:, :, 2] > 150) & (image[:, :, 1] < 110) & (image[:, :, 0] < 110)
        columns = np.flatnonzero(red[100:156].any(axis=0))
        assert len(columns), f"no box on clip frame {f}"
        box_left = columns[0] + 1  # the 3 px line is centred on the box edge, 4 px left of the mark
        assert abs(box_left + 4 - mark_left(image)) <= 2, f"clip frame {f}"


class RangeHandler(SimpleHTTPRequestHandler):
    """Serves files with byte ranges, only to requests that carry the test header."""

    ranges = 0

    def log_message(self, *args):
        pass

    def send_head(self):
        if self.headers.get(TEST_HEADER[0]) != TEST_HEADER[1]:
            self.send_error(403)
            return None
        path = Path(self.translate_path(self.path))
        if not path.is_file():
            self.send_error(404)
            return None
        size = path.stat().st_size
        handle = path.open("rb")
        wanted = self.headers.get("Range")
        if wanted and wanted.startswith("bytes="):
            RangeHandler.ranges += 1
            first, _, last = wanted[6:].partition("-")
            first = int(first)
            last = int(last) if last else size - 1
            handle.seek(first)
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {first}-{last}/{size}")
            self.send_header("Content-Length", str(last - first + 1))
            self.range_left = last - first + 1
        else:
            self.send_response(200)
            self.send_header("Content-Length", str(size))
            self.range_left = size
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Type", "video/mp4")
        self.end_headers()
        return handle

    def copyfile(self, source, outputfile):
        left = self.range_left
        while left > 0:
            chunk = source.read(min(65536, left))
            if not chunk:
                break
            try:
                outputfile.write(chunk)
            except (BrokenPipeError, ConnectionResetError):
                break
            left -= len(chunk)


@pytest.fixture(scope="module")
def server(uploads):
    folder = next(iter(uploads.values()))[0].parent
    (folder / "notvideo.mp4").write_bytes(b"this is text, not a video\n" * 2000)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), partial(RangeHandler, directory=str(folder)))
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


def test_http_same_frames_as_file(uploads, server, tmp_path):
    path, rate = uploads["vfr"]
    headers = f"{TEST_HEADER[0]}: {TEST_HEADER[1]}\r\n"
    url = f"{server}/vfr.mp4"
    assert box_timing.url_rate(url, headers) == pytest.approx(rate)
    before = RangeHandler.ranges
    over_http = box_timing.RemoteBoxFrames(url, headers, 7, rate, 30, 150, tmp_path / "http")
    from_file = box_timing.RemoteBoxFrames(path, None, 7, rate, 30, 150, tmp_path / "file")
    assert [decode(over_http.frame(k)) for k in range(30, 151)] == [decode(from_file.frame(k)) for k in range(30, 151)]
    over_http.close()
    from_file.close()
    assert RangeHandler.ranges > before  # read by byte ranges


def test_http_fails_loudly(uploads, server, tmp_path):
    rate = uploads["vfr"][1]
    with pytest.raises(box_timing.TimingError):
        box_timing.url_rate(f"{server}/vfr.mp4", None)  # header missing: 403
    with pytest.raises(box_timing.TimingError):
        box_timing.url_rate(f"{server}/vfr.mp4", "X-Test-Key: wrong\r\n")
    with pytest.raises(box_timing.TimingError):
        box_timing.RemoteBoxFrames(f"{server}/vfr.mp4", None, 7, rate, 30, 60, tmp_path)
    with pytest.raises(box_timing.TimingError):  # r cannot be read
        box_timing.url_rate(f"{server}/notvideo.mp4", f"{TEST_HEADER[0]}: {TEST_HEADER[1]}\r\n")


def split_parts(rows: list[dict], old_start: int, spans: list[tuple[int, int]], rate: Fraction) -> dict:
    """CROWD's split, written independently of the helper in exact fractions: upload frame F of the old file
    (F = first frame at or after old_start, + k - 1) goes to the part [s, e) with s <= F / r < e, counted from 1."""
    first_old = math.ceil(old_start * rate)
    parts = {s: [] for s, _ in spans}
    for row in rows:
        upload_frame = first_old + row["frame-count"] - 1
        for s, e in spans:
            if Fraction(s) <= upload_frame / rate < Fraction(e):
                parts[s].append({**row, "frame-count": upload_frame - math.ceil(s * rate) + 1})
    return parts


@pytest.mark.parametrize("rate", [Fraction(30000, 1001), Fraction(29807, 1000), Fraction(30), Fraction(25)])
def test_split_parts_are_found(rate):
    """A source split into three parts with cuts between them: every row outside the cuts is found in its part at
    the right frame-count; every row inside a cut is reported as not in the data set."""
    old_start, old_end = 5, 65
    spans = [(5, 24), (25, 47), (49, 65)]  # cuts: 24-25 s and 47-49 s
    count = math.ceil(old_end * rate) - math.ceil(old_start * rate)
    rows = [{"frame-count": k, "unique-id": k % 37, "tag": k} for k in range(1, count + 1)]
    parts = split_parts(rows, old_start, spans, rate)
    where = {row["tag"]: (s, row["frame-count"]) for s, part in parts.items() for row in part}
    segments = {"vid": spans}
    found = cut = 0
    for row in rows:
        place = box_timing.part_of("vid", old_start, row["frame-count"], float(rate), segments)
        if row["tag"] in where:
            assert (place["part_start"], place["frame_count"]) == where[row["tag"]], row
            assert place["status"] == ("same" if place["part_start"] == old_start else "later_part")
            found += 1
        else:
            assert place["status"] == "in_cut" and place["frame_count"] is None, row
            cut += 1
    assert found and cut and found + cut == len(rows)
    # the frame-counts of a later part restart at 1
    assert min(r["frame-count"] for r in parts[25]) == 1


def test_later_part_reads_the_same_frame(uploads):
    """Reading frame-count k of the old file and the translated frame-count of the part give the same picture."""
    path, rate = uploads["c2997"]
    segments = {"vid": [(0, 9), (10, 30)]}
    old = box_timing.BoxFrames(path, 0, rate)
    for k in (305, 400, 512):
        place = box_timing.part_of("vid", 0, k, rate, segments)
        assert place["status"] == "later_part"
        part = box_timing.BoxFrames(path, place["part_start"], rate)
        assert decode(part.frame(place["frame_count"])) == decode(old.frame(k))
        part.close()
    old.close()


def test_seeked_start_costs_about_as_much_as_unseeked(uploads):
    """Speed guard: per frame, BoxFrames.frame at a start MoviePy seeks to (7 s) costs at most 5 times what it costs
    at one it does not seek to (2 s) on the same upload (the helper works the start's clock out once per start). The
    denominator is at least 0.5 ms, so that timer noise on very fast frames does not fail the test."""
    import time

    source, rate = uploads["c2997"]
    assert box_timing.helper().moviepy_seeks(7, rate) and not box_timing.helper().moviepy_seeks(2, rate)
    cost = {}
    for start in (2, 7):
        frames = box_timing.BoxFrames(source, start, rate)
        frames.frame(1)  # open and position the reader outside the timing
        began = time.perf_counter()
        for k in range(2, 152):
            frames.frame(k)
        cost[start] = (time.perf_counter() - began) / 150
        frames.close()
    print(f"\nper frame: unseeked {cost[2] * 1000:.2f} ms, seeked {cost[7] * 1000:.2f} ms")
    assert cost[7] <= 5 * max(cost[2], 0.0005)


def test_provenance_names_the_tested_helper():
    record = box_timing.provenance("time", 30.0)
    assert record["helper_blob"] == box_timing.helper_blob()
    assert record["helper_tested"] == (box_timing.helper_blob() == box_timing.TESTED_BLOB)
    assert box_timing.provenance("index") == {"mode": "index"}


def clear_helper_caches():
    for cached in (box_timing.helper, box_timing.helper_commit, box_timing.helper_blob):
        cached.cache_clear()


@pytest.mark.parametrize("commit", ["903941e477a9de3ede04fdfc8ef0fb4e9e425a17",
                                    "a78275a9ce21945f2018cd93135141a6dab1c980"])
def test_old_helper_is_refused(uploads, tmp_path, monkeypatch, commit):
    """A checkout whose helper lacks the public interface used here (FrameReader(rate=, offset=), segment_lead,
    frame_at(..., start_lead=), moviepy_seeks) fails with a plain message, and its outputs would be marked untested."""
    old = subprocess.run(["git", "-C", str(box_timing.helper_root()), "show", f"{commit}:utils/core/video_timing.py"],
                         capture_output=True, check=True, env=dict(os.environ, GIT_OPTIONAL_LOCKS="0")).stdout
    (tmp_path / "utils" / "core").mkdir(parents=True)
    (tmp_path / "utils" / "core" / "video_timing.py").write_bytes(old)
    (tmp_path / "COMMIT").write_text(commit + "\n")
    monkeypatch.setenv(box_timing.REPO_ENV, str(tmp_path))
    clear_helper_caches()
    try:
        assert box_timing.provenance("time", 30.0)["helper_tested"] is False
        with pytest.raises(box_timing.TimingError, match="too old"):
            box_timing.BoxFrames(uploads["c25"][0], 0, 25.0)
    finally:
        monkeypatch.delenv(box_timing.REPO_ENV)
        clear_helper_caches()


def test_pieces_of_an_upload_with_a_start_time(uploads, tmp_path):
    """An upload whose stream does not start at 0: pieces give the same frames as the whole upload."""
    source, rate = uploads["c2997"]
    shifted = tmp_path / "shifted.mp4"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(source), "-c", "copy", "-output_ts_offset",
                    "0.4", str(shifted)], check=True)
    assert box_timing.stream_start(shifted) > 0.3
    for start in (7, 17):
        whole = box_timing.BoxFrames(shifted, start, rate)
        pieces = box_timing.RemoteBoxFrames(shifted, None, start, rate, 40, 120, tmp_path / f"p{start}")
        assert [decode(pieces.frame(k)) for k in range(40, 121)] == [decode(whole.frame(k)) for k in range(40, 121)]
        whole.close()
        pieces.close()
