"""spike/repair_clips.py on a made-up box file: joined ids, the one-frame tolerance, the run's frame limit."""

import csv
import shutil
import sys
from pathlib import Path

import pytest

pytest.importorskip("cv2")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "spike"))
import repair_clips  # noqa: E402

SETTINGS = {"bbox_ftp_folder": "", "bbox_ftp_aliases": []}


def box_file(path: Path, shift: int = 0) -> Path:
    """Person 7 walks right, its track broken once (piece 9 after a gap); person 3 stands still."""
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["yolo-id", "x-center", "y-center", "width", "height", "unique-id", "frame-count",
                         "confidence"])
        for count in range(101, 161):
            writer.writerow([0, 0.2 + 0.004 * (count - 101), 0.6, 0.05, 0.2, 7, count + shift, 0.9])
        for count in range(163, 221):
            writer.writerow([0, 0.2 + 0.004 * (count - 101), 0.6, 0.05, 0.2, 9, count + shift,
                             0.9 if count < 220 else 0.5])
        for count in range(101, 260):
            writer.writerow([0, 0.8, 0.3, 0.05, 0.2, 3, count, 0.9])
    return path


class Downloader:
    def __init__(self, source: Path) -> None:
        self.source = source

    def download_track_file(self, *args):
        target = Path(args[-1]) / "track.csv"
        shutil.copy(self.source, target)
        return target


def row(**changes) -> dict:
    base = {"claim_id": "x1", "video_id": "v", "segment_start": "0", "fps": "30", "person_id": "7",
            "track_start_frame": "100", "track_end_frame": "218", "transition_start_frame": "150",
            "crossing_method": "crowd_city", "run_track_frames": "117", "verdict_before": "low",
            "drawn_before": "60", "frames_before": "239"}
    return {**base, **changes}


def test_the_joined_track_is_found_and_the_raw_id_is_short(tmp_path):
    status = repair_clips.verify(row(), Downloader(box_file(tmp_path / "b.csv")), SETTINGS, 1, 0)
    assert status["status"] == "incomplete"
    assert (status["expected"], status["raw_id_frames_in_clip"], status["span_tolerance"]) == (117, 60, "")


def test_a_track_shifted_by_one_frame_is_accepted_and_recorded(tmp_path):
    status = repair_clips.verify(row(), Downloader(box_file(tmp_path / "b.csv", shift=1)), SETTINGS, 1, 0)
    assert status["span_tolerance"] == "shift+1"
    assert status["file_span_confident"] == "101-219"
    assert status["status"] == "incomplete"


def test_a_track_shifted_by_two_frames_is_refused(tmp_path):
    status = repair_clips.verify(row(), Downloader(box_file(tmp_path / "b.csv", shift=2)), SETTINGS, 1, 0)
    assert status["status"].startswith("not verified: the run's track is not in the current box file")


def test_the_run_frame_limit_is_applied(tmp_path):
    status = repair_clips.verify(row(output_frames="200", track_end_frame="199", run_track_frames="98"),
                                 Downloader(box_file(tmp_path / "b.csv")), SETTINGS, 1, 0)
    assert (status["frames_read"], status["file_span_confident"]) == (200, "100-199")
