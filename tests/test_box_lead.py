"""Box lead of box files cut at the rate in a file name (scripts/crowd/box_lead.py) and the still-picture box check
(scripts/crowd/box_on_person.py).

    uv run --no-project -p 3.12 --with pytest --with numpy --with opencv-python-headless python -m pytest \\
        tests/test_box_lead.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "crowd"))
from box_lead import find_part, first_frame_at, lead_class, lead_frames, nominal, unseeked  # noqa: E402

NTSC = 30000 / 1001


def test_known_cases():
    # two review clips whose boxes were measured 30 and 50 to 70 frames ahead of the picture
    assert lead_frames(1083, 0, 30, NTSC) == 32
    assert lead_frames(1774, 42, 30, NTSC) == 52


def test_no_lead_when_name_rate_is_the_rate():
    assert lead_frames(500, 120, 25, 25.0) == 0
    assert lead_frames(1083, 0, 30, 30.0) == 0


def test_box_behind_when_name_rate_is_below_the_rate():
    assert lead_frames(50, 0, 30, 60.0) == -1500


def test_first_frame_at_reads_early_starts():
    assert first_frame_at(3, NTSC) == 89          # not seeked: int(start x r)
    assert first_frame_at(1083, NTSC) == 32458    # seeked: ceil(start x r)


def test_nominal():
    assert nominal(29.97) == NTSC
    assert nominal(30.0) == 30.0
    assert nominal(24.3521) == 24.352


def test_lead_class():
    assert lead_class(None) == "0"
    assert lead_class(0) == "below 3"
    assert lead_class(-2) == "below 3"
    assert lead_class(3) == "3 to 14"
    assert lead_class(-16) == "15 to 44"
    assert lead_class(44.9) == "15 to 44"
    assert lead_class(45) == "45 and more"
    assert lead_class(-1500) == "45 and more"


def test_find_part():
    cuts = {"v": [(0.0, 30.0, 1082.31, "v_0_30.csv"), (0.0, 30.0, 2000.5, "v_0_30.csv"),
                  (2001.0, 30.0, 2500.0, "v_2001_30.csv")]}
    assert find_part("v", 1083, cuts)[2] == 1082.31
    assert find_part("v", 2001, cuts)[2] == 2000.5   # s0 must lie before the start
    assert find_part("v", 1500, cuts) is None          # no cut within 1 s before
    assert find_part("w", 1083, cuts) is None


def test_unseeked():
    assert unseeked(2, NTSC)            # 59.94 frames: not seeked, not whole
    assert not unseeked(2, 30.0)        # whole
    assert not unseeked(0, NTSC)        # start of the upload
    assert not unseeked(10, NTSC)       # seeked


def test_rectangle_and_overlap():
    np = pytest.importorskip("numpy")
    cv2 = pytest.importorskip("cv2")
    from box_on_person import covered, iou, rectangle
    image = np.zeros((720, 1280, 3), np.uint8)
    cv2.rectangle(image, (600, 300), (660, 460), (0, 0, 255), 3)                 # outline (BGR red)
    cv2.rectangle(image, (590, 270), (760, 290), (0, 0, 255), -1)                # filled label: not a box
    cv2.circle(image, (100, 100), 20, (0, 0, 255), -1)                           # a red light: not a box
    box = rectangle(image)
    assert box is not None and abs(box[0] - 600) <= 2 and abs(box[3] - 460) <= 2
    assert iou(box, box) == pytest.approx(1.0)
    assert iou(box, (0, 0, 10, 10)) == 0.0
    assert covered(box, (box[0], box[1], (box[0] + box[2]) / 2, box[3])) == pytest.approx(0.5)
    assert rectangle(np.zeros((100, 100, 3), np.uint8)) is None
