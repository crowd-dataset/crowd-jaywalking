"""Media of the "at a marking" hand check for items whose box file is displaced in time (spike/marking_stills.py,
with the video read later or earlier by a whole number of frames).

    python spike/marking_recut.py ITEMS OUTPUT --leads LEADS.csv [marking_stills.py's options]

LEADS.csv: claim_id,lead_frames. A box file that CROWD cut out of a longer one before 2026-12-08 was cut at the rate
in the longer file's name (e.g. 30) instead of the upload's exact rate r (e.g. 30000/1001), so its frame-count k is
the upload's frame first_frame_at(s0) + round((s - s0) x F) + k - 1 (s0, F: start and name rate of the longer file;
s: the part's start), not first_frame_at(s) + k - 1. lead_frames = first_frame_at(s0) + round((s - s0) x F) -
first_frame_at(s): the box on frame k belongs to the picture lead_frames later. Here the picture of frame-count k is
read at the time of that frame (the segment start for reading is (first_frame_at(s) + lead) / r); everything else,
the box rows, the clip window, the pictures and the checks, is marking_stills.py's own. Items not in LEADS.csv are
made exactly as marking_stills.py makes them (lead 0). timing.json gets lead_frames per item.
"""

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from spike import marking_stills  # noqa: E402

LEADS: dict[str, int] = {}


def read_start(helper, start, rate, lead):
    """The segment start at which the helper reads frame first_frame_at(start) + lead as frame-count 1 (a hair
    before that frame's time, so that rounding cannot move it to the next frame)."""
    return (helper.first_frame_at(start, rate) + lead - 1e-4) / rate


def timed_frames(url, headers, row, rate, first, last, folder):
    """marking_stills.timed_frames with the video read lead_frames later (0-based segment frames first..last)."""
    start, _ = marking_stills.run_segment(row)
    lead = LEADS.get(row["claim_id"], 0)
    if lead:
        helper = marking_stills.box_timing.helper()
        start = read_start(helper, start, rate, lead)
    frames = marking_stills.box_timing.RemoteBoxFrames(url, headers, start, rate, first + 1, last + 1, folder)
    try:
        for frame in range(first, last + 1):
            image = frames.frame(frame + 1)
            if image is None:
                return
            yield frame, image, frames.last_time
    finally:
        frames.close()


def main():
    args = sys.argv[1:]
    k = args.index("--leads")
    leads_path = Path(args[k + 1])
    del args[k:k + 2]
    LEADS.update({r["claim_id"]: int(r["lead_frames"]) for r in csv.DictReader(open(leads_path))})
    marking_stills.timed_frames = timed_frames
    sys.argv = [sys.argv[0]] + args
    marking_stills.main()
    timing = Path(args[1]) / "timing.json"
    if timing.is_file():
        data = json.loads(timing.read_text())
        for item, info in data.get("items", {}).items():
            info["lead_frames"] = LEADS.get(item, 0)
        timing.write_text(json.dumps(data, indent=1))


if __name__ == "__main__":
    main()
