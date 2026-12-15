"""The box-lead tables (scripts/crowd/box_lead.py) again, with the video ids that start with "_" restored.

box_lead.py takes the video id from the run's video key, which drops a leading "_", so the cut list (keyed by the
file name, with the "_") was never matched for those segments and their parts and leads were missing. Here the
table of box_lead.build_table is taken as it is and, for every segment whose box file name starts with "_", the
video id, the part of the cut and the lead are set again with box_lead's own rule functions. All parts of
box_lead.py then run on that table unchanged (same definitions; only the ids differ).

    uv run --no-project -p 3.12 --with 'pandas>=3' --with statsmodels --with scipy --with numpyro --with jax \\
        python scripts/crowd/box_lead_v2.py --output-dir work/box_lead_v2 \\
        --parts table repair whatif compare
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import box_lead  # noqa: E402

_original = box_lead.build_table
_lead_class = box_lead.lead_class


def lead_class(lead):
    """box_lead.lead_class, and "not in the earlier table" for a missing value: part_table compares each part's class
    with the earlier alignment table, which does not hold the parts found by the restored ids."""
    if isinstance(lead, float) and math.isnan(lead):
        return "not in the earlier table"
    return _lead_class(lead)


def restore_ids(seg, cuts: dict):
    """Video id, cut part and lead of the rows whose box file starts with "_" (pandas frame, changed in place)."""
    for i in seg.index[seg.file_read.fillna("").str.startswith("_")]:
        video = seg.at[i, "file_read"].rsplit("_", 2)[0]
        start = int(seg.at[i, "start"])
        part = box_lead.find_part(video, start, cuts)
        seg.at[i, "video_id"] = video
        seg.at[i, "is_part"] = part is not None
        seg.at[i, "source_file"] = part[3] if part else ""
        seg.at[i, "s0"] = part[0] if part else None
        seg.at[i, "name_rate"] = part[1] if part else None
        lead = box_lead.lead_frames(start, part[0], part[1], seg.at[i, "r"]) if part else None
        seg.at[i, "lead_frames"] = lead
        seg.at[i, "lead_seconds"] = lead / seg.at[i, "r"] if lead is not None else None
        seg.at[i, "lead_class"] = box_lead.lead_class(lead)
        n = seg.at[i, "name_rate"]
        seg.at[i, "read_part_file"] = (seg.at[i, "file_read"] == f"{video}_{start}_{int(n)}.csv"
                                       if isinstance(n, float) and not math.isnan(n) else None)
    return seg


def build_table(args):
    return restore_ids(_original(args), box_lead.read_cuts(args.cuts))


if __name__ == "__main__":
    box_lead.build_table = build_table
    box_lead.lead_class = lead_class
    box_lead.main()
