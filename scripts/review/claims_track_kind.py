"""Per claim of the hand check's task A: is the judged track one tracker id, or pieces joined by the analysis?

From the status files of the clip repair (spike/repair_clips.py: status.csv, status_new.csv, verify.csv), which
count, inside each claim's clip, the rows of the run's joined id in the current box file (expected) and the rows of
the same number as a raw tracker id (raw_id_frames_in_clip). The joining relabels only the pieces it joins, so:
  one tracker id           raw = expected > 0: the track is the tracker's own, unchanged
  pieces joined            0 < raw < expected: the chain kept its head's id; the other pieces were added
  new id from the joining  raw = 0 < expected: the id does not exist in the box file; the joining gave a fresh id
                           (pieces joined under a head whose id was used twice, or one such piece)
  unknown                  no count (claims cut by time, or the run's track not found in the current box file)
The number of pieces is not in these files (the joining's piece list is not recorded); pieces_known says so.

    python3 scripts/review/claims_track_kind.py STATUS_FOLDER OUT.csv
"""

import csv
import sys
from pathlib import Path

SAMPLE = Path.home() / "crowd-jaywalking-results" / "validation" / "sample.csv"


def kind(row: dict | None) -> str:
    if not row or row.get("expected", "") in ("", None) or row.get("raw_id_frames_in_clip", "") in ("", None):
        return "unknown"
    raw, expected = int(row["raw_id_frames_in_clip"]), int(row["expected"])
    if expected <= 0:
        return "unknown"
    if raw == expected:
        return "one tracker id"
    if raw == 0:
        return "new id from the joining"
    return "pieces joined" if raw < expected else "unknown"


def main() -> None:
    folder, output = Path(sys.argv[1]), Path(sys.argv[2])
    rows = {}
    for name in ("verify.csv", "status.csv", "status_new.csv"):  # a later file's row wins (the repair's own count)
        for r in csv.DictReader((folder / name).open(encoding="utf-8")):
            if r.get("expected"):
                rows[r["item"]] = {**r, "source": name}
    out = []
    for claim in csv.DictReader(SAMPLE.open(encoding="utf-8")):
        r = rows.get(claim["claim_id"])
        out.append({"claim_id": claim["claim_id"], "track_kind": kind(r), "pieces_known": "no",
                    "raw_id_rows_in_clip": (r or {}).get("raw_id_frames_in_clip", ""),
                    "joined_id_rows_in_clip": (r or {}).get("expected", ""), "source": (r or {}).get("source", "")})
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(out[0]))
        writer.writeheader()
        writer.writerows(out)
    counts = {}
    for r in out:
        counts[r["track_kind"]] = counts.get(r["track_kind"], 0) + 1
    print(len(out), counts)


if __name__ == "__main__":
    main()
