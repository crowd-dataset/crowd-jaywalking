"""Draw the street windows for the independent infrastructure audit, without looking at any crossing.

The marking check codes infrastructure only in scenes where someone crossed, so its share of scenes without
crossing infrastructure is partly made of the crossings it is compared with. The audit codes the streets
themselves: per country, --segments finished segments are drawn with probability proportional to their hours
(without replacement), and in each, --windows random 10-second windows that do not overlap. Each window is
coded by the street-audit prompt of vlm-street-audit (iRAP and MAPS-Mini items) on five frames, 2 s apart.

Reads the run summaries (the finished segments, as in the country tables; a segment's key gives its video and
time span, checked against the mapping's video ids); writes one row per window.

    uv run python scripts/crowd/sample_audit_windows.py paper_data/stats/summary_*.json \
        --selections results/selection_67 --output results/audit_windows.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
from collections import defaultdict
from pathlib import Path

WINDOW = 10


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("summaries", nargs="+", type=Path)
    parser.add_argument("--selections", type=Path, default=Path("results/selection_67"))
    parser.add_argument("--mapping", type=Path, default=Path("mapping.csv"))
    parser.add_argument("--segments", type=int, default=50, help="segments drawn per country")
    parser.add_argument("--windows", type=int, default=3, help="windows per segment")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("results/audit_windows.csv"))
    arguments = parser.parse_args()

    ids = set()
    with arguments.mapping.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            ids.update(v.strip(" '\"") for v in row["videos"].strip("[]").split(","))
    cities = {}
    for path in sorted(arguments.selections.glob("*.csv")):
        with path.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                cities[row["video_id"]] = row.get("city", "")

    def parse(key: str) -> tuple[str, int, int] | None:
        match = re.fullmatch(r"crowd_(.+)_s(\d{6})_e(\d{6})", key)
        if not match:
            return None
        safe = match.group(1)
        found = [v for v in (safe, "_" + safe, safe + "_", "_" + safe + "_", "-" + safe, safe + "-") if v in ids]
        return (found[0], int(match.group(2)), int(match.group(3))) if found else None

    finished, seen, unresolved = defaultdict(list), set(), 0
    for path in sorted(arguments.summaries):
        for segment in json.loads(path.read_text(encoding="utf-8"))["segments"]:
            key = segment["video_key"]
            if key in seen:
                continue
            seen.add(key)
            if parse(key) is None:
                unresolved += 1
                continue
            finished[segment["country"]].append(segment)

    rng = random.Random(arguments.seed)
    rows = []
    for country in sorted(finished):
        pool = [s for s in finished[country] if parse(s["video_key"])[2] - parse(s["video_key"])[1] >= WINDOW]
        chosen = []
        while pool and len(chosen) < arguments.segments:  # proportional to hours, without replacement
            pick = rng.choices(range(len(pool)), weights=[s["hours"] for s in pool])[0]
            chosen.append(pool.pop(pick))
        for segment in chosen:
            video_id, start, end = parse(segment["video_key"])
            slots = (end - start) // WINDOW
            for slot in sorted(rng.sample(range(slots), min(arguments.windows, slots))):
                begin = start + slot * WINDOW
                rows.append({"clip_id": f"{segment['video_key']}_w{begin:06d}", "video_key": segment["video_key"],
                             "video_id": video_id, "start_second": begin, "seconds": WINDOW, "country": country,
                             "locality": segment["locality"] or cities.get(video_id, "")})
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    with arguments.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    videos = len({r["video_id"] for r in rows})
    print(f"{len(rows)} windows from {len({r['video_key'] for r in rows})} segments ({videos} videos) in "
          f"{len(finished)} countries; {unresolved} segment keys not matched to a mapped video")


if __name__ == "__main__":
    main()
