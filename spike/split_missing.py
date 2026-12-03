"""Split the segments of a country that have no result yet into parts that Spike workers run at the same time.

A country left with many unfinished segments is slow when one worker runs it. This writes, for each country,
<parts> selection files with its unfinished segments (all segments of a source video in the same part, so no
video is downloaded twice) to <work>/overlay/results/selection_67/<country>_p<n>.csv, where run_queue.sh copies
them into each worker, and prints the queue names (<country>_p<n>). Their results go to separate folders
(results/<country>_p<n>_16bit); the summaries count each segment once.

    python spike/split_missing.py /mnt/globalwalk/crowd-jaywalking mexico=3 bulgaria=4 > queue_finish.txt
"""

import csv
import re
import sys
from collections import defaultdict
from pathlib import Path


def segment_key(video_id: str, start_second: str, end_second: str) -> str:
    safe_id = re.sub(r"[^A-Za-z0-9_-]+", "_", video_id).strip("_") or "video"
    return f"crowd_{safe_id}_s{int(start_second):06d}_e{int(end_second):06d}"


def main() -> None:
    work = Path(sys.argv[1])
    target = work / "overlay" / "results" / "selection_67"
    target.mkdir(parents=True, exist_ok=True)
    for item in sys.argv[2:]:
        country, parts = item.split("=")
        with open(f"results/selection_67/{country}.csv", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            fields, rows = reader.fieldnames, list(reader)
        done = {p.stem for p in (work / "results" / f"{country}_16bit" / "details").glob("*.json")}
        by_video = defaultdict(list)
        for row in rows:
            if segment_key(row["video_id"], row["start_second"], row["end_second"]) not in done:
                by_video[row["video_id"]].append(row)
        groups = [[] for _ in range(int(parts))]
        for video_rows in sorted(by_video.values(), key=len, reverse=True):
            min(groups, key=len).extend(video_rows)
        for n, group in enumerate(groups, start=1):
            if not group:
                continue
            with open(target / f"{country}_p{n}.csv", "w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                writer.writerows(group)
            print(f"{country}_p{n}")
        print(f"{country}: {sum(map(len, groups))} unfinished segments in {sum(1 for g in groups if g)} parts",
              file=sys.stderr)


if __name__ == "__main__":
    main()
