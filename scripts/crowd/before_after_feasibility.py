"""How many analysed localities have footage from two periods at least a year apart? (Feasibility count only.)

Counts, from mapping.csv, the localities of the locality table (judged crossings > 0) whose videos can be split at
some upload date into an earlier and a later set with at least H hours of mapped footage each and at least G days
between the last earlier and the first later upload. The upload date is the only date in mapping.csv; it bounds the
filming date from above, so the true gap between filming dates is unknown. Hours are the mapped segments of each
video (end_time - start_time), not the hours that pass the data rules. No estimate is made.

    python3 scripts/crowd/before_after_feasibility.py --localities <run>/localities/J_localities_primary_qwen.csv \
        --output-dir work/before_after
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
from collections import defaultdict
from pathlib import Path

HOURS = (1, 2, 5)
GAPS = (365, 730)


def upload(value: str) -> dt.date:
    """mapping.csv writes dates as D(D)MMYYYY without leading zero."""
    v = value.strip()
    return dt.date(int(v[-4:]), int(v[-6:-4]), int(v[:-6]))


def lists(value: str) -> list:
    return [x for x in value.strip()[1:-1].split(",") if x.strip()] if value.strip("[] ") else []


def nested(value: str) -> list[list[int]]:
    inner = value.strip()[1:-1]
    out = []
    for part in inner.split("],"):
        part = part.strip().strip("[]")
        out.append([int(x) for x in part.split(",") if x.strip()])
    return out


def videos(path: Path) -> dict:
    """(country, locality) -> [(upload date, hours)] for every video of every mapping row."""
    out = defaultdict(list)
    with path.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            ids, dates = lists(r["videos"]), lists(r["upload_date"])
            starts, ends = nested(r["start_time"]), nested(r["end_time"])
            if not (len(ids) == len(dates) == len(starts) == len(ends)):
                continue
            for d, s, e in zip(dates, starts, ends):
                try:
                    day = upload(d)
                except ValueError:
                    continue
                out[(r["country"], r["locality"])].append((day, sum(b - a for a, b in zip(s, e)) / 3600))
    return out


def best_split(items: list, gap_days: int) -> tuple[float, dt.date | None, dt.date | None]:
    """The largest min(hours before, hours after) over splits with at least gap_days between the two sets."""
    items = sorted(items)
    best = (0.0, None, None)
    for i in range(1, len(items)):
        before = items[:i]
        last = before[-1][0]
        after = [x for x in items[i:] if (x[0] - last).days >= gap_days]
        if not after:
            continue
        h = min(sum(x[1] for x in before), sum(x[1] for x in after))
        if h > best[0]:
            best = (h, last, after[0][0])
    return best


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mapping", type=Path, default=Path("mapping.csv"))
    p.add_argument("--localities", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    a = p.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    with a.localities.open(encoding="utf-8") as f:
        analysed = {(r["country"], r["locality"]) for r in csv.DictReader(f) if float(r["judged"] or 0) > 0}
    vids = videos(a.mapping)
    rows = []
    for key in sorted(analysed):
        items = vids.get(key, [])
        r = {"country": key[0], "locality": key[1], "videos": len(items),
             "hours": round(sum(x[1] for x in items), 2),
             "first_upload": min(x[0] for x in items).isoformat() if items else "",
             "last_upload": max(x[0] for x in items).isoformat() if items else ""}
        for g in GAPS:
            h, last, first = best_split(items, g)
            r[f"min_hours_gap_{g}"] = round(h, 2)
            r[f"earlier_until_gap_{g}"] = last.isoformat() if last else ""
            r[f"later_from_gap_{g}"] = first.isoformat() if first else ""
        rows.append(r)
    with (a.output_dir / "before_after_localities.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    counts = {"analysed_localities": len(rows), "with_videos_in_mapping": sum(r["videos"] > 0 for r in rows)}
    for g in GAPS:
        for h in HOURS:
            sel = [r for r in rows if r[f"min_hours_gap_{g}"] >= h]
            counts[f"gap_{g}_days_hours_{h}_each"] = len(sel)
            counts[f"gap_{g}_days_hours_{h}_each_countries"] = len({r["country"] for r in sel})
    (a.output_dir / "before_after_counts.json").write_text(json.dumps(counts, indent=1))
    for k, v in counts.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
