"""Upload years of the analysed footage per country (the only date known for a video).

Joins the analysed segments of the data release (segments.csv: video_key crowd_<video id>_s..._e..., country, hours)
to the upload dates in mapping.csv (written D(D)MMYYYY; a value that is not such a date counts as missing) and gives,
per country and over all countries, the first and last upload year, the hours-weighted median upload year and the
share of hours uploaded before 2020. The upload date bounds the filming date from above; the filming date itself is
unknown.

    python3 scripts/crowd/upload_years.py --segments <release>/segments.csv --output-dir work/upload_years
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

CUT = 2020


def year(value: str) -> int:
    """The year of a D(D)MMYYYY date; ValueError for anything that is not a date after YouTube began (2005)."""
    v = value.strip()
    y = int(v[-4:])
    if len(v) < 7 or not 2005 <= y <= 2030:
        raise ValueError(value)
    return y


def video_id(key: str) -> str:
    """crowd_<id>_s<start>_e<end>; the id itself may contain underscores."""
    return key[len("crowd_"):].rsplit("_s", 1)[0]


def upload_years(mapping: Path) -> dict:
    out = {}
    with mapping.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            ids = [x.strip() for x in r["videos"].strip("[]").split(",") if x.strip()]
            dates = [x.strip() for x in r["upload_date"].strip("[]").split(",") if x.strip()]
            if len(ids) != len(dates):
                continue
            for i, d in zip(ids, dates):
                try:
                    out[i] = year(d)
                except ValueError:
                    pass
    return out


def weighted_median(pairs: list[tuple[int, float]]) -> int:
    pairs = sorted(pairs)
    half, run = sum(h for _, h in pairs) / 2, 0.0
    for y, h in pairs:
        run += h
        if run >= half:
            return y
    return pairs[-1][0]


def summary(pairs: list[tuple[int, float]]) -> dict:
    hours = sum(h for _, h in pairs)
    return {"first_year": min(y for y, _ in pairs), "last_year": max(y for y, _ in pairs),
            "median_year": weighted_median(pairs), "hours": round(hours, 4),
            "share_hours_before_2020": sum(h for y, h in pairs if y < CUT) / hours}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--segments", type=Path, required=True)
    p.add_argument("--mapping", type=Path, default=Path("mapping.csv"))
    p.add_argument("--output-dir", type=Path, required=True)
    a = p.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    years = upload_years(a.mapping)
    by_country, everything, missing, missing_hours = defaultdict(list), [], 0, 0.0
    with a.segments.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            y = years.get(video_id(r["video_key"]))
            if y is None:
                missing += 1
                missing_hours += float(r["hours"])
                continue
            by_country[r["country"]].append((y, float(r["hours"])))
            everything.append((y, float(r["hours"])))
    rows = [{"country": c, **summary(v)} for c, v in sorted(by_country.items())]
    with (a.output_dir / "upload_years.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    total = {"all": summary(everything), "segments_without_upload_date": missing,
             "hours_without_upload_date": missing_hours, "countries": len(rows),
             "countries_median_before_2020": sum(r["median_year"] < CUT for r in rows),
             "earliest_country_median": min(r["median_year"] for r in rows),
             "latest_country_median": max(r["median_year"] for r in rows)}
    (a.output_dir / "upload_years.json").write_text(json.dumps(total, indent=1))
    print(json.dumps(total, indent=1))


if __name__ == "__main__":
    main()
