"""Items for the hand check of "at a marking" labels on the review form (task D, added on 2026-12-07).

Population: the people stage 2 labelled COMPLIANT (crossed at a zebra crossing, signal or crossing sign) in the
segments the country tables count, each segment once: the population of task A (make_validation_sample.py) with
the other label.

Strata: the 67 countries ordered by s, the share of audited street windows without a crossing facility from the
audit model of the main tables (column no_facility of docs/audit_by_country.csv; ties by country name): ranks 1 to
22 (most provision), 23 to 44 and 45 to 67 (least provision).

Sample (seed 0): 60 people per stratum. Every country of the stratum gets two; the rest of the 60 go one each to
countries drawn at random in the stratum. A country with fewer people than its allocation gives all it has, and
its shortfall goes one by one to other countries of the stratum with people left, drawn at random. Within a
country, people come from different segments as long as the country has enough segments. The order on the form
is a fixed random order of all 180.

The form shows the same material as task A: the six evidence frames (person boxed), the close-up of the middle
frame and the path of the feet, and a clip cut by spike/review_clips.py; it asks the same two questions. The
stage-2 label and the stratum never go to the form: the served sample.csv has only the item id, country and
locality.

Writes:
  <form data>/marking/sample.csv     claim_id, country, locality                      served
  <form data>/marking/img/<id>_<k>.jpg  the eight stills (where the evidence folder is local)
  <private>/marking_sample.csv       the full item list: id, stratum, rank, s, country, continent, locality,
                                     machine, run, video_key, person_id, labels in the country, allocation
  <private>/marking_allocation.csv   per country: stratum, rank, s, labels available, segments, allocated, drawn
  <private>/marking_clips.csv        the clip list for spike/review_clips.py (claims columns) and
                                     spike/marking_stills.py (also the crossing event, frames and method)
  <private>/missing_evidence.txt     evidence folders of sampled people that are not in the local copies

    python3 scripts/review/make_marking_check.py ~/crowd-jaywalking-results \
        --summaries paper_data/stats/summary_*.json --countries docs/audit_by_country.csv \
        --form-data <folder> --private ~/crowd-jaywalking-results/marking_check
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path, PureWindowsPath

MACHINE_ORDER = ["spike", "spark", "wsl5090"]
STRATA = ((1, 22), (23, 44), (45, 67))
PER_STRATUM = 60
BASE = 2


def people(root: Path, runs: set[str], keys: set[str], wanted: str = "COMPLIANT") -> list[dict]:
    """Every person with stage 2's label `wanted` in the counted segments, each segment once (as in task A)."""
    found, seen = [], set()
    for machine in MACHINE_ORDER:
        for run in sorted(p for p in (root / machine).glob("*") if (p / "details").is_dir() and p.name in runs):
            for path in sorted((run / "details").glob("*.json")):
                payload = json.loads(path.read_text(encoding="utf-8"))
                key = payload["video_key"]
                if key in seen or key not in keys:
                    continue
                seen.add(key)
                video_path = payload["result"]["video_path"]
                stem = (PureWindowsPath(video_path) if "\\" in video_path else Path(video_path)).stem
                segment = payload.get("segment", {})
                meta = segment.get("metadata", {})
                for person in payload["result"]["person_decisions"]:
                    if person["label"] != wanted:
                        continue
                    event = person.get("event") or {}
                    found.append({"machine": machine, "run": run.name, "video_key": key, "stem": stem,
                                  "person_id": person["person_id"], "country": meta.get("country", ""),
                                  "continent": meta.get("continent", "Unknown"), "locality": meta.get("locality", ""),
                                  "video_id": segment.get("video_id", ""),
                                  "segment_start": segment.get("start_second", ""), "fps": payload.get("fps", ""),
                                  "track_start_frame": event.get("start_frame", ""),
                                  "track_end_frame": event.get("end_frame", ""),
                                  "transition_start_frame": event.get("transition_start_frame", ""),
                                  "event": json.dumps(event, sort_keys=True),
                                  "output_frames": (payload.get("trim") or {}).get("output_frames", ""),
                                  "crossing_method": payload.get("crossing_method", "")})
    return found


def strata(countries_csv: Path) -> list[dict]:
    """The countries with rank (1 = lowest s, most provision), s and stratum (1 to 3)."""
    with countries_csv.open(encoding="utf-8", newline="") as handle:
        rows = [(float(r["no_facility"]), r["country"]) for r in csv.DictReader(handle)]
    rows.sort()
    if len(rows) != STRATA[-1][1]:
        raise SystemExit(f"expected {STRATA[-1][1]} countries, found {len(rows)}")
    out = []
    for rank, (share, country) in enumerate(rows, start=1):
        stratum = next(k for k, (lo, hi) in enumerate(STRATA, start=1) if lo <= rank <= hi)
        out.append({"country": country, "rank": rank, "s": share, "stratum": stratum})
    return out


def allocate(countries: list[str], available: dict[str, int], rng: random.Random) -> dict[str, int]:
    """Two per country, the rest one each to countries drawn at random; shortfalls moved at random."""
    alloc = {c: BASE for c in countries}
    extra = PER_STRATUM - BASE * len(countries)
    for c in rng.sample(countries, extra):
        alloc[c] += 1
    short = sum(max(0, alloc[c] - available.get(c, 0)) for c in countries)
    alloc = {c: min(alloc[c], available.get(c, 0)) for c in countries}
    while short > 0:
        open_ = [c for c in countries if available.get(c, 0) > alloc[c]]
        if not open_:
            break  # the stratum has fewer than PER_STRATUM people in all
        for c in rng.sample(open_, len(open_)):
            if short == 0:
                break
            alloc[c] += 1
            short -= 1
    return alloc


def draw(group: list[dict], k: int, rng: random.Random) -> list[dict]:
    """k people at random, at most one per segment while there are unused segments."""
    order = rng.sample(group, len(group))
    chosen, used = [], set()
    for person in order:
        if len(chosen) < k and person["video_key"] not in used:
            chosen.append(person)
            used.add(person["video_key"])
    for person in order:
        if len(chosen) < k and person not in chosen:
            chosen.append(person)
    return chosen


def evidence_folder(root: Path, person: dict) -> Path | None:
    base = root / person["machine"] / person["run"] / "evidence" / person["stem"]
    return next(iter(sorted(base.glob(f"person_{person['person_id']}_transition_*"))), None)


def stills(folder: Path | None) -> list[Path]:
    """The eight pictures task A shows: six context frames, the middle frame's close-up and the path of the feet."""
    frames = sorted(folder.glob("frame_*_context.jpg")) if folder else []
    if not frames:
        return []
    middle = frames[len(frames) // 2].name.replace("_context", "_focus")
    trajectory = frames[-1].name.replace("_context", "_trajectory")
    return [folder / name for name in [f.name for f in frames] + [middle, trajectory]]


def write(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path, help="folder with spike/, spark/ and wsl5090/ result copies")
    parser.add_argument("--summaries", nargs="+", type=Path, required=True,
                        help="the run summaries of the country tables: only their runs and segments are drawn")
    parser.add_argument("--countries", type=Path, default=Path("docs/audit_by_country.csv"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--form-data", type=Path, required=True, help="the form's data folder (marking/ is made)")
    parser.add_argument("--private", type=Path, required=True, help="folder for the files that are never served")
    arguments = parser.parse_args()

    runs, keys = set(), set()
    for path in arguments.summaries:
        part = json.loads(path.read_text(encoding="utf-8"))
        runs.update(part["failed_by_run"])
        keys.update(s["video_key"] for s in part["segments"])
    pool = people(arguments.root, runs, keys)
    by_country = defaultdict(list)
    for person in pool:
        by_country[person["country"]].append(person)
    ranks = strata(arguments.countries)
    unknown = sorted(set(by_country) - {r["country"] for r in ranks})
    if unknown:
        print(f"people in countries outside the 67 (not drawn): {unknown}")

    rng = random.Random(arguments.seed)
    sample, allocation = [], []
    for stratum in range(1, len(STRATA) + 1):
        members = [r for r in ranks if r["stratum"] == stratum]
        names = [r["country"] for r in members]
        available = {c: len(by_country.get(c, [])) for c in names}
        alloc = allocate(names, available, rng)
        for r in members:
            c = r["country"]
            group = sorted(by_country.get(c, []), key=lambda p: (p["video_key"], int(p["person_id"])))
            chosen = draw(group, alloc[c], rng)
            allocation.append({"stratum": stratum, "rank": r["rank"], "s": r["s"], "country": c,
                               "labels_available": available[c],
                               "segments_available": len({p["video_key"] for p in group}),
                               "allocated": alloc[c], "drawn": len(chosen),
                               "segments_drawn": len({p["video_key"] for p in chosen})})
            for p in chosen:
                sample.append({**p, "stratum": stratum, "rank": r["rank"], "s": r["s"],
                               "labels_in_country": available[c], "allocated": alloc[c]})
    rng.shuffle(sample)

    served = arguments.form_data / "marking"
    images = served / "img"
    images.mkdir(parents=True, exist_ok=True)
    arguments.private.mkdir(parents=True, exist_ok=True)
    rows, served_rows, clips, missing = [], [], [], []
    with_stills = 0
    for number, p in enumerate(sample, start=1):
        item = f"d{number:03d}"
        pictures = stills(evidence_folder(arguments.root, p))
        if len(pictures) == 8 and all(f.is_file() for f in pictures):
            for k, source in enumerate(pictures):
                shutil.copyfile(source, images / f"{item}_{k}.jpg")
            with_stills += 1
        else:
            missing.append(f"{p['machine']}/{p['run']}/evidence/{p['stem']}/person_{p['person_id']}_transition_*")
        rows.append({"claim_id": item, "stratum": p["stratum"], "rank": p["rank"], "s": p["s"],
                     "continent": p["continent"], "country": p["country"], "locality": p["locality"],
                     "machine": p["machine"], "run": p["run"], "video_key": p["video_key"],
                     "person_id": p["person_id"], "labels_in_country": p["labels_in_country"],
                     "allocated": p["allocated"], "stills": int(len(pictures) == 8)})
        served_rows.append({"claim_id": item, "country": p["country"], "locality": p["locality"]})
        clips.append({"claim_id": item, "video_id": p["video_id"], "segment_start": p["segment_start"],
                      "fps": p["fps"], "person_id": p["person_id"], "track_start_frame": p["track_start_frame"],
                      "track_end_frame": p["track_end_frame"],
                      "transition_start_frame": p["transition_start_frame"], "event": p["event"],
                      "output_frames": p["output_frames"], "crossing_method": p["crossing_method"]})
    write(served / "sample.csv", served_rows)
    write(arguments.private / "marking_sample.csv", rows)
    write(arguments.private / "marking_allocation.csv", allocation)
    write(arguments.private / "marking_clips.csv", clips)
    (arguments.private / "missing_evidence.txt").write_text("".join(m + "\n" for m in missing), encoding="utf-8")
    for stratum in range(1, len(STRATA) + 1):
        part = [a for a in allocation if a["stratum"] == stratum]
        print(f"stratum {stratum}: {len(part)} countries, {sum(a['labels_available'] for a in part)} labels, "
              f"{sum(a['drawn'] for a in part)} drawn")
    print(f"{len(pool)} COMPLIANT people in {len(by_country)} countries; {len(rows)} items, {with_stills} with "
          f"local stills, {len(missing)} without")


if __name__ == "__main__":
    main()
