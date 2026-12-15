"""Sample of unmarked crossings for coding where they happen (junction, lanes, road or not), and a pilot set.

Frame: the rows of the data release's crossings.csv labelled JAYWALKING (unmarked crossings), checked by the
file's sha256 prefix and the row count before anything is drawn.

Sample: within each country (alphabetical), the rows sorted by machine, run, video_key and person_id (as an
integer); one numpy Generator (PCG64, seed 20261210) for all countries in that order; a country with more than
CAP rows gets the first CAP of rng.permutation(N_c), sorted back into row order; a country with CAP or fewer keeps
all its rows (no draw, the generator is not advanced). Weight N_c / n_c for pooled shares; World Bank income group
from the country measures table.

Pilot: unmarked crossings outside the sample whose kept pictures (context frames) are on this computer, sorted
by the same key; the first PILOT of a numpy Generator (seed 20261211) permutation, sorted back. Used only to try
the wordings; never part of the sample.

JAAD split: its 346 videos in a development and a test half (seed 20261210), see jaad_split.

    uv run --with numpy python scripts/crowd/where_sample.py --output-dir work/where_sample
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HOME = Path.home() / "crowd-jaywalking-results"
REPO = Path(__file__).resolve().parents[2]
FRAME_SHA_PREFIX = "679805378495d1c5"
FRAME_ROWS = 7984
SAMPLE_SEED = 20261210
PILOT_SEED = 20261211
CAP = 30
PILOT = 40
MACHINES = ("spark", "spike", "wsl5090")
KEY = ("machine", "run", "video_key", "person_id")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def crossing_id(row: dict) -> str:
    return "/".join(str(row[k]) for k in KEY)


def sort_key(row: dict) -> tuple:
    return row["machine"], row["run"], row["video_key"], int(row["person_id"])


def unmarked_rows(path: Path, sha_prefix: str = FRAME_SHA_PREFIX, expected: int = FRAME_ROWS) -> list[dict]:
    """The frame: unmarked rows of crossings.csv, after checking the file's hash and the row count."""
    found = sha256(path)
    if not found.startswith(sha_prefix):
        raise SystemExit(f"frame hash {found[:16]} differs from {sha_prefix}")
    with path.open(encoding="utf-8", newline="") as handle:
        rows = [r for r in csv.DictReader(handle) if r["jaywalking_label"] == "JAYWALKING"]
    if len(rows) != expected:
        raise SystemExit(f"{len(rows)} unmarked rows, expected {expected}")
    if len({crossing_id(r) for r in rows}) != len(rows):
        raise SystemExit("crossing key is not unique")
    return rows


def draw_sample(rows: list[dict], seed: int = SAMPLE_SEED, cap: int = CAP) -> list[dict]:
    """Up to `cap` rows per country, simple random within the country; adds N_c, n_c, weight and rank."""
    by_country: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_country[row["country"]].append(row)
    rng = np.random.Generator(np.random.PCG64(seed))
    out = []
    for country in sorted(by_country):
        group = sorted(by_country[country], key=sort_key)
        n_all = len(group)
        if n_all > cap:
            chosen = sorted(int(i) for i in rng.permutation(n_all)[:cap])
        else:
            chosen = list(range(n_all))
        for rank, i in enumerate(chosen, start=1):
            out.append({**group[i], "crossing_id": crossing_id(group[i]), "N_c": n_all, "n_c": len(chosen),
                        "weight": n_all / len(chosen), "rank_in_country": rank})
    return out


def local_pictures(results: Path = HOME, machines=MACHINES) -> dict[str, list[Path]]:
    """crossing id -> its context frames on this computer, in time (frame number) order, over all its folders."""
    found: dict[str, list[Path]] = defaultdict(list)
    for machine in machines:
        for folder in sorted(results.glob(f"{machine}/*/evidence/*/person_*_transition_*")):
            run, video_key, name = folder.parts[-4], folder.parts[-2], folder.name
            pid = re.match(r"person_(-?\d+)_", name).group(1)
            found[f"{machine}/{run}/{video_key}/{pid}"].extend(folder.glob("frame_*_context.jpg"))
    return {k: sorted(v, key=lambda p: int(re.search(r"frame_(\d+)_", p.name).group(1)))
            for k, v in found.items() if v}


def draw_pilot(rows: list[dict], sample_ids: set[str], pictured: set[str], seed: int = PILOT_SEED,
               size: int = PILOT) -> list[dict]:
    pool = sorted((r for r in rows if crossing_id(r) not in sample_ids and crossing_id(r) in pictured),
                  key=sort_key)
    rng = np.random.Generator(np.random.PCG64(seed))
    chosen = sorted(int(i) for i in rng.permutation(len(pool))[:size])
    return [{**pool[i], "crossing_id": crossing_id(pool[i])} for i in chosen]


def jaad_split(n_videos: int = 346, seed: int = SAMPLE_SEED) -> list[dict]:
    """JAAD's videos (video_0001 ... video_0346) in two halves: the first half of a seeded permutation is the
    development half, the rest the test half."""
    order = np.random.Generator(np.random.PCG64(seed)).permutation(n_videos)
    dev = {int(i) for i in order[: n_videos // 2]}
    return [{"video": f"video_{i + 1:04d}", "half": "development" if i in dev else "test"} for i in range(n_videos)]


def income_groups(path: Path) -> dict[str, str]:
    with path.open(encoding="utf-8", newline="") as handle:
        return {r["country"]: r["wb_income_group"] for r in csv.DictReader(handle)}


FIELDS = ["crossing_id", "country", "iso3", "wb_income_group", "N_c", "n_c", "weight", "rank_in_country",
          "machine", "run", "video_key", "video_id", "person_id", "city", "state", "start_second",
          "transition_start_frame", "transition_end_frame", "track_start_frame", "track_end_frame"]


def write(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--crossings", type=Path, default=HOME / "release_4tu" / "crossings.csv")
    parser.add_argument("--measures", type=Path, default=REPO / "work/country_measures/country_measures.csv")
    parser.add_argument("--results", type=Path, default=HOME)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows = unmarked_rows(args.crossings)
    income = income_groups(args.measures)
    sample = draw_sample(rows)
    for row in sample:
        row["wb_income_group"] = income.get(row["country"], "")
    small = sum(1 for c, n in Counter(r["country"] for r in rows).items() if n <= CAP)
    print(f"frame {len(rows)} unmarked rows, {len({r['country'] for r in rows})} countries; "
          f"sample {len(sample)} in {len({r['country'] for r in sample})} countries ({small} kept whole); "
          f"without income group: {sorted({r['country'] for r in sample if not r['wb_income_group']})}")
    write(args.output_dir / "sample.csv", sample, FIELDS)

    pictures = local_pictures(args.results)
    pilot = draw_pilot(rows, {r["crossing_id"] for r in sample}, set(pictures))
    for i, row in enumerate(pilot, start=1):
        row["item_id"] = f"pilot_{i:02d}"
        row["wb_income_group"] = income.get(row["country"], "")
        row["context_frames"] = len(pictures[row["crossing_id"]])
        row["frames"] = ";".join(str(p.relative_to(args.results)) for p in pictures[row["crossing_id"]])
    write(args.output_dir / "pilot.csv", pilot,
          ["item_id", "crossing_id", "country", "iso3", "wb_income_group", "machine", "run", "video_key",
           "video_id", "person_id", "transition_start_frame", "transition_end_frame", "context_frames", "frames"])
    write(args.output_dir / "jaad_split.csv", jaad_split(), ["video", "half"])
    print(f"pilot {len(pilot)} from {sum(1 for r in rows if crossing_id(r) in pictures)} pictured unmarked rows, "
          f"{len({r['country'] for r in pilot})} countries")


if __name__ == "__main__":
    main()
