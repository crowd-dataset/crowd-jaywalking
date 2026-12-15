"""Where the kept pictures (context frames) of the sampled crossings are: this computer, the Spike volume, wsl5090.

Inputs: the sample (where_sample.py) and listings of the kept person folders made on each machine, one line per
folder, "<run>/evidence/<video_key>/person_<id>_transition_<a>_<b> <number of context frames>" (Spike:
spike/where_listing.sh; wsl5090: the same loop over the runs in its results folder). Folders on this computer are
found directly. A crossing is matched by machine, run, video_key and person_id; a listing is used only for the
machine that ran the crossing. Source order when several hold it: this computer, then the machine's own copy.

Writes pictures.csv (per sampled crossing: sources, context frames there, chosen source), pictures_by_country.csv
(crossings per country and source) and pictures_missing.csv (sampled crossings with pictures nowhere).

    uv run --with numpy python scripts/crowd/where_pictures.py --output-dir work/where_sample \
        --listing spike=work/where_sample/listings/spike_evidence.txt \
        --listing wsl5090=work/where_sample/listings/wsl5090_evidence.txt
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from where_sample import HOME, local_pictures, write  # noqa: E402


def read_listing(path: Path, machine: str) -> dict[str, int]:
    """crossing id -> context frames, from a listing of one machine's kept person folders."""
    out: dict[str, int] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        folder, count = line.rsplit(" ", 1)
        run, _, video_key, name = folder.split("/")[-4:]
        match = re.match(r"person_(-?\d+)_transition_", name)
        if match:
            key = f"{machine}/{run}/{video_key}/{match.group(1)}"
            out[key] = max(out.get(key, 0), int(count))
    return out


def locate(sample: list[dict], local: dict[str, int], listings: dict[str, dict[str, int]]) -> list[dict]:
    rows = []
    for row in sample:
        cid, machine = row["crossing_id"], row["machine"]
        on_laptop = local.get(cid, 0)
        remote = listings.get(machine, {}).get(cid, 0)
        source = "laptop" if on_laptop else (f"on_{machine}" if remote else "missing")
        rows.append({"crossing_id": cid, "country": row["country"], "wb_income_group": row["wb_income_group"],
                     "machine": machine, "run": row["run"], "laptop_frames": on_laptop,
                     "machine_frames": remote if machine in listings else "", "source": source,
                     "frames": on_laptop or remote})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--results", type=Path, default=HOME)
    parser.add_argument("--listing", action="append", default=[], help="machine=path")
    args = parser.parse_args()
    with (args.output_dir / "sample.csv").open(encoding="utf-8", newline="") as handle:
        sample = list(csv.DictReader(handle))
    local = {k: len(v) for k, v in local_pictures(args.results).items()}
    listings = {}
    for item in args.listing:
        machine, path = item.split("=", 1)
        listings[machine] = read_listing(Path(path), machine)
    rows = locate(sample, local, listings)
    write(args.output_dir / "pictures.csv", rows, list(rows[0]))
    missing = [r for r in rows if r["source"] == "missing"]
    write(args.output_dir / "pictures_missing.csv", missing, list(rows[0]))
    by = defaultdict(Counter)
    for r in rows:
        by[r["country"]][r["source"]] += 1
    sources = sorted({r["source"] for r in rows})
    table = [{"country": c, "sampled": sum(by[c].values()), **{s: by[c][s] for s in sources}} for c in sorted(by)]
    write(args.output_dir / "pictures_by_country.csv", table, ["country", "sampled", *sources])
    print(dict(Counter(r["source"] for r in rows)), "frames:", dict(Counter(r["frames"] for r in rows)))
    print("missing by run:", dict(Counter(f"{r['machine']}/{r['run']}" for r in missing)))


if __name__ == "__main__":
    main()
