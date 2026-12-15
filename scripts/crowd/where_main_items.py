"""Item lists of the main coding of where people cross: the whole sample and the 300 for the audit's own prompt.

main_sample_items.csv: one row per sampled crossing in sample.csv order, item_id s0001..s1785, its assembled picture
folder on Spike (sample_frames_manifest.csv of where_manifest.py; empty while it waits for the redraw, with the
redraw item id), the expected context frames and the run's frame rate (results_all.pkl details).
audit_prompt_300.csv: 300 of those rows, the first 300 of a numpy PCG64(20261213) permutation of the 1,785 in
sample.csv order, kept in that order; rows without pictures wait for the redraw.

    uv run --no-project -p 3.12 --with 'pandas>=3' --with numpy python scripts/crowd/where_main_items.py \
        work/where_sample
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

HOME = Path.home() / "crowd-jaywalking-results"
AUDIT_SEED, AUDIT_N = 20261213, 300


def write(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    d = Path(sys.argv[1])
    sample = list(csv.DictReader((d / "sample.csv").open(encoding="utf-8")))
    manifest = {r["crossing_id"]: r for r in csv.DictReader((d / "sample_frames_manifest.csv").open())}
    redraw = {r["crossing_id"]: r["item_id"] for r in csv.DictReader((d / "redraw/items_key.csv").open())}
    from exclusions import load_results
    details = load_results(HOME / "results_all.pkl")["details"]
    rows = []
    for n, r in enumerate(sample, start=1):
        m = manifest.get(r["crossing_id"])
        rows.append({"item_id": f"s{n:04d}", "crossing_id": r["crossing_id"], "folder": m["folder"] if m else "",
                     "expected_frames": m["expected_frames"] if m else 0,
                     "redraw_item": redraw.get(r["crossing_id"], ""),
                     "fps": details[(r["machine"], r["run"], r["video_key"])]["fps"]})
    write(d / "main_sample_items.csv", rows)
    order = np.random.Generator(np.random.PCG64(AUDIT_SEED)).permutation(len(rows))[:AUDIT_N]
    pick = [rows[i] for i in sorted(int(i) for i in order)]
    write(d / "audit_prompt_300.csv", pick)
    print(len(rows), "items,", sum(1 for r in rows if r["folder"]), "with pictures;", len(pick),
          "for the audit prompt,", sum(1 for r in pick if not r["folder"]), "of them wait for the redraw")


if __name__ == "__main__":
    main()
