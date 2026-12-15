"""Fail if a segment of configs/excluded_segments.csv (or one of its audit windows) reached a derived table.

Scans every .csv, .json and .tex file under the given folders for the excluded video keys and exits with status 1,
listing the files, if any appears. Run after the analyses:

    python3 scripts/crowd/check_exclusions.py docs <analysis output folders> ~/crowd-jaywalking-results/release_4tu
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from exclusions import excluded_keys  # noqa: E402

SUFFIXES = {".csv", ".json", ".tex", ".txt"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--skip", nargs="*", default=[], help="file names to leave out (inputs, not derived tables)")
    args = parser.parse_args()
    keys = excluded_keys()
    hits, scanned = {}, 0
    for folder in args.folders:
        files = [folder] if folder.is_file() else sorted(p for p in folder.rglob("*") if p.suffix in SUFFIXES)
        for path in files:
            if path.name in args.skip:
                continue
            scanned += 1
            text = path.read_text(encoding="utf-8", errors="replace")
            found = {k for k in keys if k in text}
            if found:
                hits[path] = found
    for path, found in hits.items():
        print(f"{path}: {len(found)} excluded segment(s), e.g. {sorted(found)[0]}")
    print(f"scanned {scanned} files, {len(hits)} with an excluded segment")
    sys.exit(1 if hits else 0)


if __name__ == "__main__":
    main()
