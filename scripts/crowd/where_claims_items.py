"""Item list for coding the hand check's claims with the request of spike/where_prompt.py.

The claims (scripts/crowd/make_validation_sample.py's sample.csv: claim_id, machine, run, video_key, person_id) get
the kept context frames of the evidence folder that the validation sample shows (make_validation_sample's
evidence_folder: the first person_<id>_transition_* folder of the claim's video), in frame-number order, as paths
relative to the results folder. Only item ids and picture paths are written; no answer of any reviewer is read.

    uv run --no-project -p 3.12 python scripts/crowd/where_claims_items.py OUT.csv
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from make_validation_sample import evidence_folder  # noqa: E402

HOME = Path.home() / "crowd-jaywalking-results"


def frames_of(root: Path, claim: dict) -> list[str]:
    folder = evidence_folder(root, {**claim, "stem": claim["video_key"]})
    if folder is None:
        return []
    found = sorted(folder.glob("frame_*_context.jpg"), key=lambda p: int(re.search(r"frame_(\d+)_", p.name).group(1)))
    return [str(p.relative_to(root)) for p in found]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("--claims", type=Path, default=HOME / "validation/sample.csv")
    parser.add_argument("--root", type=Path, default=HOME)
    args = parser.parse_args()
    with args.claims.open(encoding="utf-8", newline="") as handle:
        claims = list(csv.DictReader(handle))
    rows = [{"item_id": c["claim_id"], "frames": ";".join(frames_of(args.root, c))} for c in claims]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["item_id", "frames"])
        writer.writeheader()
        writer.writerows(rows)
    counts = [len(r["frames"].split(";")) if r["frames"] else 0 for r in rows]
    spread = ", ".join(f"{n}: {counts.count(n)}" for n in sorted(set(counts)))
    print(f"{len(rows)} claims; frames per claim: {spread}")


if __name__ == "__main__":
    main()
