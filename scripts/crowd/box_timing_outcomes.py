"""What the correction of the detection files' timing did, as tables.

  box_timing_outcomes.csv   segments measured, by fault and outcome: corrected
                            (configs/box_timing_corrected_labels.csv), left out (configs/box_timing_left_out.csv),
                            otherwise the decision of the measurement ("O passes": the stored pairing is right;
                            "too few rows": no usable box row)
  left_out_reasons.csv      the segments left out, by reason

The measurement itself (align_segments.csv of scripts/crowd/retime.py and its jobs) needs the videos and is an input;
segments left out that it does not hold could not be read (all at a non-standard frame rate).

    python3 scripts/crowd/box_timing_outcomes.py --measured work/retiming/align_full/align_segments.csv \\
        --output-dir OUT
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

CONFIGS = Path(__file__).resolve().parents[2] / "configs"
FAULT = {"offset": "offset only", "both": "both", "irregular": "non-standard rate only"}
OUTCOMES = ["corrected", "stored pairing right", "no usable box row", "left out"]
DECISION = {"O passes": "stored pairing right", "too few rows": "no usable box row"}


def rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as h:
        return list(csv.DictReader(h))


def outcomes(measured: list[dict], left: set[str], corrected: set[str]) -> Counter:
    """{(fault, outcome): segments}."""
    count: Counter = Counter()
    seen = set()
    for r in measured:
        if not r["route"]:
            continue
        k = r["video_key"]
        seen.add(k)
        out = "left out" if k in left else "corrected" if k in corrected else DECISION.get(r["decision"])
        if out is None:
            raise SystemExit(f"{k}: decision {r['decision']} with no outcome in the configs")
        count[FAULT[r["route"]], out] += 1
    count["non-standard rate only", "left out"] += len(left - seen)
    return count


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--measured", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    a = p.parse_args()
    left = rows(CONFIGS / "box_timing_left_out.csv")
    corrected = rows(CONFIGS / "box_timing_corrected_labels.csv")
    count = outcomes(rows(a.measured), {r["video_key"] for r in left}, {r["video_key"] for r in corrected})
    a.output_dir.mkdir(parents=True, exist_ok=True)
    with (a.output_dir / "box_timing_outcomes.csv").open("w", newline="", encoding="utf-8") as h:
        w = csv.writer(h)
        w.writerow(["fault", *OUTCOMES, "segments"])
        for f in [*FAULT.values(), "all"]:
            vals = [sum(v for (g, o), v in count.items() if o == out and f in (g, "all")) for out in OUTCOMES]
            w.writerow([f, *vals, sum(vals)])
            print(f, dict(zip(OUTCOMES, vals)), sum(vals))
    with (a.output_dir / "left_out_reasons.csv").open("w", newline="", encoding="utf-8") as h:
        w = csv.writer(h)
        w.writerow(["reason", "segments"])
        w.writerows(Counter(r["reason"] for r in left).most_common())


if __name__ == "__main__":
    main()
