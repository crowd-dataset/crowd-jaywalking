"""Put the redrawn pictures of sampled crossings (spike/marking_stills.py, by time) beside the kept ones.

The redraw job writes, per item wNNN, stills/wNNN_<k>.jpg: the context frames in time order (1280x720), then the
close-up (a crop, another size) and the path of the feet (full size), as the evidence folders hold them. Here the
context frames are copied (never moved, never over an existing file) into the layout of the kept pictures,
<sample_frames>/<machine>/<run>/evidence/<video_key>/person_<id>_transition_<a>_<b>/frame_<f>_context.jpg, so that
the coding job treats them as it treats the kept ones. Context frames = the leading run of pictures of the first
picture's size, without the last picture when the run reaches the end (then there is no close-up and the last is
the path). Their frame numbers f are those the evidence builder asks for (positions 0, 0.2, ..., 1 of the transition
+- 0.5 s, scripts/core/method.py), spread evenly when fewer pictures were kept: approximate (the builder takes the
nearest tracked frame), used only for the clip length the street audit's prompt states.

Writes in OUT: main_sample_items.csv and audit_prompt_300.csv (the redrawn rows only, folder filled, same columns as
work/where_sample), missing.csv (item, crossing, reason), and prints a summary line ASSEMBLE n_ok n_missing
n_unaccounted (missing without a reason of the redraw job: no stills and not listed as not shown).

    python spike/where_redraw_assemble.py REDRAW_DIR SAMPLE_FRAMES BUNDLE_DIR OUT
      BUNDLE_DIR holds items_key.csv, time_claims.csv, main_sample_items.csv, audit_prompt_300.csv
"""

from __future__ import annotations

import csv
import json
import shutil
import sys
from pathlib import Path

from PIL import Image

POSITIONS = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]  # scripts/core/method.py, evidence_sample_positions
CONTEXT_SECONDS = 0.5                        # evidence_context_seconds


def read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def context_pictures(stills: list[Path]) -> list[Path]:
    if not stills:
        return []
    sizes = [Image.open(p).size for p in stills]
    n = 0
    while n < len(stills) and sizes[n] == sizes[0]:
        n += 1
    return stills[: n - 1] if n == len(stills) else stills[:n]


def frame_numbers(event: dict, fps: float, n: int) -> list[int]:
    margin = int(round(CONTEXT_SECONDS * fps))
    start = max(event["start_frame"], event["transition_start_frame"] - margin)
    end = min(event["end_frame"], event["transition_end_frame"] + margin)
    positions = POSITIONS if n == len(POSITIONS) else [k / max(1, n - 1) for k in range(n)]
    numbers = [int(round(start + p * (end - start))) for p in positions]
    for k in range(1, n):  # strictly increasing names
        numbers[k] = max(numbers[k], numbers[k - 1] + 1)
    return numbers


def main() -> None:
    redraw, frames_root, bundle, out = (Path(a) for a in sys.argv[1:5])
    out.mkdir(parents=True, exist_ok=True)
    key = {r["item_id"]: r["crossing_id"] for r in read(bundle / "items_key.csv")}
    claims = {r["claim_id"]: r for r in read(bundle / "time_claims.csv")}
    not_shown = {}
    for path in redraw.glob("time*/not_shown.csv"):
        not_shown.update({r["claim_id"]: r["reason"] for r in read(path)})
    sample = read(bundle / "main_sample_items.csv")
    fields = list(sample[0])
    by_crossing = {r["crossing_id"]: r for r in sample}
    rows, missing, folders = [], [], {}
    for item, crossing in sorted(key.items()):
        stills = sorted(redraw.glob(f"time*/stills/{item}_*.jpg"), key=lambda p: int(p.stem.rsplit("_", 1)[1]))
        pictures = context_pictures(stills)
        if len(pictures) < 3:
            reason = not_shown.get(item, "")
            missing.append({"item": item, "crossing_id": crossing, "reason": reason or "no stills (unaccounted)"})
            continue
        machine, run, video_key, person = crossing.split("/")
        claim = claims[item]
        event = json.loads(claim["event"])
        folder = (f"{machine}/{run}/evidence/{video_key}/person_{person}_transition_"
                  f"{event['transition_start_frame']}_{event['transition_end_frame']}")
        target = frames_root / folder
        target.mkdir(parents=True, exist_ok=True)
        for picture, number in zip(pictures, frame_numbers(event, float(claim["fps"]), len(pictures))):
            destination = target / f"frame_{number}_context.jpg"
            if destination.exists():
                if destination.read_bytes() != picture.read_bytes():
                    sys.exit(f"{destination} exists with other content: not overwritten")
                continue
            shutil.copyfile(picture, destination)
        found = len(list(target.glob("frame_*_context.jpg")))
        if found != len(pictures):
            sys.exit(f"{folder}: {found} pictures, expected {len(pictures)}")
        row = dict(by_crossing[crossing])
        row.update({"folder": folder, "expected_frames": str(len(pictures)), "fps": claim["fps"]})
        rows.append(row)
        folders[crossing] = row
    write(out / "main_sample_items.csv", rows, fields)
    audit = read(bundle / "audit_prompt_300.csv")
    audit_rows = []
    for r in audit:
        if r["crossing_id"] in folders and not r["folder"]:
            audit_rows.append({**r, "folder": folders[r["crossing_id"]]["folder"],
                               "expected_frames": folders[r["crossing_id"]]["expected_frames"],
                               "fps": folders[r["crossing_id"]]["fps"]})
    write(out / "audit_prompt_300.csv", audit_rows, list(audit[0]))
    write(out / "missing.csv", missing, ["item", "crossing_id", "reason"])
    unaccounted = sum(m["reason"] == "no stills (unaccounted)" for m in missing)
    print(f"ASSEMBLE {len(rows)} {len(missing)} {unaccounted}; audit-prompt items {len(audit_rows)}", flush=True)


if __name__ == "__main__":
    main()
