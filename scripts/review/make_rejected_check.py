"""Items for the hand check of the crossing candidates that stage 2 did not label as unmarked crossings (task E of the
review form, "Crossings the model did not count", added on 2026-12-23).

Population: the stage-1 crossing candidates of the final counted data (exclusions.state()["people"] with the rules
of configs/final_rules.json in force, passed once more through exclusions.drop_excluded) whose current label is not
JAYWALKING. Rejection label (the label as the analysis counts it):

  not_crossing   NOT_EVALUATED (the crossing check answered no) and REJECTED: the "rejected by the VLM" column
  COMPLIANT      judged as crossing at a zebra, signal or crossing sign
  UNCERTAIN      left undecided by stage 2

People already on the form are left out: the claims of task A (claims/sample.csv; task C is a subset) and the people
drawn for task D (marking/marking_sample.csv), matched by segment and person id.

Strata: the third of the country by the share of audited street windows with a crossing facility, 1 - s of the main
audit model's country table (A1_countries_qwen.csv; scripts/review/hand_check.py thirds(): low, middle, high) x the
rejection label. The third by the second audit model's table (Gemma) is recorded with each item as well.

Allocation (PER_THIRD, the default since 2026-12-23): per third 60 not_crossing, 20 COMPLIANT and 20 UNCERTAIN
(300 in all; all of a cell when it has fewer). The crossing check's misses are the part no other task measures; the
label error of COMPLIANT is task D's. Weight of an item: N_h / n_h.
With --proportional (the first draw, seed 20261223, replaced on 2026-12-23 before any item was on the form or any
answer existed, because two thirds of it were COMPLIANT): every non-empty cell gets at least FLOOR items, the rest
of TOTAL in proportion to N_h among the cells above the floor (largest remainders, repeated until none is below).

Draw (seed SEED): each cell's people in a seeded random order. Walking that order, a person is taken when the run's
details give their crossing event and their boxes can be placed in the current box files (scripts/crowd/
box_parts.py place(): status same or later_part; withdrawn, in_cut and no_rate are skipped and counted: the media
job could not show them). The first n_h taken are the sample; the next RESERVE_SHARE x n_h (at least RESERVE_MIN) are
reserves, used in their order when an item's clip or pictures cannot be made or the box-alignment check finds its
box off the person (verdict displaced or no box), so that each cell keeps n_h items.

Writes (--private, never served):
  rejected_sample.csv       every drawn person: item id, role (sample / reserve), order in the cell, cell, third
                            (both audit models), label, country, locality, segment, person, N_h, n_h, weight
  rejected_allocation.csv   per cell: N_h, proportional share, n_h, weight, people skipped as not placeable
  rejected_clips.csv        the media list for spike/rejected_media.py (spike/marking_stills.py's columns with the
                            part columns of box_parts.py --annotate)
  rejected_draw.json        seed, inputs and counts
The served list (claim_id, country, locality; no label, no stratum) is written at install time from the items whose
media were made (--served, after the media job): the sample items, and for a failed one the next reserve of its cell.

    uv run --no-project -p 3.12 --with 'pandas>=3' python scripts/review/make_rejected_check.py \\
        --root ~/crowd-jaywalking-results --answers ~/crowd-jaywalking-results/review_final_2026-12-20 \\
        --countries 'RUN/countries/A1_countries_{audit}.csv' --private ~/crowd-jaywalking-results/rejected_check
    ... make_rejected_check.py --served MEDIA_STATUS_CSV --private ~/crowd-jaywalking-results/rejected_check
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path, PureWindowsPath

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent / "crowd"))
sys.path.insert(0, str(HERE))

TOTAL, FLOOR, SEED = 300, 20, 20261224
RESERVE_SHARE, RESERVE_MIN = 0.25, 5  # the first draw had 0.15 and 3
PER_THIRD = {"not_crossing": 60, "COMPLIANT": 20, "UNCERTAIN": 20}
FAILING = ("displaced", "no box")  # verdicts of the alignment check that send an item to its reserve
LABELS = {"NOT_EVALUATED": "not_crossing", "REJECTED": "not_crossing", "COMPLIANT": "COMPLIANT",
          "UNCERTAIN": "UNCERTAIN"}
THIRD_ORDER = ("low", "middle", "high")
LABEL_ORDER = ("not_crossing", "COMPLIANT", "UNCERTAIN")
PLACEABLE = ("same", "later_part")
CLIP_FIELDS = ["claim_id", "video_id", "segment_start", "fps", "person_id", "track_start_frame", "track_end_frame",
               "transition_start_frame", "event", "output_frames", "crossing_method", "video_key", "part_status",
               "status_by", "part_start", "frame_shift", "current_spans"]


# ---------------------------------------------------------------- pure helpers (tested)

def allocate(sizes: dict, total: int = TOTAL, floor: int = FLOOR) -> dict:
    """n_h per cell: at least `floor` (or all of a smaller cell), the rest in proportion to N_h, largest remainders.
    Cells with N_h = 0 get 0. The sum is `total` unless the population is smaller."""
    sizes = {c: int(n) for c, n in sizes.items()}
    if sum(sizes.values()) <= total:
        return dict(sizes)
    fixed = {c: min(n, floor) for c, n in sizes.items() if 0 < n and n * total / sum(sizes.values()) < floor}
    while True:
        free = {c: n for c, n in sizes.items() if n > 0 and c not in fixed}
        left = total - sum(fixed.values())
        mass = sum(free.values())
        share = {c: left * n / mass for c, n in free.items()} if mass else {}
        low = {c for c, v in share.items() if v < floor}
        if not low:
            break
        fixed.update({c: min(sizes[c], floor) for c in low})
    out = {c: 0 for c in sizes}
    out.update(fixed)
    base = {c: math.floor(v) for c, v in share.items()}
    rest = left - sum(base.values())
    for c in sorted(share, key=lambda c: (-(share[c] - base[c]), str(c)))[:rest]:
        base[c] += 1
    for c, v in base.items():  # a cell cannot give more than it has; move the excess to the next largest
        out[c] = min(v, sizes[c])
    short = total - sum(out.values())
    for c in sorted(free, key=lambda c: -sizes[c]):
        if short <= 0:
            break
        add = min(short, sizes[c] - out[c])
        out[c] += add
        short -= add
    return out


def reserves(n: int, share: float = RESERVE_SHARE, least: int = RESERVE_MIN) -> int:
    return max(least, math.ceil(share * n)) if n else 0


def fixed(sizes: dict, per_third: dict = PER_THIRD) -> dict:
    """n_h = the label's number per third, or all of a smaller cell."""
    return {c: min(int(n), per_third.get(c[1], 0)) for c, n in sizes.items()}


def cell_rng(seed: int, cell: tuple) -> random.Random:
    """One generator per cell, so a cell's order does not depend on the other cells."""
    digest = hashlib.sha256(f"{seed}|{'|'.join(map(str, cell))}".encode()).hexdigest()
    return random.Random(int(digest[:16], 16))


def take(order: list, ok, n: int, spare: int) -> tuple[list, list, int]:
    """Walk `order`; the first n people with ok(p) are the sample, the next `spare` the reserves; also the number
    of people skipped (not ok) before the walk stopped."""
    sample, reserve, skipped = [], [], 0
    for p in order:
        if len(sample) == n and len(reserve) == spare:
            break
        if not ok(p):
            skipped += 1
            continue
        (sample if len(sample) < n else reserve).append(p)
    return sample, reserve, skipped


def media_ok(status: str, track_frames: int | None = None) -> str:
    """'ok' when the media job made the clip and pictures and drew the box on at least half of the frames of the
    person's track inside the clip (the clip adds 2 s before and after the track, so with a short track the box is
    on fewer than half of all its frames; without track_frames all clip frames count); else the reason."""
    m = re.match(r"ok, (\d+) pictures, box on (\d+) of (\d+) clip frames", status)
    if not m:
        return status or "no status"
    pictures, drawn, frames = map(int, m.groups())
    if pictures < 1 or frames < 1:
        return f"no media: {status}"
    base = min(frames, track_frames) if track_frames else frames
    return "ok" if 2 * drawn >= base else f"box on under half of the track's frames: {status}"


def track_in_clip(clip_frames: list, start: int, end: int) -> int:
    """Frames of the track (start..end, run numbering) inside the clip's frames [c0, c1]."""
    c0, c1 = clip_frames
    return max(0, min(c1, end) - max(c0, start) + 1)


def served_items(rows: list[dict], status: dict[str, str]) -> list[dict]:
    """The items to put on the form: per cell the sample items whose media exist, and for each that failed the next
    reserve (in the cell's order) whose media exist. rows: rejected_sample.csv; status: {item: 'ok' or reason}."""
    by_cell = defaultdict(list)
    for r in rows:
        by_cell[r["cell"]].append(r)
    out = []
    for cell in sorted(by_cell):
        group = sorted(by_cell[cell], key=lambda r: int(r["order_in_cell"]))
        n = sum(r["role"] == "sample" for r in group)
        good = [r for r in group if r["role"] == "sample" and status.get(r["claim_id"]) == "ok"]
        for r in group:
            if len(good) >= n:
                break
            if r["role"] == "reserve" and status.get(r["claim_id"]) == "ok":
                good.append(r)
        out += good
    return sorted(out, key=lambda r: r["claim_id"])


# ---------------------------------------------------------------- data

def read_csv(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def thirds_of(pattern: str) -> dict[str, dict[str, str]]:
    import pandas as pd
    from hand_check import thirds

    return {audit: thirds(pd.read_csv(pattern.format(audit=audit))) for audit in ("qwen", "gemma")}


def on_form(answers: Path) -> set[tuple[str, int]]:
    """(segment, person) of the people of tasks A (C is a subset) and D."""
    out = {(r["video_key"], int(r["person_id"])) for r in read_csv(answers / "claims" / "sample.csv")}
    out |= {(r["video_key"], int(r["person_id"])) for r in read_csv(answers / "marking" / "marking_sample.csv")}
    return out


def details_item(root: Path, p: dict) -> dict | None:
    """The marking_stills.py columns of one candidate from its run's details, or None when they are not there."""
    path = root / p["machine"] / p["run"] / "details" / f"{p['video_key']}.json"
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    result = payload["result"]
    pid = int(p["person_id"])
    event = next((d.get("event") for d in result.get("person_decisions", []) if int(d["person_id"]) == pid), None)
    if not event:
        event = next((c.get("event") for c in result.get("crossing_classifications", [])
                      if int(c["person_id"]) == pid), None)
    if not event:
        return None
    segment = payload.get("segment", {})
    meta = segment.get("metadata", {})
    video_path = result.get("video_path", "")
    stem = (PureWindowsPath(video_path) if "\\" in video_path else Path(video_path)).stem
    return {"video_id": segment.get("video_id", ""), "segment_start": segment.get("start_second", ""),
            "fps": payload["fps"], "person_id": pid, "track_start_frame": event["start_frame"],
            "track_end_frame": event["end_frame"], "transition_start_frame": event["transition_start_frame"],
            "event": json.dumps(event, sort_keys=True),
            "output_frames": (payload.get("trim") or {}).get("output_frames", ""),
            "crossing_method": payload.get("crossing_method", ""), "video_key": p["video_key"],
            "locality": meta.get("locality", ""), "continent": meta.get("continent", ""), "stem": stem}


def placer():
    """box_parts.place with the CROWD checkout's current mapping and rates, as label_tuning_items.annotate."""
    import box_parts
    from scripts.core import box_timing

    checkout = box_timing.helper_root()
    segments = box_timing.mapping_segments(checkout / "mapping.csv")
    rates = box_parts.read_rates(checkout / "_output" / "rates.csv")
    excluded = set(box_parts.box_exclusions())

    def place(row: dict) -> dict:
        if row["video_key"] in excluded:
            s = {"status": "withdrawn", "part_start": "", "frame_shift": ""}
        else:
            s = box_parts.place(row["video_key"], int(row["track_start_frame"]) + 1, int(row["track_end_frame"]) + 1,
                                segments, rates)
        return {"part_status": s["status"], "status_by": s.get("by", ""), "part_start": s["part_start"],
                "frame_shift": s["frame_shift"], "current_spans": json.dumps(segments.get(row["video_id"], []))}

    commit = ""
    head = checkout / ".git" / "HEAD"
    if head.is_file():
        ref = head.read_text().strip().removeprefix("ref: ")
        target = checkout / ".git" / ref
        commit = target.read_text().strip() if target.is_file() else ref
    return place, {"checkout": str(checkout), "commit": commit}


def draw(args) -> None:
    import exclusions

    if exclusions.state() is None:
        raise SystemExit("the final data rules are not in force (configs/final_rules.json or CROWD_FINAL_RULES)")
    people = exclusions.drop_excluded(exclusions.state()["people"])
    people = people[people.jaywalking_label.isin(list(LABELS))]
    third = thirds_of(args.countries)
    known = on_form(args.answers)
    pool = defaultdict(list)
    left_out = Counter()
    for p in people.to_dict("records"):
        if (p["video_key"], int(p["person_id"])) in known:
            left_out["on the form already"] += 1
            continue
        if p["country"] not in third["qwen"]:
            left_out["country without an audit third"] += 1
            continue
        pool[(third["qwen"][p["country"]], LABELS[p["jaywalking_label"]])].append(p)
    cells = [(t, lab) for t in THIRD_ORDER for lab in LABEL_ORDER]
    sizes = {c: len(pool.get(c, [])) for c in cells}
    alloc = allocate(sizes, args.total, args.floor) if args.proportional else fixed(sizes)
    place, provenance = placer()
    made = {}

    def ok(p: dict) -> bool:
        key = (p["machine"], p["run"], p["video_key"], int(p["person_id"]))
        if key not in made:
            item = details_item(args.root, p)
            made[key] = {**item, **place(item)} if item else None
        return bool(made[key]) and made[key]["part_status"] in PLACEABLE

    drawn, allocation = [], []
    for cell in cells:
        group = sorted(pool.get(cell, []), key=lambda p: (p["video_key"], int(p["person_id"]), p["machine"], p["run"]))
        order = cell_rng(args.seed, cell).sample(group, len(group))
        n = alloc[cell]
        sample, spare, skipped = take(order, ok, n, reserves(n, args.reserve_share, args.reserve_min))
        weight = sizes[cell] / n if n else float("nan")
        allocation.append({"cell": f"{cell[0]}|{cell[1]}", "third": cell[0], "label": cell[1], "N": sizes[cell],
                           "proportional": round(args.total * sizes[cell] / max(1, sum(sizes.values())), 2),
                           "n": n, "drawn": len(sample), "reserves": len(spare), "weight": weight,
                           "skipped_not_placeable": skipped,
                           "skipped_share": round(skipped / max(1, skipped + len(sample) + len(spare)), 4)})
        for k, p in enumerate(sample + spare, start=1):
            drawn.append((cell, k, "sample" if k <= len(sample) else "reserve", p, weight, n))
    order = random.Random(args.seed).sample(range(len(drawn)), len(drawn))
    rows, clips = [], []
    for number, idx in enumerate(order, start=1):
        cell, k, role, p, weight, n = drawn[idx]
        item = f"e{number:03d}"
        m = made[(p["machine"], p["run"], p["video_key"], int(p["person_id"]))]
        rows.append({"claim_id": item, "role": role, "order_in_cell": k, "cell": f"{cell[0]}|{cell[1]}",
                     "third": cell[0], "third_gemma": third["gemma"].get(p["country"], ""), "label": cell[1],
                     "run_label": p["jaywalking_label"], "continent": m["continent"], "country": p["country"],
                     "locality": m["locality"], "machine": p["machine"], "run": p["run"],
                     "video_key": p["video_key"], "person_id": int(p["person_id"]), "N_cell": sizes[cell],
                     "n_cell": n, "weight": weight, "part_status": m["part_status"]})
        clips.append({"claim_id": item, **{f: m[f] for f in CLIP_FIELDS if f != "claim_id"}})
    rows.sort(key=lambda r: r["claim_id"])
    clips.sort(key=lambda r: r["claim_id"])
    args.private.mkdir(parents=True, exist_ok=True)
    write_csv(args.private / "rejected_sample.csv", rows)
    write_csv(args.private / "rejected_allocation.csv", allocation)
    write_csv(args.private / "rejected_clips.csv", clips, CLIP_FIELDS)
    summary = {"seed": args.seed, "allocation": "proportional with a floor" if args.proportional else PER_THIRD,
               "total": args.total, "floor": args.floor, "reserve_share": args.reserve_share,
               "reserve_min": args.reserve_min, "countries": args.countries, "answers": str(args.answers),
               "box_placement": provenance, "population": sum(sizes.values()),
               "final_data_labels": {k: int(v) for k, v in
                                     exclusions.drop_excluded(exclusions.state()["people"]).jaywalking_label
                                     .value_counts().items()},
               "left_out": dict(left_out), "cells": allocation,
               "sample": sum(r["role"] == "sample" for r in rows),
               "reserves": sum(r["role"] == "reserve" for r in rows)}
    (args.private / "rejected_draw.json").write_text(json.dumps(summary, indent=1, default=str) + "\n",
                                                     encoding="utf-8")
    for a in allocation:
        print(f"cell {a['cell']}: N {a['N']}, n {a['n']}, reserves {a['reserves']}, weight {a['weight']:.2f}, "
              f"skipped not placeable {a['skipped_not_placeable']}")
    print(f"population {summary['population']}, left out {dict(left_out)}; sample {summary['sample']}, "
          f"reserves {summary['reserves']}")


def served(args) -> None:
    rows = read_csv(args.private / "rejected_sample.csv")
    timing = json.loads((args.served.parent / "timing.json").read_text(encoding="utf-8")).get("items", {})
    track = {r["claim_id"]: (int(r["track_start_frame"]), int(r["track_end_frame"]))
             for r in read_csv(args.private / "rejected_clips.csv")}
    verdict = {r["id"]: r["verdict"] for r in read_csv(args.verdicts)} if args.verdicts else {}
    status = {}
    for r in read_csv(args.served):
        item = r["claim_id"]
        inside = track_in_clip(timing[item]["clip_frames"], *track[item]) if item in timing else None
        status[item] = media_ok(r["status"], inside)
        if status[item] == "ok" and verdict.get(item) in FAILING:
            status[item] = f"alignment check: {verdict[item]}"
    write_csv(args.private / "media_status.csv", [{"claim_id": k, "use": v} for k, v in sorted(status.items())])
    chosen = served_items(rows, status)
    write_csv(args.private / "served_sample.csv",
              [{"claim_id": r["claim_id"], "country": r["country"], "locality": r["locality"]} for r in chosen])
    write_csv(args.private / "served_private.csv", chosen)
    need = Counter(r["cell"] for r in rows if r["role"] == "sample")
    got = Counter(r["cell"] for r in chosen)
    for cell in sorted(need):
        print(f"cell {cell}: served {got[cell]} of {need[cell]}")
    print(f"served {len(chosen)} items ({sum(r['role'] == 'reserve' for r in chosen)} reserves used)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, help="folder with spike/, spark/ and wsl5090/ result copies")
    parser.add_argument("--answers", type=Path, help="the form's item lists (claims/, marking/)")
    parser.add_argument("--countries", help="the audit models' country tables, with {audit} for qwen and gemma")
    parser.add_argument("--private", type=Path, required=True)
    parser.add_argument("--served", type=Path, help="the media job's status.csv: write the served list instead")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--total", type=int, default=TOTAL)
    parser.add_argument("--floor", type=int, default=FLOOR)
    parser.add_argument("--proportional", action="store_true", help="the first draw's allocation (seed 20261223)")
    parser.add_argument("--reserve-share", type=float, default=RESERVE_SHARE)
    parser.add_argument("--reserve-min", type=int, default=RESERVE_MIN)
    parser.add_argument("--verdicts", type=Path, help="the alignment check's verdicts (id, verdict), with --served")
    args = parser.parse_args()
    if args.served:
        return served(args)
    if not (args.root and args.answers and args.countries):
        parser.error("--root, --answers and --countries are needed to draw")
    draw(args)


if __name__ == "__main__":
    main()
