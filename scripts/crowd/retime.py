"""Re-timing of the counted segments whose box rows are paired with the wrong video frames.

Two causes are known. (1) Box files that CROWD cut out of a longer file before 2026-12-08 at the rate in the longer
file's name F instead of the upload's rate r: frame-count k of such a part belongs to the upload frame
first_frame_at(s0) + round((s - s0) F) + k - 1, so the box leads the picture by
lead = first_frame_at(s0) + round((s - s0) F) - first_frame_at(s) frames (scripts/crowd/box_lead.py). (2) Uploads with
an irregular frame rate, where counting decoded frames (the pairing of the counted run) drifts from the time of the
frame (scripts/core/box_timing.py, the CROWD timing helper).

Pairings of segment frame f (0-based; frame-count k = f + 1):
  O  as the counted run paired: OpenCV seeks to frame round(start x fps) (fps the run's average rate) and counts
     decoded frames; read here as the frame nearest to the time (round(start x fps) + f) / fps
  N  corrected: the frame on screen at the helper's time of frame-count k + L, with L the rule's lead for a cut
     part (|lead| of 3 frames or more) and 0 otherwise; for an irregular rate this is pairing by time

The measurement compares the box of a row with the persons a detector finds in the frame at O, at N and at O shifted
by d frames of r (SEARCH_SHIFTS). The decision per segment (decide) and the samples (sample_unaffected,
sample_controls) are fixed before any result. This module holds only that logic and the laptop part that writes
the work lists from the counted run's details; the reading, the detector and stage 2 run on the compute cluster
(spike/retime_frames.py, spike/retime_align.py, spike/retime_stage2.py).

    uv run --no-project -p 3.12 python scripts/crowd/retime.py items --output-dir work/retiming
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import statistics
import sys
from pathlib import Path

ROWS_PER_SEGMENT = 12
MIN_ROWS = 6  # usable rows a decision needs
MIN_BOX_PIXELS = 40  # box height preferred for a measurement row
OFFSET_FRAMES = 3  # |lead| from which a cut part is re-timed
MAX_SHIFT, COARSE, FINE_HALF = 120, 4, 4
HIT = 0.3  # overlap that counts as a hit
SEED = 0
SAMPLE_SEGMENTS = 300
CONTROL_CANDIDATES = 150
MACHINE_CONTROLS = 30  # controls at least from each of the wsl5090 and Spark runs
MIN_CONFIDENCE = 0.7  # stage 1's confident rows (scripts/crossing/crowd_city_crossing.py)


# --- pairing arithmetic -------------------------------------------------------------------------------------------

def route(lead: float | None, irregular: bool) -> str:
    """"offset" (cut part, |lead| >= 3), "irregular" (irregular rate), "both", or "" (neither)."""
    offset = lead is not None and not math.isnan(lead) and abs(lead) >= OFFSET_FRAMES
    if offset and irregular:
        return "both"
    return "offset" if offset else ("irregular" if irregular else "")


def corrected_lead(lead: float | None, irregular: bool) -> int:
    """L of the corrected pairing: the rule's lead for a cut part, 0 otherwise (pairing by time only)."""
    return int(round(lead)) if route(lead, irregular) in ("offset", "both") else 0


def old_time(frame: int, start: float, fps: float) -> float:
    """Time (s from the stream's start) of segment frame `frame` as the counted run paired it."""
    return (round(float(start) * float(fps)) + int(frame)) / float(fps)


def search_shifts(n_shift: int) -> list[int]:
    """Shifts d (frames of r, relative to O) of the search: every COARSE frames out to MAX_SHIFT, every frame within
    FINE_HALF of O and of N (n_shift = N - O in frames of r)."""
    shifts = set(range(-MAX_SHIFT, MAX_SHIFT + 1, COARSE))
    for centre in (0, int(n_shift)):
        shifts.update(range(centre - FINE_HALF, centre + FINE_HALF + 1))
    return sorted(shifts)


def evidence_frames(event: dict, track_frames: list[int], fps: float, positions: list[float],
                    context_seconds: float) -> list[int]:
    """The frames EvidenceBuilder.build (span "transition") reads for one event: for each sample position the track
    frame nearest to the requested one (the first of equals), in the order of the positions."""
    context = max(0, int(round(context_seconds * max(float(fps), 1.0))))
    first = max(int(event["start_frame"]), int(event["transition_start_frame"]) - context)
    last = min(int(event["end_frame"]), int(event["transition_end_frame"]) + context)
    frames = sorted(f for f in track_frames if first <= f <= last)
    if not frames:
        return []
    picked = []
    for position in positions:
        requested = int(round(first + position * (last - first)))
        picked.append(min(frames, key=lambda f: abs(f - requested)))
    return picked


# --- rows of the measurement ---------------------------------------------------------------------------------------

def pick_rows(rows_by_person: dict[int, list[tuple[int, float]]], key: str, count: int = ROWS_PER_SEGMENT,
              min_pixels: float = MIN_BOX_PIXELS) -> list[tuple[int, int]]:
    """Up to `count` (person, frame) rows of the candidates' own tracks, spread over the candidates in turn; rows
    whose box is at least `min_pixels` high first. rows_by_person: {person: [(frame, box height in pixels)]}.
    Seeded by SEED and the segment's key, so the choice does not depend on anything measured."""
    rng = random.Random(f"{SEED}:{key}")
    people = sorted(rows_by_person)
    rng.shuffle(people)
    tall, short = {}, {}
    for person in people:
        rows = sorted(rows_by_person[person])
        tall[person] = [f for f, h in rows if h >= min_pixels]
        short[person] = [f for f, h in rows if h < min_pixels]
        rng.shuffle(tall[person])
        rng.shuffle(short[person])
    chosen: list[tuple[int, int]] = []
    for pools in (tall, short):
        while len(chosen) < count and any(pools[p] for p in people):
            for person in people:
                if pools[person] and len(chosen) < count:
                    chosen.append((person, pools[person].pop()))
    return sorted(chosen, key=lambda item: (item[1], item[0]))


# --- statistics and the decision ------------------------------------------------------------------------------------

def stats(overlaps: list[float]) -> dict:
    """Hit share (overlap >= HIT) and median overlap of the usable rows."""
    if not overlaps:
        return {"rows": 0, "hit": None, "median": None}
    return {"rows": len(overlaps), "hit": sum(v >= HIT for v in overlaps) / len(overlaps),
            "median": statistics.median(overlaps)}


def best_shift(by_shift: dict[int, list[float]], minimum: int = MIN_ROWS) -> tuple[int | None, float | None]:
    """The shift with the largest median overlap over at least `minimum` rows (the smallest |d| among equals)."""
    medians = {d: statistics.median(v) for d, v in by_shift.items() if len(v) >= minimum}
    if not medians:
        return None, None
    top = max(medians.values())
    d = min((d for d, m in medians.items() if m == top), key=lambda d: (abs(d), d))
    return d, top


def passes(s: dict) -> bool:
    return s["rows"] > 0 and s["hit"] >= 0.5 and s["median"] >= 0.4


def decide(at_o: dict, at_n: dict, best_median: float | None, kind: str) -> dict:
    """The retiming decision rule (fixed on 2026-12-11) for one segment, in its order.

    at_o, at_n: stats() at O and at N over the rows usable at both; best_median: the search's best median; kind: the
    route ("offset", "irregular" or "both"). Returns step (1 to 5, or 0 when fewer than MIN_ROWS rows are usable),
    its name, and the pairing under V1 (primary) and V2 (the rule applied also where a cut part cannot be told):
    "corrected", "old" or "left out".
    """
    def result(step, name, v1, v2=None):
        return {"step": step, "decision": name, "v1": v1, "v2": v2 or v1}

    rule_route = kind in ("offset", "both")
    if rule_route:
        unsure = result(5, "cannot tell", "left out", "corrected")
    else:
        unsure = result(5, "cannot tell", "corrected")
    if min(at_o["rows"], at_n["rows"]) < MIN_ROWS:
        return {**unsure, "step": 0, "decision": "too few rows"}
    if at_n["median"] >= 0.5 and at_n["median"] >= at_o["median"] + 0.3:
        return result(1, "N confirmed", "corrected")
    if passes(at_o):
        return result(2, "O passes", "old")
    if passes(at_n):
        return result(3, "N passes", "corrected")
    if (best_median is not None and best_median >= 0.5 and best_median >= at_o["median"] + 0.3
            and best_median >= at_n["median"] + 0.3):
        return result(4, "third shift", "left out")
    return unsure


# --- samples -------------------------------------------------------------------------------------------------------

def sample_unaffected(keys: list[str], count: int = SAMPLE_SEGMENTS, seed: int = SEED) -> list[str]:
    """`count` of the unaffected counted segments with candidates, drawn with `seed` from the sorted keys."""
    keys = sorted(keys)
    return sorted(random.Random(seed).sample(keys, min(count, len(keys))))


def sample_controls(candidates: list[tuple[str, int]], count: int = CONTROL_CANDIDATES,
                    seed: int = SEED) -> list[tuple[str, int]]:
    """`count` (video_key, person) candidates of unaffected segments of videos that also have affected segments."""
    candidates = sorted(candidates)
    return sorted(random.Random(seed).sample(candidates, min(count, len(candidates))))


# --- the work lists (laptop) ----------------------------------------------------------------------------------------

RESULTS = Path.home() / "crowd-jaywalking-results"
KNOWN = {  # case: (video id, segment start, expectation of the self-test)
    "d066": ("MXcyUqV554Q", 1083, "corrected"), "d174": ("ZAbn2l195iw", 1774, "corrected"),
    "c167": ("OYEDHY1ZL0c", 2127, "corrected"), "c172": ("NF4I9gJ0bp0", 462, "corrected"),
    "c144": ("R9jyMytZw5Y", 2405, "corrected"), "p0052": ("ckfz3JZX7j4", 1124, "old"),
    "c189": ("BIE2iEX_A8A", 2, "corrected"),
    "c036": ("5BPuTyFrX5Q", 3507, ""), "c122": ("Icmmmj5tdXM", 5, ""), "c259": ("_JWKEWBGbmk", 35491, ""),
    "c023": ("E_WIhTDa2pc", 42, ""), "c193": ("ZYH0KUr3tXU", 0, ""),
}


def video_of(key: str) -> str:
    return re.match(r"crowd_(.*)_s\d{6}_e\d{6}$", key).group(1)


def underscore_leads(counted: list[dict], cuts: Path) -> dict[str, float]:
    """Rule's lead of the segments whose video id starts with "_": the table of the earlier batch matched the cut
    list without the underscore and missed their parts. Same rule (scripts/crowd/box_lead.py), right id; only
    segments that are parts of a cut are returned."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from box_lead import find_part, lead_frames, nominal, read_cuts

    table = read_cuts(cuts)
    out = {}
    for s in counted:
        if s["file_read"].startswith("_"):
            part = find_part(s["file_read"].rsplit("_", 2)[0], int(s["start"]), table)
            if part:
                out[s["video_key"]] = float(lead_frames(int(s["start"]), part[0], part[1], nominal(float(s["fps"]))))
    return out


def number(text: str) -> float | None:
    try:
        value = float(text)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(value) else value


def details_of(run: str, key: str) -> dict:
    return json.loads((RESULTS / run / "details" / f"{key}.json").read_text(encoding="utf-8"))


def candidates_of(details: dict) -> list[dict]:
    """Stage 1's candidates of a segment (the events stage 2 judged), with the run's answer and label."""
    result = details["result"]
    answers = {int(c["person_id"]): c["answer"] for c in result["crossing_checks"]}
    labels = {int(p["person_id"]): p["label"] for p in result["person_decisions"]}
    out = []
    for item in result["crossing_classifications"]:
        if not item["predicted_crossing"]:
            continue
        event = item["event"]
        person = int(event["person_id"])
        out.append({"person_id": person, "answer": answers.get(person, ""),
                    "label": labels.get(person, "REJECTED" if answers.get(person) == "NO" else ""),
                    "event": json.dumps(event, sort_keys=True)})
    return out


def items(args) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from scripts.core import box_timing

    out = args.output_dir / "work"
    out.mkdir(parents=True, exist_ok=True)
    segments = list(csv.DictReader(open(args.segments, encoding="utf-8")))
    counted = [s for s in segments if s["status"] == "counted"]
    corrected = underscore_leads(counted, args.cuts)
    for s in counted:
        s["_lead"] = corrected.get(s["video_key"], number(s["lead_frames"]))
        s["_irregular"] = s["irregular_rate"] == "True"
        s["_route"] = route(s["_lead"], s["_irregular"])
        s["_detected"] = int(float(s["detected"] or 0))
    scope = [s for s in counted if s["_route"] and s["_detected"] > 0]
    affected_videos = {video_of(s["video_key"]) for s in scope}
    scope_keys = {s["video_key"] for s in scope}
    unaffected = [s for s in counted if not s["_route"] and s["_detected"] > 0
                  and abs(s["_lead"] or 0.0) < OFFSET_FRAMES]
    sample = set(sample_unaffected([s["video_key"] for s in unaffected]))
    by_key = {s["video_key"]: s for s in counted}
    known = {}
    for case, (video, start, _) in KNOWN.items():
        found = [s for s in counted if s["video_key"].startswith(f"crowd_{video.lstrip('_')}_s{start:06d}_")]
        if len(found) != 1:
            raise SystemExit(f"known case {case}: {len(found)} counted segments")
        known.setdefault(found[0]["video_key"], []).append(case)
    pool = []
    details: dict[str, dict] = {}
    for s in unaffected:
        if video_of(s["video_key"]) in affected_videos:
            details[s["video_key"]] = details_of(s["run"], s["video_key"])
            pool += [(s["video_key"], c["person_id"]) for c in candidates_of(details[s["video_key"]])]
    controls = set(sample_controls(pool))
    # every machine of the counted runs with at least MACHINE_CONTROLS controls: topped up from its unaffected
    # segments (any video), seed 0
    machine = {s["video_key"]: s["run"].split("/")[0] for s in counted}
    topped = {}
    for name in ("wsl5090", "spark"):
        have = sum(machine[k] == name for k, _ in controls)
        if have >= MACHINE_CONTROLS:
            continue
        extra = []
        for s in unaffected:
            if machine[s["video_key"]] == name:
                details.setdefault(s["video_key"], details_of(s["run"], s["video_key"]))
                extra += [(s["video_key"], c["person_id"]) for c in candidates_of(details[s["video_key"]])
                          if (s["video_key"], c["person_id"]) not in controls]
        added = sample_controls(extra, MACHINE_CONTROLS - have)
        controls |= set(added)
        topped[name] = {"had": have, "added": len(added), "pool": len(extra)}
    wanted = scope_keys | sample | set(known) | {k for k, _ in controls}
    mapping = box_timing.mapping_segments(args.mapping)
    seg_rows, cand_rows = [], []
    for key in sorted(wanted):
        s = by_key[key]
        d = details.get(key) or details_of(s["run"], key)
        video_id = d["segment"]["video_id"].removesuffix(".mp4")
        groups = (["scope"] if key in scope_keys else []) + (["sample"] if key in sample else []) + \
            [f"known:{c}" for c in known.get(key, [])] + (["control"] if any(k == key for k, _ in controls) else [])
        seg_rows.append({
            "video_key": key, "video_id": video_id, "start": d["segment"]["start_second"],
            "end": d["segment"]["end_second"], "fps": d["fps"], "output_frames": d["trim"]["output_frames"],
            "crossing_method": d.get("crossing_method", "crowd_city"), "run": s["run"], "file_read": s["file_read"],
            "lead": "" if s["_lead"] is None else int(round(s["_lead"])), "irregular": s["_irregular"],
            "route": s["_route"], "L": corrected_lead(s["_lead"], s["_irregular"]), "groups": ";".join(groups),
            "detected": s["_detected"], "current_spans": json.dumps(mapping.get(video_id, [])),
        })
        found = candidates_of(d)
        if len(found) != s["_detected"]:
            raise SystemExit(f"{key}: {len(found)} candidates in the details, {s['_detected']} detected")
        for c in found:
            role = "scope" if key in scope_keys else ("control" if (key, c["person_id"]) in controls else "rows")
            cand_rows.append({"video_key": key, "role": role, **c})
    for name, rows in (("segments.csv", seg_rows), ("candidates.csv", cand_rows)):
        with open(out / name, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    counts = {
        "counted_segments": len(counted),
        "affected": sum(1 for s in counted if s["_route"]),
        "scope_segments": len(scope),
        "scope_by_route": {r: sum(1 for s in scope if s["_route"] == r) for r in ("offset", "irregular", "both")},
        "scope_videos": len({x["video_id"] for x in seg_rows if "scope" in x["groups"]}),
        "scope_hours": round(sum(float(s["hours"]) for s in scope), 1),
        "scope_candidates": sum(s["_detected"] for s in scope),
        "sample_segments": len(sample), "sample_candidates": sum(by_key[k]["_detected"] for k in sample),
        "control_candidates": len(controls), "control_segments": len({k for k, _ in controls}),
        "control_pool": len(pool), "control_top_up": topped,
        "control_by_machine": {m: sum(machine[k] == m for k, _ in controls) for m in ("spike", "wsl5090", "spark")},
        "underscore_leads_corrected": dict(corrected),
        "known": {c: k for k, cs in known.items() for c in cs},
        "segments_to_read": len(seg_rows), "candidates_listed": len(cand_rows),
        "mapping": str(args.mapping), "seed": SEED,
    }
    (out / "counts.json").write_text(json.dumps(counts, indent=1), encoding="utf-8")
    print(json.dumps(counts, indent=1))


def wilson(k: int, n: int) -> tuple[float | None, float | None]:
    if n == 0:
        return None, None
    z, p = 1.959964, k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return round(centre - half, 4), round(centre + half, 4)


def summary(args) -> None:
    """Decision table of part A from align_segments.csv: counts by route and decision, the measured offset against
    the rule's in the cut parts, and the share of the random sample whose box a shift puts on a person."""
    rows = list(csv.DictReader(open(args.align, encoding="utf-8")))
    cands = {}
    for c in csv.DictReader(open(args.candidates, encoding="utf-8")):
        cands[c["video_key"]] = cands.get(c["video_key"], 0) + (c["role"] == "scope")
    out: dict = {"segments_measured": len(rows)}
    scope = [r for r in rows if "scope" in r["groups"].split(";")]
    table = {}
    for r in scope:
        cell = table.setdefault(r["route"], {}).setdefault(r["decision"], {"segments": 0, "candidates": 0})
        cell["segments"] += 1
        cell["candidates"] += cands.get(r["video_key"], 0)
    out["scope_decisions"] = table
    for v in ("v1", "v2"):
        out[f"scope_{v}"] = {p: {"segments": sum(r[v] == p for r in scope),
                                 "candidates": sum(cands.get(r["video_key"], 0) for r in scope if r[v] == p)}
                             for p in ("corrected", "old", "left out")}
    measurable = [r for r in scope if r["route"] in ("offset", "both") and r["best_shift"] not in ("", "None")]
    near = [r for r in measurable if abs(float(r["best_shift"]) - float(r["n_shift_median"])) <= 2]
    out["cut_parts_best_within_2_of_rule"] = {"k": len(near), "n": len(measurable),
                                              "ci95": wilson(len(near), len(measurable))}
    sample = [r for r in rows if r["groups"].split(";")[0] == "sample" and int(r["rows_usable"] or 0) >= MIN_ROWS]
    shifted = [r for r in sample if r["best_shift"] not in ("", "None", "0") and float(r["best_median"]) >= 0.5
               and float(r["best_median"]) >= float(r["median_O"]) + 0.3]
    out["sample_displaced"] = {"k": len(shifted), "n": len(sample), "ci95": wilson(len(shifted), len(sample)),
                               "definition": "best shift != 0 with median >= 0.5 and >= median at O + 0.3"}
    out["sample_O_passes"] = {"k": sum(passes({"rows": 1, "hit": float(r["hit_O"]), "median": float(r["median_O"])})
                                       for r in sample), "n": len(sample)}
    args.output.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="part", required=True)
    p = sub.add_parser("items", help="the work lists of the reading job")
    p.add_argument("--segments", type=Path, default=Path("work/box_lead/all_segments.csv"))
    p.add_argument("--cuts", type=Path,
                   default=Path("work/alignment_gate/crowd_cut_times_applied_lin4080_2026-12-04.csv"))
    p.add_argument("--mapping", type=Path, default=Path.home() / "Repos" / "pedestrians-in-youtube" / "mapping.csv")
    p.add_argument("--output-dir", type=Path, required=True)
    p = sub.add_parser("summary", help="the decision table of part A")
    p.add_argument("--align", type=Path, required=True)
    p.add_argument("--candidates", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.part == "items":
        items(args)
    else:
        summary(args)


if __name__ == "__main__":
    main()
