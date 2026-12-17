"""Where the boxes of our records are after the CROWD repo split its box files at cuts (laptop only, no download).

The CROWD repository splits a box file where a cut is confirmed: the mapping row becomes several segments, a part
that starts where the old file started keeps its name and frame-counts, a later part counts from 1 again, the rows
inside a cut are in no file, and unique-id is never renumbered. A record of this project names the segment as it was
at run time (video, start, end in the video_key) and a frame-count of that file. This script compares those segments
with the current mapping (the checkout's mapping.csv) and, with r from the CROWD repo's rate table, finds each
crossing's frames in the current parts through scripts/core/box_timing.py (the helper's first_frame_at):

  same         the run's segment is still a segment of the mapping, or the frames are in the part that starts where
               it started (same file name and frame-counts)
  later_part   the frames are all in a part that starts later (another file; frame-counts shifted)
  in_cut       some frame is in no current segment: not in the data set, nothing is guessed
  no_rate      the segment changed and r of the video is not in the rate table (left open)

Writes (to --output-dir):
  split_<date>.csv        counts per group: review items of tasks A (C a subset), B, D; all analysed segments and
                          their judged crossings (unmarked and at a marking apart)
  split_items_<date>.csv  one row per review item and crossing on a changed segment, with part start and shift
  split_log_check.json    the translation checked on the CROWD repo's own split log, if it is there
With --annotate CSV (marking_clips.csv of the "at a marking" check), also writes a copy with video_key, part_status,
status_by, part_start, frame_shift (frame-count in the part = that of the run's file - frame_shift) and current_spans
(the video's segments in the current mapping) for the clip job, which decides again with r read from the header.

    uv run --no-project -p 3.12 --with 'pandas>=3' python scripts/crowd/box_parts.py \
        --summaries run_summaries/summary_*.json --output-dir work/frame_timing
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "crowd"))

from scripts.core import box_timing  # noqa: E402
from counted_runs import counted_people, counted_runs, load_summaries, with_missing_rows  # noqa: E402
from exclusions import load_results, load_summary  # noqa: E402

HOME = Path.home() / "crowd-jaywalking-results"
KEY = re.compile(r"^crowd_(.+)_s(\d{6})_e(\d{6})$")
LABELS = {"JAYWALKING": "unmarked", "COMPLIANT": "at_marking"}


VIDEO_IDS: dict[str, str] = {}  # video_key -> video id (the key drops leading underscores of the id); set in main


def run_segment(video_key: str) -> tuple[str, int, int]:
    match = KEY.match(video_key)
    if not match:
        raise ValueError(f"not a CROWD segment key: {video_key}")
    return VIDEO_IDS.get(video_key, match.group(1)), int(match.group(2)), int(match.group(3))


def read_rates(path: Path) -> dict[str, float]:
    """r per video from the CROWD repo's rate table (video_id, fps as r_frame_rate text), parsed by the helper."""
    rates = {}
    if path.is_file():
        with path.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                rate = box_timing.helper().parse_rate(row["fps"]) if row.get("fps") else None
                if rate:
                    rates[row["video_id"]] = float(rate)
    return rates


BEFORE: dict | None = None  # the mapping just before the cuts (set in main)


def these_cuts(video_key: str, status: dict) -> dict:
    """Mark a changed segment that was still in the mapping just before the cuts: these cuts changed it."""
    if BEFORE is not None and status.get("changed"):
        video, start, end = run_segment(video_key)
        status["these_cuts"] = (start, end) in BEFORE.get(video, [])
    return status


def by_seconds(start: int, end: int, spans: list, t_first: float | None, t_last: float | None) -> dict:
    """Status by time alone, for a changed segment whose r is not known: exact in seconds for a whole segment (cuts
    are at whole seconds); for frames, their times from the run's average rate, so approximate (flagged)."""
    inside = [(s, e) for s, e in spans if s < end and e > start]
    if t_first is None:
        covered = sum(min(e, end) - max(s, start) for s, e in inside)
        later = any(s > start for s, _ in inside)
        return {"status": "in_cut" if covered < end - start else ("later_part" if later else "same"),
                "changed": True, "part_start": "", "frame_shift": "", "has_later_part": later, "by": "seconds"}
    home = [s for s, e in inside if s <= t_first and t_last < e]
    status = "in_cut" if not home else ("same" if home[0] == start else "later_part")
    return {"status": status, "changed": True, "part_start": home[0] if home else "", "frame_shift": "",
            "by": "average rate (approximate)"}


def place(video_key: str, first: int | None, last: int | None, segments: dict, rates: dict,
          average: dict | None = None) -> dict:
    return these_cuts(video_key, _place(video_key, first, last, segments, rates, average))


def _place(video_key: str, first: int | None, last: int | None, segments: dict, rates: dict,
           average: dict | None = None) -> dict:
    """Status of frame-counts first..last (1-based) of the run's file of `video_key`; whole segment when None.
    Without r for a changed segment: by seconds (whole segment), or by the run's average rate when `average` has it,
    else no_rate."""
    video, start, end = run_segment(video_key)
    spans = segments.get(video, [])
    if (start, end) in spans:
        return {"status": "same", "changed": False, "part_start": start, "frame_shift": 0}
    rate = rates.get(video)
    if rate is None:
        if first is None:
            return by_seconds(start, end, spans, None, None)
        fps = (average or {}).get(video_key)
        if not fps:
            return {"status": "no_rate", "changed": True, "part_start": "", "frame_shift": ""}
        return by_seconds(start, end, spans, start + (first - 1) / fps, start + (last - 1) / fps)
    if first is None:  # the whole segment: does any part start later, does any frame fall in a cut
        count = box_timing.frames_in(start, end, rate)
        first, last = 1, max(count, 1)
        parts = {box_timing.part_of(video, start, k, rate, segments)["part_start"] for k in (first, last)}
        inside = [(s, e) for s, e in spans if s < end and e > start]
        whole = sum(box_timing.frames_in(max(s, start), min(e, end), rate) for s, e in inside)
        later = any(s > start for s, _ in inside) or any(p is not None and p > start for p in parts)
        return {"status": "in_cut" if whole < count else ("later_part" if later else "same"), "changed": True,
                "part_start": "", "frame_shift": "", "frames_in_no_part": max(count - whole, 0),
                "has_later_part": later, "by": "r"}
    a = box_timing.part_of(video, start, first, rate, segments)
    b = box_timing.part_of(video, start, last, rate, segments)
    if a["status"] == "in_cut" or b["status"] == "in_cut" or a["part_start"] != b["part_start"]:
        return {"status": "in_cut", "changed": True, "part_start": "", "frame_shift": "", "by": "r"}
    return {"status": a["status"], "changed": True, "part_start": a["part_start"],
            "frame_shift": first - a["frame_count"], "by": "r"}


def check_split_log(log: Path, segments: dict, rates: dict) -> dict:
    """The translation against the CROWD repo's own split log: the first and last old frame-count of each part file
    must come out as frame-counts 1 and last - first + 1 of that part."""
    if not log.is_file():
        return {"checked": 0, "note": f"no split log at {log}"}
    done, wrong, no_rate = 0, [], 0
    with log.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            video = row["video_id"]
            old_start = int(row["source_csv"][len(video) + 1:].split("_")[0])
            if video not in rates:
                no_rate += 1
                continue
            first, last = int(row["first_old_frame"]), int(row["last_old_frame"])
            a = box_timing.part_of(video, old_start, first, rates[video], segments)
            b = box_timing.part_of(video, old_start, last, rates[video], segments)
            done += 1
            if (a["part_start"], a["frame_count"], b["part_start"], b["frame_count"]) != (
                    int(row["segment_start"]), 1, int(row["segment_start"]), last - first + 1):
                wrong.append({"output_csv": row["output_csv"], "got": [a, b]})
    return {"checked": done, "mismatches": len(wrong), "no_rate": no_rate, "first_mismatches": wrong[:5]}


def check_split_list(listing: Path, segments: dict, rates: dict) -> dict:
    """The translation against the data set's list of changed box files: each split row says which frame-counts of
    the old file ("old frames A-B") became frame-counts 1..B-A+1 of the part (or kept their numbers)."""
    done, wrong, no_rate = 0, [], 0
    for row in csv.DictReader(listing.open(encoding="utf-8")):
        found = re.search(r"old frames (\d+)-(\d+)", row["note"])
        if row["change"] != "split" or not found:
            continue
        video = row["video_id"]
        old_start = int(row["file"][len(video) + 1:].split("_")[0])
        new_start = int(row["new_segment"].split("-")[0])
        if video not in rates:
            no_rate += 1
            continue
        first, last = int(found.group(1)), int(found.group(2))
        a = box_timing.part_of(video, old_start, first, rates[video], segments)
        b = box_timing.part_of(video, old_start, last, rates[video], segments)
        kept = "unchanged" in row["note"]
        want = (new_start, first if kept else 1, new_start, last if kept else last - first + 1)
        done += 1
        if (a["part_start"], a["frame_count"], b["part_start"], b["frame_count"]) != want:
            wrong.append({"new_file": row["new_file"], "want": want, "got": [a, b]})
    return {"source": str(listing), "checked": done, "mismatches": len(wrong), "no_rate": no_rate,
            "first_mismatches": wrong[:5]}


def git_blob(data: bytes) -> str:
    """git's blob id of these bytes (as git hash-object, without writing anything)."""
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def git_out(root: Path, *args: str) -> str:
    done = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True,
                          env={"GIT_OPTIONAL_LOCKS": "0", "PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin"})
    return done.stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--summaries", nargs="+", type=Path, required=True)
    parser.add_argument("--people", type=Path, default=HOME / "results_all.pkl")
    parser.add_argument("--mapping", type=Path, help="current CROWD mapping (default: the checkout's mapping.csv)")
    parser.add_argument("--rates", type=Path, help="r per video (default: the checkout's _output/rates.csv)")
    parser.add_argument("--split-log", type=Path, help="default: the checkout's _output/csv_split_log.csv")
    parser.add_argument("--before", type=Path, help="the mapping just before the cuts of --date (git show "
                        "<commit>^:mapping.csv): a changed segment still in it changed earlier")
    parser.add_argument("--changed-list", type=Path, help="the data set's list of box files changed by the cuts "
                        "(changed_bbox_<date>.csv: file, video_id, change, made_by, old_segment, new_file, ...)")
    parser.add_argument("--without-missing-rows", action="store_true",
                        help="leave out the rebuilt per-person rows of runs whose table was written before they ended")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--date", default=time.strftime("%Y-%m-%d"))
    parser.add_argument("--annotate", type=Path, help="marking_clips.csv to copy with the part columns")
    parser.add_argument("--annotated", type=Path, help="where the annotated copy goes")
    parser.add_argument("--gate", nargs="*", default=[], help="claim ids (task A cNNN, task D dNNN) for the timing "
                        "check job: written with the same columns to --gate-out")
    parser.add_argument("--gate-out", type=Path)
    args = parser.parse_args()
    checkout = box_timing.helper_root()
    mapping = args.mapping or checkout / "mapping.csv"
    rates_path = args.rates or checkout / "_output" / "rates.csv"
    segments = box_timing.mapping_segments(mapping)
    rates = read_rates(rates_path)
    global BEFORE
    BEFORE = box_timing.mapping_segments(args.before) if args.before else None
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    # every analysed segment (first summary that has it, withdrawn segments left out, as the analyses do)
    seen: dict[str, dict] = {}
    for path in sorted(args.summaries):
        for s in load_summary(path)["segments"]:
            seen.setdefault(s["video_key"], s)
    bundle = load_results(args.people)
    average = {}  # the run's average rate per segment (details "fps"), only for changed segments without r
    for payload in bundle["details"].values():
        if isinstance(payload, dict) and payload.get("segment"):
            VIDEO_IDS.setdefault(payload["video_key"], str(payload["segment"]["video_id"]))
        if isinstance(payload, dict) and payload.get("fps"):
            average.setdefault(payload["video_key"], float(payload["fps"]))
    for key, video in zip(bundle["per_person"].video_key, bundle["per_person"].video_id):
        VIDEO_IDS.setdefault(key, str(video))
    table = bundle["per_person"] if args.without_missing_rows else with_missing_rows(bundle["per_person"])
    _, runs_of = load_summaries(args.summaries)
    people, base_note = summary_base(table, seen, runs_of)
    chosen = counted_runs(table, seen, runs_of)

    rows, details = [], []
    seg_status = {key: place(key, None, None, segments, rates) for key in seen}

    def tally(group: str, statuses: list[dict], total_note: str = "") -> None:
        exact = Counter(s["status"] for s in statuses if s.get("by") in (None, "r", "seconds"))
        approx = Counter(s["status"] for s in statuses if s.get("by") == "average rate (approximate)")
        rows.append({"group": group, "n": len(statuses), "on_changed_segment": sum(s["changed"] for s in statuses),
                     "changed_by_these_cuts": sum(bool(s.get("these_cuts")) for s in statuses),
                     "with_a_later_part": sum(bool(s.get("has_later_part")) for s in statuses),
                     "later_part": exact["later_part"], "in_cut": exact["in_cut"],
                     "later_part_approx": approx["later_part"], "in_cut_approx": approx["in_cut"],
                     "same_part_approx": approx["same"], "no_rate": exact["no_rate"], "note": total_note})

    tally("analysed segments", list(seg_status.values()),
          "segment level: later_part = some part starts after the run's start; in_cut = some frame in no part")
    crossings = {}
    for label, name in LABELS.items():
        group = people[people.jaywalking_label == label]
        statuses = []
        for r in group.itertuples():
            s = place(r.video_key, int(r.track_start_frame) + 1, int(r.track_end_frame) + 1, segments, rates,
                      average)
            statuses.append(s)
            crossings[(r.video_key, int(r.person_id))] = s
            if s["changed"]:
                details.append({"group": f"crossing {name}", "item": f"{r.video_key}|{r.person_id}",
                                "video_key": r.video_key, **s})
        summary_total = sum(int(seen[k][{"JAYWALKING": "jaywalking", "COMPLIANT": "compliant"}[label]])
                            for k in seen)
        tally(f"judged crossings, {name}", statuses,
              f"crossings in the summaries: {summary_total}; track frames; {base_note}")

    # review items: A claims (C is a subset), B windows, D at-a-marking items
    claims = list(csv.DictReader((HOME / "validation/sample.csv").open(encoding="utf-8")))
    law = {r["claim_id"] for r in csv.DictReader((HOME / "law_check/form/law/sample.csv").open(encoding="utf-8"))}
    windows = list(csv.DictReader((HOME / "audit_check/sample.csv").open(encoding="utf-8")))
    marking = list(csv.DictReader((HOME / "marking_check/marking_clips.csv").open(encoding="utf-8")))
    every = bundle["per_person"].drop_duplicates(["video_key", "person_id"])
    frames = {(r.video_key, int(r.person_id)): (int(r.track_start_frame) + 1, int(r.track_end_frame) + 1)
              for r in every.itertuples()}

    def item_rows(task: str, items: list[tuple[str, str, int | None, int | None]]) -> list[dict]:
        statuses = []
        for item, key, first, last in items:
            s = place(key, first, last, segments, rates, average) if first is not None else {
                "status": "unknown_frames", "changed": key not in seen, "part_start": "", "frame_shift": ""}
            statuses.append(s)
            details.append({"group": f"task {task}", "item": item, "video_key": key, **s})
        return statuses

    a_items = [(r["claim_id"], r["video_key"], *frames.get((r["video_key"], int(r["person_id"])), (None, None)))
               for r in claims]
    tally("task A claims", item_rows("A", a_items), "track frames of the claimed person")
    tally("task C (claims of A with law conditions)", [s for (i, *_), s in zip(a_items, [
        place(k, f, la, segments, rates, average) for _, k, f, la in a_items]) if i in law])
    b_status = []
    for r in windows:  # the windows are times in the upload: placed by seconds, no rate needed
        VIDEO_IDS.setdefault(r["video_key"], r["video_id"])
        video, start, end = run_segment(r["video_key"])
        spans = segments.get(video, [])
        if (start, end) in spans:
            st = {"status": "same", "changed": False, "part_start": start, "frame_shift": 0}
        else:
            t0 = float(r["start_second"])
            st = these_cuts(r["video_key"], by_seconds(start, end, spans, t0, t0 + float(r["seconds"]) - 1e-6))
            st["by"] = "seconds"
        b_status.append(st)
        details.append({"group": "task B", "item": r["window_id"], "video_key": r["video_key"], **st})
    tally("task B audit windows", b_status, "the window's seconds")
    excluded = set(box_exclusions())
    keys_d = {r["claim_id"]: r["video_key"]
              for r in csv.DictReader((HOME / "marking_check/marking_sample.csv").open(encoding="utf-8"))}
    d_items = [(r["claim_id"], keys_d[r["claim_id"]], int(r["track_start_frame"]) + 1,
                int(r["track_end_frame"]) + 1) for r in marking]
    d_status = []
    for r in marking:
        VIDEO_IDS.setdefault(keys_d[r["claim_id"]], r["video_id"])
    for item, key, first, last in d_items:
        if key in excluded:  # withdrawn segment: its box file is gone from the data set
            s = these_cuts(key, {"status": "in_cut", "changed": True, "part_start": "", "frame_shift": "",
                                 "withdrawn": True})
            details.append({"group": "task D", "item": item, "video_key": key, **s})
        else:
            s = item_rows("D", [(item, key, first, last)])[0]
        d_status.append(s)
    tally("task D at-a-marking items", d_status, "track frames; withdrawn segments count as in_cut")

    stamp = args.date
    fields = ["group", "n", "on_changed_segment", "changed_by_these_cuts", "with_a_later_part", "later_part",
              "in_cut", "later_part_approx", "in_cut_approx", "same_part_approx", "no_rate", "note"]
    with (out / f"split_{stamp}.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    keys = ["group", "item", "video_key", "status", "changed", "part_start", "frame_shift", "frames_in_no_part",
            "has_later_part", "withdrawn", "by", "these_cuts"]
    with (out / f"split_items_{stamp}.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows([d for d in details if d.get("changed")])
    extra = {"cross_check": cross_check(args.changed_list, seen, seg_status) if args.changed_list else None,
             "recut_parts": recut_parts(args.changed_list, seen, details) if args.changed_list else None}
    write_unseeked(out / f"unseeked_{stamp}.csv", out / f"unseeked_items_{stamp}.csv", seen, people, rates, average,
                   claims, windows, law, keys_d)
    sources = {"mapping": str(mapping), "mapping_sha256": hashlib.sha256(mapping.read_bytes()).hexdigest(),
               "mapping_blob": git_blob(mapping.read_bytes()),
               "mapping_commit": git_out(checkout, "log", "-1", "--format=%H", "--", "mapping.csv"),
               "mapping_blob_at_head": git_out(checkout, "rev-parse", "HEAD:mapping.csv"),
               "before_mapping_sha256": hashlib.sha256(args.before.read_bytes()).hexdigest() if args.before else None,
               "helper_commit": box_timing.helper_commit(), "helper_blob": box_timing.helper_blob(),
               "helper_tested": box_timing.helper_blob() == box_timing.TESTED_BLOB}
    sources["mapping_is_committed"] = sources["mapping_blob"] == sources["mapping_blob_at_head"]
    extra["sources"] = sources
    extra["outputs_of_this_run"] = [f"split_{stamp}.csv", f"split_items_{stamp}.csv", f"unseeked_{stamp}.csv",
                                    f"unseeked_items_{stamp}.csv", "review_item_runs.csv", "split_log_check.json",
                                    f"split_checks_{stamp}.json"] + (["marking_clips_parts (--annotated)"]
                                                                     if args.annotate else [])
    extra["review_item_runs"] = {f"{t}: {st}": n for (t, st), n in sorted(
        review_item_runs(out / "review_item_runs.csv", chosen, claims, keys_d).items())}
    (out / f"split_checks_{stamp}.json").write_text(json.dumps(extra, indent=1), encoding="utf-8")
    split_log = args.split_log or checkout / "_output" / "csv_split_log.csv"
    log = check_split_log(split_log, segments, rates)
    if args.changed_list:  # the data set's list of the applied cuts is the reference; the checkout's log may be newer
        log = {**check_split_list(args.changed_list, segments, rates),
               "split_log_in_checkout": {k: v for k, v in log.items() if k in ("checked", "mismatches", "note")}}
    log.update({**sources, "rates": str(rates_path), "videos_with_rate": len(rates)})
    (out / "split_log_check.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
    for row in rows:
        print(row)
    print("split log check:", {k: log[k] for k in ("checked", "mismatches", "no_rate") if k in log})

    if args.annotate:
        target = args.annotated or args.annotate.with_name(args.annotate.stem + "_parts.csv")
        source = list(csv.DictReader(args.annotate.open(encoding="utf-8")))
        with target.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(source[0]) + [
                "video_key", "part_status", "status_by", "part_start", "frame_shift", "current_spans"])
            writer.writeheader()
            for r, (_, key, *_), s in zip(source, d_items, d_status):
                # the job decides with r read from the header; part_status here is the laptop's reading
                status = "withdrawn" if key in excluded else s["status"]
                writer.writerow({**r, "video_key": key, "part_status": status, "status_by": s.get("by", ""),
                                 "part_start": s["part_start"], "frame_shift": s["frame_shift"],
                                 "current_spans": json.dumps(segments.get(r["video_id"], []))})
        print("annotated:", target)
        if args.gate:
            gate_items(args, bundle, target, segments)


def gate_items(args, bundle, annotated: Path, segments: dict) -> None:
    """Rows for the timing check: task D items from the annotated list, task A claims from the run's details."""
    by_id = {r["claim_id"]: r for r in csv.DictReader(annotated.open(encoding="utf-8"))}
    fields = list(next(iter(by_id.values())))
    claims = {r["claim_id"]: r for r in csv.DictReader((HOME / "validation/sample.csv").open(encoding="utf-8"))}
    rows = []
    for item in args.gate:
        if item in by_id:
            rows.append(by_id[item])
            continue
        claim = claims[item]
        payload = bundle["details"][(claim["machine"], claim["run"], claim["video_key"])]
        person = next(p for p in payload["result"]["person_decisions"] if str(p["person_id"]) == claim["person_id"])
        event, segment = person["event"], payload["segment"]
        rows.append({"claim_id": item, "video_id": segment["video_id"], "segment_start": segment["start_second"],
                     "fps": payload["fps"], "person_id": person["person_id"],
                     "track_start_frame": event["start_frame"], "track_end_frame": event["end_frame"],
                     "transition_start_frame": event["transition_start_frame"],
                     "event": json.dumps(event, sort_keys=True),
                     "output_frames": (payload.get("trim") or {}).get("output_frames", ""),
                     "crossing_method": payload.get("crossing_method", ""), "video_key": claim["video_key"],
                     "part_status": "", "status_by": "", "part_start": "", "frame_shift": "",
                     "current_spans": json.dumps(segments.get(segment["video_id"], []))})
    with args.gate_out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print("gate items:", args.gate_out, [r["claim_id"] for r in rows])


def summary_base(per_person: pd.DataFrame, seen: dict, runs_of: dict) -> tuple[pd.DataFrame, str]:
    """The judged people of the run each summary counted (scripts/crowd/counted_runs.py). Segments whose counted run
    is not available are left out and counted in the note."""
    status = counted_runs(per_person, seen, runs_of)
    people = counted_people(per_person, seen, status)
    people = people[people.jaywalking_label.isin(LABELS)]
    missing = [k for k, c in status.items() if c.status == "missing"]
    missing_crossings = sum(int(seen[k]["jaywalking"]) + int(seen[k]["compliant"]) for k in missing)
    return people, (f"base: the run each summary counted; {len(missing)} segments ({missing_crossings} "
                    "crossings) have no such run in the per-person table and are left out")


def review_item_runs(target: Path, chosen: dict, claims: list, keys_d: dict) -> Counter:
    """For each review item of tasks A and D (item lists only): is its person in the run the summary of its segment
    counted, in another run of that segment, or on a segment whose counted run is not in the per-person table."""
    marking = {r["claim_id"]: r for r in csv.DictReader((HOME / "marking_check/marking_sample.csv").open(
        encoding="utf-8")) if r["claim_id"] in keys_d}
    tally: Counter = Counter()
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["task", "item", "video_key", "person_id", "item_machine", "item_run", "counted_machine",
                         "counted_run", "status"])
        for task, rows in (("A", claims), ("D", marking.values())):
            for r in rows:
                counted = chosen.get(r["video_key"])
                if counted is None:
                    status = "segment not analysed"
                elif counted.status == "missing":
                    status = "segment without the counted run"
                elif counted.status == "zero":
                    status = "other run (the summary counted no judged crossing)"
                else:
                    status = "counted run" if (r["machine"], r["run"]) == counted.run else "other run"
                pair = counted.run if counted is not None and counted.run else ("", "")
                writer.writerow([task, r["claim_id"], r["video_key"], r["person_id"], r["machine"], r["run"],
                                 pair[0], pair[1], status])
                tally[(task, status)] += 1
    return tally


def cross_check(listing: Path, seen: dict, seg_status: dict) -> dict:
    """Analysed segments whose box file the data set lists as changed by the cuts, against our own list of segments
    changed by these cuts (still in the mapping just before them, not in the current one), both directions."""
    listed = {}
    for row in csv.DictReader(listing.open(encoding="utf-8")):
        start = row["file"][len(row["video_id"]) + 1:].split("_")[0]
        listed.setdefault((row["video_id"], int(start)), set()).add(row["change"])
    ours = {key for key, s in seg_status.items() if s.get("these_cuts")}
    theirs = {key for key in seen if run_segment(key)[:2] in listed}
    return {"listed_files": sum(1 for _ in csv.DictReader(listing.open(encoding="utf-8"))),
            "analysed_segments_listed": len(theirs), "ours_changed_by_these_cuts": len(ours),
            "in_both": len(ours & theirs), "listed_not_ours": sorted(theirs - ours),
            "listed_not_ours_changes": {k: sorted(listed[run_segment(k)[:2]]) for k in sorted(theirs - ours)},
            "ours_not_listed": sorted(ours - theirs)}


def recut_parts(listing: Path, seen: dict, details: list) -> dict:
    """Records of ours on the parts the data set re-cut by one frame (frame-count k is now old k + 1)."""
    rows = csv.DictReader(listing.open(encoding="utf-8"))
    parts = {(r["video_id"], int(r["new_segment"].split("-")[0])) for r in rows if r["change"] == "recut_one_frame"}
    on_segment = sorted(k for k in seen if run_segment(k)[:2] in parts)
    records = [{"group": d["group"], "item": d["item"], "status": d["status"], "part_start": d["part_start"]}
               for d in details
               if d.get("video_key") and (run_segment(d["video_key"])[0], d.get("part_start")) in parts]
    return {"parts": sorted(f"{v}_{s}" for v, s in parts), "analysed_segments_starting_there": on_segment,
            "records_resolved_into_them": records}


def nominal(average: float) -> float:
    """r guessed from a run's average rate as the helper's clip_fps corrects a printed rate (approximate)."""
    for x in (23, 24, 25, 30, 50, 60):
        if abs(average - x * 1000 / 1001) < 0.01:
            return x * 1000 / 1001
    return round(average, 3)


def write_unseeked(target: Path, items_target: Path, seen: dict, people: pd.DataFrame, rates: dict, average: dict,
                   claims: list, windows: list, law: set, keys_d: dict) -> None:
    """Segments MoviePy did not seek to (start x r at most 100 frames) with start x r not whole: there CROWD's clip
    starts at the frame before the start, and the reported run's segment video (index mode, round(start x average))
    one frame after it. Exact r where the rate table has it, else the run's average rate corrected to a standard
    rate (approximate)."""
    helper = box_timing.helper()
    hit = {}
    for key in seen:
        video, start, _ = run_segment(key)
        if start == 0:
            continue
        exact = video in rates
        rate = rates.get(video) or (nominal(average[key]) if key in average else None)
        if rate is None or helper.moviepy_seeks(start, rate) or abs(start * rate - round(start * rate)) < 1e-6:
            continue
        hit[key] = {"rate": round(rate, 5), "exact": exact, "start": start}
    by_rate = Counter((v["rate"], v["exact"]) for v in hit.values())
    judged = people[people.video_key.isin(hit)].jaywalking_label.value_counts().to_dict()
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["rate", "rate_exact", "segments", "starts", "note"])
        for (rate, exact), n in sorted(by_rate.items()):
            starts = sorted({v["start"] for v in hit.values() if v["rate"] == rate and v["exact"] == exact})
            writer.writerow([rate, exact, n, " ".join(map(str, starts)), ""])
        writer.writerow(["all", "", len(hit), "", f"judged crossings: unmarked {judged.get('JAYWALKING', 0)}, "
                         f"at a marking {judged.get('COMPLIANT', 0)}"])
    items = [("A" + ("+C" if r["claim_id"] in law else ""), r["claim_id"], r["video_key"]) for r in claims]
    items += [("B", r["window_id"], r["video_key"]) for r in windows]
    items += [("D", item, key) for item, key in keys_d.items()]
    with items_target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["task", "item", "video_key", "rate", "rate_exact"])
        for task, item, key in items:
            if key in hit:
                writer.writerow([task, item, key, hit[key]["rate"], hit[key]["exact"]])


def box_exclusions() -> list[str]:
    from exclusions import excluded_keys

    return sorted(excluded_keys())


if __name__ == "__main__":
    main()
