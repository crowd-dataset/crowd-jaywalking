"""Which results of this project used CROWD box files that were later repaired, re-cut or deleted.

CROWD's list of changed box files (one row per file: change, the split that made it, old and new segment) is joined
to the stage 1 details of every run kept on the laptop (`~/crowd-jaywalking-results/<machine>/<run>/details/`, one
JSON per segment: the track file read, whether it was downloaded in the run or taken from the run's cache, the frame
rate, the people and their frames) and to the item lists of the hand checks and the street audit. Reads only files on
the laptop; writes small CSV and JSON tables.

    python3 scripts/crowd/box_file_changes.py --output-dir work/bbox_change

Tables:
  runs_provenance.csv       per run: segments, when its details were written, how the track files were obtained
  affected_provenance.csv   per analysed segment that meets a changed file: the track file each run read and when
  cut_seconds.csv           segments whose mapping lost seconds at a cut: the seconds, crossings and items in them
  recut_one_frame.csv       segments re-cut by at most one frame: their frame-exact products
  deleted_segments.csv      segments whose box file was deleted: counts, review items, audit windows, kept files
  deleted_by_country.csv    the same per country and locality
  review_items_affected.csv every hand-check item or audit window on a changed segment
  clip_frame_offsets.csv    per claim of the review form: the first frame the clip cutter's seek gives, predicted
"""

import argparse
import collections
import csv
import glob
import json
import math
import os
import re
import time
from fractions import Fraction
from pathlib import Path

HOME = Path.home() / "crowd-jaywalking-results"
KEY = re.compile(r"^crowd_(.+)_s(\d{6})_e(\d{6})$")
WINDOW_START = time.mktime(time.strptime("2026-12-06 21:00", "%Y-%m-%d %H:%M"))  # laptop local time (CET)
WINDOW_END = time.mktime(time.strptime("2026-12-08 21:30", "%Y-%m-%d %H:%M"))
LABELS = ("JAYWALKING", "COMPLIANT")
# frame rates that are exact nominal rates of common streams (the rate the details give equals r for these when the
# stream is constant-rate); any other value may be an average that differs from the stream's nominal rate
STANDARD = {Fraction(24000, 1001), Fraction(24), Fraction(25), Fraction(30000, 1001), Fraction(30), Fraction(50),
            Fraction(60000, 1001), Fraction(60), Fraction(48), Fraction(15), Fraction(20), Fraction(12)}


def read_csv(path):
    with open(path, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows, columns=None):
    columns = columns or (list(rows[0]) if rows else ["empty"])
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{path}: {len(rows)} rows")


def stamp(seconds):
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(seconds))


def nominal(fps):
    """The standard rate a details fps equals to 1e-6, else None."""
    for r in STANDARD:
        if abs(float(r) - fps) < 1e-6:
            return r
    return None


def scan_details(root):
    """Every details JSON of every run on the laptop: one record per (run, segment)."""
    out = []
    for path in sorted(glob.glob(str(root / "*" / "*" / "details" / "*.json"))):
        parts = Path(path).parts
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        seg = d.get("segment", {})
        trim = d.get("trim") or {}
        persons = []
        for p in (d.get("result") or {}).get("person_decisions", []):
            if p.get("label") in LABELS and p.get("event"):
                e = p["event"]
                persons.append({k: e.get(k) for k in ("start_frame", "end_frame", "transition_start_frame",
                                                      "transition_end_frame")} | {"person_id": p["person_id"],
                                                                                  "label": p["label"]})
        out.append({"machine": parts[-4], "run": parts[-3], "video_key": d["video_key"],
                    "mtime": os.path.getmtime(path), "tracks_source": d.get("tracks_source", ""),
                    "track_file": os.path.basename(d.get("precomputed_tracks") or ""),
                    "track_path": d.get("precomputed_tracks") or "", "fps": float(d.get("fps") or 0),
                    "start": seg.get("start_second"), "end": seg.get("end_second"),
                    "output_frames": trim.get("output_frames"), "persons": persons,
                    "evidence": sorted(os.listdir(Path(path).parents[1] / "evidence" / d["video_key"]))
                    if (Path(path).parents[1] / "evidence" / d["video_key"]).is_dir() else [],
                    "tracking_kept": (Path(path).parents[1] / "tracking" / f"{d['video_key']}.csv").is_file()})
    return out


def counted_detail(records, summary):
    """The details of the run that the summary counted: the first of its runs, on its machine, that has the segment."""
    machine = summary["summary"].split("_")[0]
    for run in summary["runs"]:
        for r in records:
            if r["machine"] == machine and r["run"] == run:
                return r
    raise SystemExit(f"no details of {summary['video_key']} in the runs of summary_{summary['summary']}")


def summaries(stats):
    segs = {}
    for f in sorted(glob.glob(str(stats / "summary_*.json"))):
        payload = json.loads(Path(f).read_text(encoding="utf-8"))
        for s in payload["segments"]:
            segs.setdefault(s["video_key"], dict(s, summary=os.path.basename(f)[8:-5],
                                                 runs=list(payload["failed_by_run"])))
    return segs


def interval(text):
    a, b = text.split("-")
    return int(a), int(b)


def minus(span, holes):
    """Parts of span [a, b) not covered by any interval in holes."""
    out, (a, b) = [], span
    for c, d in sorted(holes):
        if d <= a or c >= b:
            continue
        if c > a:
            out.append((a, c))
        a = max(a, d)
    if a < b:
        out.append((a, b))
    return out


def overlaps(a, b, spans):
    return any(a < d and c < b for c, d in spans)


def review_items():
    a = read_csv(HOME / "validation/sample.csv")
    b = read_csv(HOME / "audit_check/sample.csv")
    c = {r["claim_id"] for r in read_csv(HOME / "law_check/form/law/sample.csv")}
    d = read_csv(HOME / "marking_check/marking_sample.csv")
    items = []
    for r in a:
        items.append({"task": "A", "item": r["claim_id"], "video_key": r["video_key"], "person_id": r["person_id"],
                      "in_task_C": r["claim_id"] in c})
    for r in b:
        items.append({"task": "B", "item": r["window_id"], "video_key": r["video_key"],
                      "start_second": r["start_second"],
                      "seconds": r["seconds"]})
    for r in d:
        items.append({"task": "D", "item": r["claim_id"], "video_key": r["video_key"], "person_id": r["person_id"]})
    return items


def clip_offset(start_second, fps, first_frame):
    """Predicted offset (frames) of the first frame of a review clip against CROWD's frame rule.

    The cutter seeks to f"{S + first / fps:.3f}" and ffmpeg keeps the first frame at or after that time; CROWD's
    frame k is the (k-1)-th frame after the first frame at or after S. Assumes a constant-rate stream at r = fps
    whose first frame is at 0 (only then is the prediction exact); None when fps is not a standard rate.
    """
    r = nominal(fps)
    if r is None:
        return None
    c = math.ceil(Fraction(start_second) * r)            # index of the first frame at or after S
    target = c + first_frame                             # CROWD frame first_frame + 1
    ss = Fraction(f"{start_second + first_frame / fps:.3f}")
    got = math.ceil(ss * r)                              # first frame at or after the seek time
    return got - target


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, required=True)
    here = Path("work/bbox_change")
    parser.add_argument("--changed", type=Path, default=here / "changed_bbox_2026-12-08.csv")
    parser.add_argument("--intersect", type=Path, default=here / "intersect_segments.csv")
    parser.add_argument("--stats", type=Path, default=Path("paper_data/stats"))
    parser.add_argument("--windows", type=Path, default=HOME / "audit/audit_windows.csv")
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    changed = read_csv(args.changed)
    inter = read_csv(args.intersect)
    segs = summaries(args.stats)
    details = scan_details(HOME)
    by_key = collections.defaultdict(list)
    for r in details:
        by_key[r["video_key"]].append(r)
    print(f"details {len(details)} in {len({(r['machine'], r['run']) for r in details})} runs; counted segments "
          f"{len(segs)}, with details {sum(k in by_key for k in segs)}")
    counted = {k: counted_detail(by_key[k], s) for k, s in segs.items() if k in by_key}

    # ---- runs
    runs = collections.defaultdict(list)
    for r in details:
        runs[(r["machine"], r["run"])].append(r)
    counted_runs = collections.Counter((r["machine"], r["run"]) for r in counted.values())
    rows = []
    for (m, run), rs in sorted(runs.items()):
        manifest = HOME / m / run / "run_manifest.json"
        sha = json.loads(manifest.read_text())["mapping_sha256"][:12] if manifest.is_file() else ""
        src = collections.Counter(r["tracks_source"] for r in rs)
        folders = collections.Counter(str(Path(r["track_path"]).parent) for r in rs if r["track_path"])
        rows.append({"machine": m, "run": run, "segments": len(rs), "counted_segments": counted_runs[(m, run)],
                     "details_first": stamp(min(r["mtime"] for r in rs)),
                     "details_last": stamp(max(r["mtime"] for r in rs)),
                     "any_in_window": any(WINDOW_START <= r["mtime"] <= WINDOW_END for r in rs),
                     "precomputed_ftp": src["precomputed_ftp"], "precomputed_cache": src["precomputed_cache"],
                     "other_source": sum(v for k, v in src.items()
                                         if k not in ("precomputed_ftp", "precomputed_cache")),
                     "track_folder": "; ".join(f for f, _ in folders.most_common(3)), "mapping_sha256": sha,
                     "tracking_kept_on_laptop": sum(r["tracking_kept"] for r in rs),
                     "segments_with_evidence_on_laptop": sum(bool(r["evidence"]) for r in rs)})
    write_csv(out / "runs_provenance.csv", rows)

    # ---- affected segments: which file each run read and when
    items = review_items()
    by_item_key = collections.defaultdict(list)
    for it in items:
        by_item_key[it["video_key"]].append(it)
    windows = read_csv(args.windows)
    win_by_key = collections.defaultdict(list)
    for w in windows:
        win_by_key[w["video_key"]].append(w)
    rows = []
    for x in inter:
        k = x["video_key"]
        for r in by_key.get(k, []):
            rows.append({"change": x["change"], "made_by": x["made_by"], "changed_file": x["file"],
                         "video_key": k, "match": x["match"], "machine": r["machine"], "run": r["run"],
                         "counted_run": counted.get(k) is r, "file_read": r["track_file"],
                         "tracks_source": r["tracks_source"], "details_written": stamp(r["mtime"]),
                         "read_in_window": WINDOW_START <= r["mtime"] <= WINDOW_END,
                         "same_name_as_changed": r["track_file"] == x["file"]})
    write_csv(out / "affected_provenance.csv", rows)

    # ---- B: seconds lost at a cut (rule 1 exception)
    by_video = collections.defaultdict(list)
    for c in changed:
        by_video[c["video_id"]].append(c)
    rows = []
    cut_keys = sorted({x["video_key"] for x in inter if x["change"] in ("repaired_shortened", "repaired_split")})
    for k in cut_keys:
        vid, s, e = KEY.match(k).group(1), int(KEY.match(k).group(2)), int(KEY.match(k).group(3))
        old = [interval(c["old_segment"]) for c in by_video[vid] if c["old_segment"]]
        new = [interval(c["new_segment"]) for c in by_video[vid] if c["new_segment"] and c["change"] != "deleted"]
        lost_12_08 = [p for o in set(old) for p in minus(o, new)]
        ours = (s, e - 1)  # the run cut the segment one second before its mapped end
        lost_in_ours = [(max(a, ours[0]), min(b, ours[1])) for a, b in lost_12_08 if a < ours[1] and b > ours[0]]
        outside_before = minus(ours, old)  # seconds of our segment already outside the mapping before the repair
        r = counted.get(k)
        hits, near = [], []
        for p in (r["persons"] if r else []):
            t0, t1 = s + p["start_frame"] / r["fps"], s + p["end_frame"] / r["fps"]
            if overlaps(t0, t1, lost_in_ours):
                hits.append(f"{p['label']}:{p['person_id']}@{t0:.1f}-{t1:.1f}s")
            if overlaps(t0, t1, outside_before):
                near.append(f"{p['label']}:{p['person_id']}@{t0:.1f}-{t1:.1f}s")
        wins = [w["clip_id"] for w in win_by_key.get(k, [])
                if overlaps(int(w["start_second"]), int(w["start_second"]) + int(w["seconds"]), lost_in_ours)]
        its = [f"{i['task']}:{i['item']}" for i in by_item_key.get(k, [])]
        sm = segs[k]
        rows.append({"video_key": k, "country": sm["country"], "locality": sm["locality"], "hours": sm["hours"],
                     "compliant": sm["compliant"], "jaywalking": sm["jaywalking"],
                     "old_segments_12_06": " ".join(f"{a}-{b}" for a, b in sorted(set(old))),
                     "new_segments": " ".join(f"{a}-{b}" for a, b in sorted(set(new))),
                     "lost_seconds_in_ours": " ".join(f"{a}-{b}" for a, b in lost_in_ours),
                     "lost_hours": round(sum(b - a for a, b in lost_in_ours) / 3600, 5),
                     "crossings_in_lost_seconds": " ".join(hits) or "none",
                     "already_outside_mapping_before_repair": " ".join(f"{a}-{b}" for a, b in outside_before),
                     "crossings_in_those": " ".join(near) or "none",
                     "audit_windows_in_lost_seconds": " ".join(wins) or "none",
                     "audit_windows_on_segment": len(win_by_key.get(k, [])),
                     "review_items_on_segment": " ".join(its) or "none"})
    write_csv(out / "cut_seconds.csv", rows)

    # ---- C: 10-23 and 11-28 re-cuts
    rows = []
    for x in inter:
        if x["made_by"] not in ("2026-10-23 split", "2026-11-28 split"):
            continue
        k = x["video_key"]
        r = counted.get(k)
        rows.append({"video_key": k, "changed_file": x["file"], "made_by": x["made_by"], "match": x["match"],
                     "country": x["country"], "compliant": x["compliant"], "jaywalking": x["jaywalking"],
                     "run": f"{r['machine']}/{r['run']}" if r else "", "file_read": r["track_file"] if r else "",
                     "read_at": stamp(r["mtime"]) if r else "",
                     "read_after_split": (r["mtime"] > time.mktime(time.strptime(x["made_by"][:10], "%Y-%m-%d")))
                     if r else "",
                     "views_on_laptop": len(r["evidence"]) if r else 0,
                     "trimmed_track_on_laptop": r["tracking_kept"] if r else False,
                     "audit_windows": " ".join(w["clip_id"] for w in win_by_key.get(k, [])) or "none",
                     "review_items": " ".join(f"{i['task']}:{i['item']}" for i in by_item_key.get(k, [])) or "none"})
    write_csv(out / "recut_one_frame.csv", rows)

    # ---- D: deleted
    rows = []
    for x in inter:
        if x["change"] != "deleted":
            continue
        k = x["video_key"]
        r = counted.get(k)
        its = by_item_key.get(k, [])
        rows.append({"video_key": k, "file": x["file"], "country": x["country"], "locality": x["locality"],
                     "hours": x["hours"], "tracked": x["tracked"], "detected": x["detected"],
                     "compliant": x["compliant"], "jaywalking": x["jaywalking"], "uncertain": x["uncertain"],
                     "summary": x["summaries"], "run": f"{r['machine']}/{r['run']}" if r else "",
                     "file_read": r["track_file"] if r else "", "read_at": stamp(r["mtime"]) if r else "",
                     "tracks_source": r["tracks_source"] if r else "",
                     "audit_windows": len(win_by_key.get(k, [])),
                     "audit_window_ids": " ".join(w["clip_id"] for w in win_by_key.get(k, [])),
                     "task_A": " ".join(i["item"] for i in its if i["task"] == "A"),
                     "task_C": " ".join(i["item"] for i in its if i["task"] == "A" and i["in_task_C"]),
                     "task_B": " ".join(i["item"] for i in its if i["task"] == "B"),
                     "task_D": " ".join(i["item"] for i in its if i["task"] == "D"),
                     "trimmed_track_on_laptop": r["tracking_kept"] if r else False,
                     "trimmed_track_path": f"{r['machine']}:{r['run']}/tracking/{k}.csv" if r else "",
                     "views_on_laptop": len(r["evidence"]) if r else 0,
                     "people_with_views_on_laptop":
                         len({e.split('_transition')[0] for e in r["evidence"]}) if r else 0})
    write_csv(out / "deleted_segments.csv", rows)
    agg = collections.defaultdict(lambda: collections.Counter())
    for r in rows:
        for level in (("country", r["country"], ""), ("locality", r["country"], r["locality"])):
            a = agg[level]
            a["segments"] += 1
            a["hours"] += float(r["hours"])
            for f in ("compliant", "jaywalking", "uncertain", "detected", "audit_windows"):
                a[f] += int(r[f])
    write_csv(out / "deleted_by_country.csv",
              [{"level": lv, "country": c, "locality": loc, **{k: round(v, 4) for k, v in a.items()}}
               for (lv, c, loc), a in sorted(agg.items())])

    # ---- every review item or audit window on a changed segment
    rows = []
    for x in inter:
        for i in by_item_key.get(x["video_key"], []):
            rows.append({"change": x["change"], "made_by": x["made_by"], "video_key": x["video_key"], **i})
    write_csv(out / "review_items_affected.csv", rows)

    # ---- E: predicted first-frame offset of the review clips (task A, and task D if cut the same way)
    rows = []
    for i in items:
        if i["task"] not in ("A", "D"):
            continue
        r = counted.get(i["video_key"])
        if not r:
            continue
        p = next((p for p in r["persons"] if str(p["person_id"]) == str(i["person_id"])), None)
        if not p:
            continue
        fps = r["fps"]
        first, last, step_on = p["start_frame"], p["end_frame"], p["transition_start_frame"]
        start = max(0, first - int(2.0 * fps))
        end = last + int(2.0 * fps)
        if (end - start) / fps > 14.0:
            start = max(start, step_on - int(14.0 * fps / 2))
        off = clip_offset(int(r["start"]), fps, start)
        near = min(STANDARD, key=lambda q: abs(float(q) - fps))
        c = math.ceil(Fraction(int(r["start"])) * near)
        assumed = math.ceil(Fraction(f"{int(r['start']) + start / fps:.3f}") * near) - (c + start)
        rows.append({"task": i["task"], "item": i["item"], "video_key": i["video_key"], "fps": round(fps, 6),
                     "standard_rate": nominal(fps) is not None, "segment_start": r["start"], "clip_first_frame": start,
                     "predicted_offset_frames": "" if off is None else off,
                     "nearest_standard_rate": f"{near.numerator}/{near.denominator}",
                     "offset_if_r_is_nearest_standard": assumed})
    write_csv(out / "clip_frame_offsets.csv", rows)

    # ---- E: all judged crossings by frame-rate class and segment start (stage 1 cut and clip cutter)
    tally = collections.Counter()
    for k, r in counted.items():
        n = len(r["persons"])
        std = nominal(r["fps"])
        aligned = std is not None and (Fraction(int(r["start"])) * std).denominator == 1
        tally[("standard" if std else "other", "start 0" if int(r["start"]) == 0 else "start > 0",
               "S*r integer" if aligned else "S*r not integer")] += n
    # offsets against the rule, per judged crossing: (a) stage 1's first segment frame round(S * fps) against
    # ceil(S * r); (b) the clip cutter's first frame for a clip that starts at the person's first frame minus 2 s.
    # For a rate that is not a standard one, r is taken as the nearest standard rate (an assumption: the stream's
    # real nominal rate is in its header, which is not read here).
    stage1, cutter = collections.Counter(), collections.Counter()
    worst = {"stage1": (0, ""), "cutter": (0, "")}
    for k, r in counted.items():
        if not r["persons"]:
            continue
        fps, S = r["fps"], int(r["start"])
        std = nominal(fps)
        rate = std or min(STANDARD, key=lambda q: abs(float(q) - fps))
        cls = ("standard" if std else "within 0.01 of a standard rate (r assumed that rate)"
               if abs(float(rate) - fps) < 0.01 else "other (r assumed nearest standard rate)")
        off1 = round(S * fps) - math.ceil(Fraction(S) * rate)
        for p in r["persons"]:
            stage1[(cls, off1 if abs(off1) <= 2 else ("<= -3" if off1 < 0 else ">= 3"))] += 1
            if abs(off1) > abs(worst["stage1"][0]):
                worst["stage1"] = (off1, f"{k} fps {fps:.4f}")
            first = max(0, p["start_frame"] - int(2.0 * fps))
            c = math.ceil(Fraction(S) * rate)
            got = math.ceil(Fraction(f"{S + first / fps:.3f}") * rate)
            off2 = got - (c + first)
            cutter[(cls, off2 if abs(off2) <= 2 else ("<= -3" if off2 < 0 else ">= 3"))] += 1
            if abs(off2) > abs(worst["cutter"][0]):
                worst["cutter"] = (off2, f"{k} person {p['person_id']} fps {fps:.4f} first frame {first}")
    fps_other = collections.Counter(round(r["fps"], 3) for r in counted.values() if nominal(r["fps"]) is None
                                    for _ in r["persons"])
    summary = {"crossings_by_rate_and_start": {" | ".join(k): v for k, v in sorted(tally.items())},
               "nonstandard_fps_values_by_crossings": dict(fps_other.most_common(40)),
               "stage1_first_frame_offset_by_crossings":
                   {f"{a} | {b}": v for (a, b), v in sorted(stage1.items(), key=str)},
               "clip_cutter_offset_by_crossings": {f"{a} | {b}": v for (a, b), v in sorted(cutter.items(), key=str)},
               "largest_offsets": worst,
               "written": time.strftime("%Y-%m-%d %H:%M:%S %Z")}
    (out / "frame_rule_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary["crossings_by_rate_and_start"], indent=1))


if __name__ == "__main__":
    main()
