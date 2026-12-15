"""Segments whose CROWD box file was cut out of a longer file at the rate in that file's name, so that its rows run
ahead of the video frames ("box lead"), and what they weigh in the reported results.

CROWD cut some box files out of longer ones ({video}_{s0}_{F}.csv) at the rate F in the file name, while the upload
runs at r (often 30000/1001). In such a part the box row of frame-count k belongs to upload frame
first_frame_at(s0) + round((s - s0) F) + k - 1 instead of first_frame_at(s) + k - 1, so the box is

    lead = first_frame_at(s0, r) + round((s - s0) F) - first_frame_at(s, r)

frames ahead of the picture (negative: behind). A segment starting at s is such a part when a cut of a longer file of
its video with s0 < s lies within 1 s before s (the applied cut list of the data set). r is the run's rate, corrected
to the nearest standard rate (x 1000/1001) when within 0.01, as the timing helper corrects a printed rate.

Parts (outputs in --output-dir):
  table      one row per analysed segment that is such a part: lead (frames, seconds), status in the paper (counted,
             excluded, analysed in a run not counted), counts, hours, country, locality, the box file the counted run
             read, overlaps with the irregular-rate segments, the non-seeked segments and the box files changed on
             2026-12-08; summaries by lead class and by country (segment_leads.csv, by_class.csv, by_country.csv,
             overlaps.json)
  sample     judged crossings with a kept context picture: every one in segments with |lead| >= 3 frames, and as many
             from segments with lead 0 (not a part of such a cut), same countries where possible (seed 20261211)
             (picture_sample.csv)
  stage2     stage 1 candidates per hour, share accepted by stage 2 and unmarked share of the accepted, by lead class,
             within videos that have a segment with lead 0 and one with a lead (exploratory); Poisson and binomial
             models with video fixed effects and the lead in seconds, errors clustered by video (stage2.csv,
             stage2_models.csv)
  whatif     the paper's estimators unchanged, on the counted segments without those with |lead| >= 3 and >= 15
             frames: their crossings, hours and the audit windows drawn on them are dropped, as for the segments
             withdrawn earlier (the paper's code takes a country's audit windows from its counted segments) (whatif/)
  compare    the table of the paper's main estimates in the three variants (sensitivity_table.csv)
  repair     segments and hours to analyse again, by machine of the counted run (repair.csv)

    uv run --no-project -p 3.12 --with 'pandas>=3' --with statsmodels --with scipy --with plotly --with kaleido \\
        --with numpyro --with jax --with matplotlib \\
        python scripts/crowd/box_lead.py --output-dir work/box_lead --parts table sample stage2
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

ROOT = HERE.parents[1]
HOME = Path.home() / "crowd-jaywalking-results"
RES = ROOT / "work"
KEY = re.compile(r"^crowd_(.+)_s(\d{6})_e(\d{6})$")
CLASSES = ((0, 0, "0"), (0, 3, "below 3"), (3, 15, "3 to 14"), (15, 45, "15 to 44"), (45, 1e12, "45 and more"))
SEED = 20261211


def first_frame_at(t: float, r: float) -> int:
    """The upload frame a cut at t seconds starts with (CROWD's timing helper: MoviePy reads the first 101 frames,
    later starts are seeked)."""
    if int(r * t + 0.00001) <= 100:
        return int(r * t + 0.00001)
    return int(math.ceil(t * r - 1e-3))


def nominal(average: float) -> float:
    """r from a run's average rate: the x 1000/1001 rate when within 0.01 of one, else the average to three decimals
    (as scripts/crowd/box_parts.py; approximate for irregular-rate uploads)."""
    for x in (23, 24, 25, 30, 50, 60):
        if abs(average - x * 1000 / 1001) < 0.01:
            return x * 1000 / 1001
    return round(average, 3)


def lead_frames(start: float, s0: float, name_rate: float, r: float) -> int:
    return first_frame_at(s0, r) + round((start - s0) * name_rate) - first_frame_at(start, r)


def lead_class(lead: float | None) -> str:
    """Class of |lead| in frames; None (not a part of such a cut) is class "0"."""
    if lead is None:
        return "0"
    a = abs(lead)
    if a == 0:
        return "below 3"  # a part of a cut whose lead rounds to 0
    for low, high, name in CLASSES[1:]:
        if low <= a < high:
            return name
    raise ValueError(lead)


def find_part(video: str, start: float, cuts: dict) -> tuple | None:
    """(s0, F, cut time, source file) of the cut of a longer file of `video` that lies within 1 s before `start`."""
    hits = [c for c in cuts.get(video, []) if c[0] < start and abs(c[2] - start) < 1]
    return min(hits, key=lambda c: abs(c[2] - start)) if hits else None


def read_cuts(path: Path) -> dict:
    cuts: dict = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            video, s0, rate = row["csv_file"][:-4].rsplit("_", 2)
            cuts.setdefault(video, []).append((float(s0), float(rate), float(row["absolute_time_sec"]),
                                               row["csv_file"]))
    return cuts


def unseeked(start: int, r: float) -> bool:
    """A start MoviePy did not seek to (start x r at most 100 frames) with start x r not whole."""
    return start > 0 and int(r * start + 0.00001) <= 100 and abs(start * r - round(start * r)) >= 1e-6


# ---------------------------------------------------------------------------------------------------------- table

def build_table(args) -> "pd.DataFrame":  # noqa: F821
    import pandas as pd
    from counted_runs import counted_runs, load_summaries, with_supplement
    from exclusions import excluded_keys

    paths = sorted(args.stats.glob("summary_*.json"))
    counted, runs_of = load_summaries(paths)
    raw = {}
    for path in paths:
        for s in json.loads(path.read_text(encoding="utf-8"))["segments"]:
            raw.setdefault(s["video_key"], dict(s, summary=path.name))
    fps = pd.read_csv(args.fps)
    cuts = read_cuts(args.cuts)
    rows = []
    for key, average in zip(fps.video_key, fps.fps):
        video, start, end = KEY.match(key).groups()
        start = int(start)
        r = nominal(float(average))
        part = find_part(video, start, cuts)
        rows.append({"video_key": key, "video_id": video, "start": start, "end": int(end), "fps": float(average),
                     "r": r, "is_part": part is not None,
                     "source_file": part[3] if part else "", "s0": part[0] if part else None,
                     "name_rate": part[1] if part else None,
                     "lead_frames": lead_frames(start, part[0], part[1], r) if part else None,
                     "unseeked": unseeked(start, r)})
    seg = pd.DataFrame(rows)
    seg["lead_seconds"] = seg.lead_frames / seg.r
    seg["lead_class"] = [lead_class(None if pd.isna(v) else v) for v in seg.lead_frames]
    excluded = excluded_keys()
    seg["status"] = ["counted" if k in counted else "excluded" if k in excluded else
                     "analysed, not in a summary" for k in seg.video_key]
    for col in ("country", "locality", "hours", "detected", "rejected", "compliant", "jaywalking", "uncertain"):
        seg[col] = [raw.get(k, {}).get(col) for k in seg.video_key]
    seg["summary"] = [raw.get(k, {}).get("summary", "") for k in seg.video_key]
    seg["irregular_rate"] = seg.video_key.isin(set(pd.read_csv(args.class_c).video_key))
    changed = pd.read_csv(RES / "bbox_change/intersect_segments.csv")
    seg["changed_2026_12_08"] = seg.video_key.isin(set(changed.video_key))
    kinds = changed.groupby("video_key").change.agg(lambda x: " ".join(sorted(set(x))))
    seg["changed_kind"] = seg.video_key.map(kinds)
    # the counted run and the box file it read (stage 1 details on the laptop)
    people = with_supplement(pd.read_pickle(args.pickle)["per_person"])
    status = counted_runs(people, counted, runs_of)
    files = []
    for key, summary in zip(seg.video_key, seg.summary):
        c = status.get(key)
        run = c.run if c and c.status == "in_table" else None
        candidates = [run] if run else []
        if not run and summary:
            machine = re.match(r"summary_([a-z0-9]+)", summary).group(1)
            candidates = [(machine, r) for r in json.loads((args.stats / summary).read_text())["failed_by_run"]]
        read, where = "", ""
        for machine, run_name in candidates:
            path = HOME / machine / run_name / "details" / f"{key}.json"
            if path.is_file():
                d = json.loads(path.read_text(encoding="utf-8"))
                read, where = Path(d.get("precomputed_tracks") or "").name, f"{machine}/{run_name}"
                break
        files.append((where, read, c.status if c else ""))
    seg["run"], seg["file_read"], seg["counted_status"] = zip(*files)
    seg["read_part_file"] = [f == f"{v}_{s}_{int(n)}.csv" if isinstance(n, float) and not math.isnan(n) else None
                             for f, v, s, n in zip(seg.file_read, seg.video_id, seg.start, seg.name_rate)]
    return seg


def part_table(args) -> None:
    import pandas as pd
    out = args.output_dir
    seg = build_table(args)
    seg.to_csv(out / "all_segments.csv", index=False)
    parts = seg[seg.is_part]
    parts.to_csv(out / "segment_leads.csv", index=False)
    old = pd.read_csv(RES / "alignment_gate/run_segments_cut_parts.csv")
    both = parts.merge(old, on="video_key", how="outer", indicator=True)
    agree = {"in_both": int((both._merge == "both").sum()), "only_here": int((both._merge == "left_only").sum()),
             "only_earlier_table": int((both._merge == "right_only").sum()),
             "max_abs_difference_frames": float((both.lead_frames - both.predicted_lead_frames).abs().max()),
             "class_changes": int((both.lead_class != [lead_class(v) for v in both.predicted_lead_frames]).sum())}
    order = [c[2] for c in CLASSES]
    counted = seg[seg.status == "counted"].copy()
    counted["unmarked"], counted["marked"] = counted.jaywalking, counted.compliant

    def summarise(frame, by):
        g = frame.groupby(by, dropna=False)
        t = g.agg(segments=("video_key", "size"), videos=("video_id", "nunique"), hours=("hours", "sum"),
                  candidates=("detected", "sum"), rejected=("rejected", "sum"), unmarked=("unmarked", "sum"),
                  marked=("marked", "sum"), uncertain=("uncertain", "sum")).reset_index()
        t["hours"] = t.hours.round(2)
        return t

    by_class = summarise(counted, "lead_class").set_index("lead_class").reindex(order).reset_index()
    by_class.to_csv(out / "by_class.csv", index=False)
    status = parts.groupby(["status", "lead_class"]).size().unstack(fill_value=0)
    status = status.reindex(columns=order[1:], fill_value=0)
    status.to_csv(out / "status_by_class.csv")
    country = summarise(counted, ["country"]).rename(columns=lambda c: f"all_{c}" if c != "country" else c)
    for name, mask in (("ge3", counted.lead_frames.abs() >= 3), ("ge15", counted.lead_frames.abs() >= 15)):
        part = summarise(counted[mask], ["country"]).set_index("country")
        for c in ("segments", "hours", "unmarked", "marked"):
            country[f"{name}_{c}"] = country.country.map(part[c]).fillna(0)
        judged = country[f"{name}_unmarked"] + country[f"{name}_marked"]
        country[f"{name}_share_of_judged"] = (judged / (country.all_unmarked + country.all_marked)).round(4)
        country[f"{name}_share_of_hours"] = (country[f"{name}_hours"] / country.all_hours).round(4)
    country.sort_values("ge3_share_of_judged", ascending=False).to_csv(out / "by_country.csv", index=False)
    p = parts.copy()
    ge3 = p.lead_frames.abs() >= 3
    overlaps = {
        "cut_parts": len(p), "status": p.status.value_counts().to_dict(),
        "status_ge3": p[ge3].status.value_counts().to_dict(),
        "agreement_with_alignment_gate_table": agree,
        "negative_leads": int((p.lead_frames < 0).sum()),
        "counted_run_read_the_part_file": p[p.status == "counted"].read_part_file.value_counts(dropna=False)
        .rename(str).to_dict(),
        "irregular_rate_list": int(seg.irregular_rate.sum()),
        "irregular_rate_and_part": int(p.irregular_rate.sum()),
        "irregular_rate_and_ge3": int(p[ge3].irregular_rate.sum()),
        "unseeked_counted": int(seg[(seg.status == "counted")].unseeked.sum()),
        "unseeked_and_part": int(p.unseeked.sum()), "unseeked_and_ge3": int(p[ge3].unseeked.sum()),
        "changed_2026_12_08_and_part": int(p.changed_2026_12_08.sum()),
        "changed_2026_12_08_and_ge3": int(p[ge3].changed_2026_12_08.sum()),
        "changed_kinds_of_parts": p[p.changed_2026_12_08].changed_kind.value_counts().to_dict(),
        "excluded_and_ge3": int((p[ge3].status == "excluded").sum()),
    }
    (out / "overlaps.json").write_text(json.dumps(overlaps, indent=1, default=str), encoding="utf-8")
    print(json.dumps(overlaps, indent=1, default=str))
    print(by_class.to_string())


# --------------------------------------------------------------------------------------------------------- sample

def part_sample(args) -> None:
    """Every stage-1 candidate with a kept context picture (the picture stage 2 judged, box drawn) in a segment with
    |lead| >= 3, from any run whose details read the part file (the same box file, so the same lead), one picture per
    person (the counted run first); and as many from segments that are not parts of such a cut (lead 0), same
    countries where possible, drawn with the seed."""
    import pandas as pd
    from counted_runs import with_supplement
    out = args.output_dir
    seg = pd.read_csv(out / "all_segments.csv")
    seg = seg[seg.status != "analysed, not in a summary"]
    people = with_supplement(pd.read_pickle(args.pickle)["per_person"])
    label = {(m, r, k, int(i)): lab for m, r, k, i, lab in zip(
        people.machine, people.run, people.video_key, people.person_id, people.jaywalking_label)}
    wanted = {r.video_key: r for r in seg.itertuples() if not r.is_part or abs(r.lead_frames) >= 3}
    rows, seen = [], set()
    for folder in sorted(HOME.glob("*/*/evidence/*")):
        key = folder.name
        if key not in wanted:
            continue
        r = wanted[key]
        machine, run = folder.parts[-4], folder.parts[-3]
        details = HOME / machine / run / "details" / f"{key}.json"
        if not details.is_file():
            continue
        read = Path(json.loads(details.read_text(encoding="utf-8")).get("precomputed_tracks") or "").name
        if r.is_part and read != f"{r.video_id}_{r.start}_{int(r.name_rate)}.csv":
            continue
        for sub in sorted(folder.iterdir()):
            m = re.match(r"person_(\d+)_transition_(\d+)_(\d+)$", sub.name)
            context = sorted(sub.glob("*_context.jpg")) if m else []
            if not context:
                continue
            person = (key, sub.name)
            if person in seen:
                continue
            seen.add(person)
            rows.append({"crossing": f"{machine}/{run}/{key}/{m.group(1)}", "video_key": key, "country": r.country,
                         "counted_run": f"{machine}/{run}" == r.run,
                         "lead_frames": r.lead_frames if r.is_part else 0,
                         "lead_class": r.lead_class if r.is_part else "0",
                         "label": label.get((machine, run, key, int(m.group(1))), ""), "path": str(context[0])})
    pool = pd.DataFrame(rows).sort_values(["counted_run"], ascending=False, kind="stable")
    led = pool[pool.lead_class != "0"]
    zero = pool[pool.lead_class == "0"]
    rng = random.Random(SEED)
    picked = []
    for country, n in sorted(led.country.value_counts().items()):
        options = sorted(zero[zero.country == country].crossing)
        rng.shuffle(options)
        picked += options[:n]
    short = len(led) - len(picked)
    rest = sorted(set(zero.crossing) - set(picked))
    rng.shuffle(rest)
    picked += rest[:short]
    sample = pd.concat([led, zero[zero.crossing.isin(picked)]]).sort_values("crossing")
    sample.insert(0, "id", [f"p{i:04d}" for i in range(len(sample))])
    sample.to_csv(out / "picture_sample.csv", index=False)
    print(len(pool), "candidates with a context picture;", len(led), "with |lead| >= 3 in",
          led.video_key.nunique(), "segments;", len(sample) - len(led), "at lead 0 (", short, "from other countries )")
    print(sample.groupby(["lead_class", "label"]).size().to_string())


# --------------------------------------------------------------------------------------------------------- stage2

def part_stage2(args) -> None:
    import numpy as np
    import pandas as pd
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    out = args.output_dir
    seg = pd.read_csv(out / "all_segments.csv")
    seg = seg[seg.status == "counted"].copy()
    seg["lead_s"] = seg.lead_seconds.fillna(0).abs()
    seg["accepted"] = seg.compliant + seg.jaywalking + seg.uncertain
    seg["judged"] = seg.compliant + seg.jaywalking
    has0 = seg[~seg.is_part].groupby("video_id").size()
    has_lead = seg[seg.lead_frames.abs() >= 3].groupby("video_id").size()
    videos = sorted(set(has0.index) & set(has_lead.index))
    w = seg[seg.video_id.isin(videos)].copy()
    rows = []
    order = [c[2] for c in CLASSES]
    for name in order:
        g = w[w.lead_class == name]
        if g.empty:
            continue
        rows.append({"lead_class": name, "videos": g.video_id.nunique(), "segments": len(g),
                     "hours": round(g.hours.sum(), 2), "candidates": int(g.detected.sum()),
                     "accepted": int(g.accepted.sum()), "unmarked": int(g.jaywalking.sum()),
                     "marked": int(g.compliant.sum()),
                     "candidates_per_hour": round(g.detected.sum() / g.hours.sum(), 3),
                     "accepted_share": round(g.accepted.sum() / max(g.detected.sum(), 1), 4),
                     "judged_per_hour": round(g.judged.sum() / g.hours.sum(), 3),
                     "unmarked_share": round(g.jaywalking.sum() / max(g.judged.sum(), 1), 4)})
    pd.DataFrame(rows).to_csv(out / "stage2.csv", index=False)
    models = []
    w = w[w.hours > 0].copy()
    w["log_hours"] = np.log(w.hours)

    def keep(name, fit, frame, transform):
        b, se = fit.params["lead_s"], fit.bse["lead_s"]
        models.append({"model": name, "segments": len(frame), "videos": frame.video_id.nunique(),
                       "estimate_per_second": round(transform(b), 4), "low": round(transform(b - 1.96 * se), 4),
                       "high": round(transform(b + 1.96 * se), 4), "p": float(fit.pvalues["lead_s"])})

    def clusters(frame):
        return {"groups": frame.video_id.astype("category").cat.codes.to_numpy()}

    for outcome in ("detected", "judged"):
        fit = smf.glm(f"{outcome} ~ lead_s + C(video_id)", w, family=sm.families.Poisson(),
                      offset=w.log_hours).fit(cov_type="cluster", cov_kwds=clusters(w))
        keep(f"{outcome} per hour (Poisson, rate ratio per second of lead)", fit, w, math.exp)
    for outcome, total in (("accepted", "detected"), ("jaywalking", "judged")):
        d = w[w[total] > 0].copy()
        d = d[d.video_id.map(d.video_id.value_counts()) >= 2]  # a video with one segment says nothing within video
        endog = np.column_stack([d[outcome], d[total] - d[outcome]])
        exog = pd.get_dummies(d[["lead_s", "video_id"]], columns=["video_id"], drop_first=True, dtype=float)
        exog.insert(0, "const", 1.0)
        fit = sm.GLM(endog, exog, family=sm.families.Binomial()).fit(cov_type="cluster", cov_kwds=clusters(d))
        keep(f"{outcome} / {total} (binomial, odds ratio per second of lead)", fit, d, math.exp)
    pd.DataFrame(models).to_csv(out / "stage2_models.csv", index=False)
    print(pd.DataFrame(rows).to_string())
    print(pd.DataFrame(models).to_string())


# --------------------------------------------------------------------------------------------------------- whatif

def part_whatif(args) -> None:
    import pandas as pd
    import subprocess
    from box_file_whatif import AUDITS, load_segments
    from locality_multilevel import build, load_windows
    seg = pd.read_csv(args.output_dir / "all_segments.csv")
    seg = seg[seg.status == "counted"]
    drops = {"full": set(), "without_ge3": set(seg[seg.lead_frames.abs() >= 3].video_key),
             "without_ge15": set(seg[seg.lead_frames.abs() >= 15].video_key)}
    base = args.output_dir / "whatif"
    py = sys.executable

    def run(*cmd):
        print(" ".join(map(str, cmd)), flush=True)
        subprocess.run([py, *map(str, cmd)], check=True)

    meta = {}
    for variant, drop in drops.items():
        if variant not in args.variants:
            continue
        v = base / variant
        folder = v / "inputs" / "summaries"
        folder.mkdir(parents=True, exist_ok=True)
        removed = 0
        for path in sorted(args.stats.glob("summary_*.json")):
            payload = json.loads(path.read_text(encoding="utf-8"))
            before = len(payload["segments"])
            payload["segments"] = [s for s in payload["segments"] if s["video_key"] not in drop]
            removed += before - len(payload["segments"])
            (folder / path.name).write_text(json.dumps(payload), encoding="utf-8")
        meta[variant] = {"dropped_segments": len(drop), "summary_records_removed": removed}
        summaries = sorted(folder.glob("summary_*.json"))
        windows = pd.read_csv(args.windows)
        windows = windows[~windows.video_key.isin(drop)]
        windows.to_csv(v / "inputs" / "audit_windows.csv", index=False)
        windows = v / "inputs" / "audit_windows.csv"
        meta[variant]["audit_windows_kept"] = int(len(pd.read_csv(windows)))
        (v / "1A").mkdir(parents=True, exist_ok=True)
        (v / "1A/segment_fps.csv").write_bytes((RES / "countries/segment_fps.csv").read_bytes())
        run(HERE / "channelling.py", "--parts", "A", "--windows", windows, "--output-dir", v / "1A",
            "--summaries", *summaries)
        (v / "2C").mkdir(parents=True, exist_ok=True)
        segments = load_segments(summaries)
        for audit in AUDITS:
            d = build(segments, load_windows(windows, audit), "none")
            d["loc"].to_csv(v / "2C" / f"J_localities_counts_{audit}.csv", index=False)
        (v / "4B").mkdir(parents=True, exist_ok=True)
        run(HERE / "osm_provision_models.py", "--output-dir", v / "4B",
            "--osm", RES / "map/D_osm_locality_measures.csv",
            "--countries", str(v / "1A/A1_countries_{audit}.csv"),
            "--localities", str(v / "2C/J_localities_counts_{audit}.csv"))
        run(HERE / "primary_analysis.py", "--parts", "preference", "countries", "table", "--output-dir", v / "4A",
            "--countries", str(v / "1A/A1_countries_{audit}.csv"), "--cities", str(v / "1A/A5_cities_{audit}.csv"),
            "--localities", str(v / "2C/J_localities_counts_{audit}.csv"), "--windows", windows,
            "--summaries", *summaries)
    (base / f"whatif_meta_{'_'.join(args.variants)}.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")


# -------------------------------------------------------------------------------------------------------- compare

PRIMARY = (("Pooled psi", "preference", "preference_pooled_psi", "all countries, REML, Hartung-Knapp"),
           ("Countries: logit u on logit s", "countries", "composition_slope", "logit s only (all countries)"),
           ("  with controls", "countries", "composition_slope", "with log GDP, urban share, road deaths"),
           ("  points of u per 10 points of s", "countries", "composition_pp_linear", "logit s only (all countries)"),
           ("  points, with controls", "countries", "composition_pp_linear", "with log GDP, urban share, road deaths"))
MAP = (("Countries: logit u on x", "planned", "composition", "country", "5 km, primary"),
       ("  with log GDP", "sensitivity", "composition", "country", "5 km, with log GDP"),
       ("Localities: logit u on x, within country", "planned", "composition", "locality", "5 km, primary"),
       ("  with log population", "sensitivity", "composition", "locality", "5 km, with log population"))
VARIANTS = ("full", "without_ge3", "without_ge15")


def part_compare(args) -> None:
    """One table: the paper's estimates (as published, recomputed), without |lead| >= 3, without |lead| >= 15."""
    import pandas as pd
    from box_file_whatif import load_segments
    base = args.output_dir / "whatif"
    rows = []
    for variant in VARIANTS:
        v = base / variant
        p = pd.read_csv(v / "4A/primary_models.csv")
        d = pd.read_csv(v / "4B/D_models.csv")
        segs = load_segments(sorted((v / "inputs/summaries").glob("summary_*.json")))
        u, m = int(segs.jaywalking.sum()), int(segs.compliant.sum())
        for q, value in (("segments", len(segs)), ("hours", round(float(segs.hours.sum()), 2)), ("unmarked", u),
                         ("at a marking", m), ("audit windows", len(pd.read_csv(v / "inputs/audit_windows.csv")))):
            rows.append({"variant": variant, "estimate": q, "audit": "", "n": "", "value": value})
        for name, part, analysis, spec in PRIMARY:
            for audit in ("qwen", "gemma"):
                r = p[(p.part == part) & (p.analysis == analysis) & (p.specification == spec)
                      & (p.audit_model == audit) & (p.unit == "country")].iloc[0]
                rows.append({"variant": variant, "estimate": name, "audit": audit, "n": int(r.n),
                             "value": r.estimate, "low": r.low, "high": r.high, "p": r.p})
        for name, kind, outcome, unit, spec in MAP:
            r = d[(d.kind == kind) & (d.outcome == outcome) & (d.unit == unit) & (d.spec == spec)
                  & (d.audit == "qwen")].iloc[0]
            rows.append({"variant": variant, "estimate": name, "audit": "map", "n": int(r.n), "value": r.slope,
                         "low": r.low, "high": r.high, "p": r.p})
        for country in args.countries:
            g = segs[segs.country == country]
            rows.append({"variant": variant, "estimate": f"unmarked per hour, {country}", "audit": "",
                         "n": len(g), "value": round(g.jaywalking.sum() / g.hours.sum(), 3)})
            rows.append({"variant": variant, "estimate": f"unmarked share, {country}", "audit": "",
                         "n": int(g.jaywalking.sum() + g.compliant.sum()),
                         "value": round(g.jaywalking.sum() / (g.jaywalking.sum() + g.compliant.sum()), 4)})
    long = pd.DataFrame(rows)
    long.to_csv(args.output_dir / "sensitivity_long.csv", index=False)
    long["cell"] = [f"{x:.4g}" + (f" ({lo:.3g} to {hi:.3g})" if isinstance(lo, float) and lo == lo else "")
                    for x, lo, hi in zip(long.value.astype(float), long.get("low"), long.get("high"))]
    long["cell"] = [f"{c}; n {n}" if n != "" else c for c, n in zip(long.cell, long.n)]
    wide = long.pivot_table(index=["estimate", "audit"], columns="variant", values="cell", aggfunc="first",
                            sort=False)[list(VARIANTS)]
    wide.to_csv(args.output_dir / "sensitivity_table.csv")
    print(wide.to_string())


# --------------------------------------------------------------------------------------------------------- repair

def part_repair(args) -> None:
    import pandas as pd
    seg = pd.read_csv(args.output_dir / "all_segments.csv")
    p = seg[seg.is_part & (seg.status == "counted")].copy()
    p["machine"] = p.run.str.split("/").str[0]
    rows = []
    for name, mask in (("|lead| >= 3", p.lead_frames.abs() >= 3), ("|lead| >= 15", p.lead_frames.abs() >= 15),
                       ("|lead| >= 1", p.lead_frames.abs() >= 1)):
        g = p[mask].groupby("machine").agg(segments=("video_key", "size"), hours=("hours", "sum"),
                                           candidates=("detected", "sum"))
        g.loc["all"] = g.sum()
        g["threshold"] = name
        rows.append(g.reset_index())
    pd.concat(rows).round(2).to_csv(args.output_dir / "repair.csv", index=False)
    print(pd.concat(rows).round(2).to_string())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--parts", nargs="+", default=["table", "sample", "stage2", "repair"])
    parser.add_argument("--stats", type=Path, default=ROOT / "paper_data/stats")
    parser.add_argument("--fps", type=Path, default=RES / "countries/segment_fps.csv")
    parser.add_argument("--cuts", type=Path,
                        default=RES / "alignment_gate/crowd_cut_times_applied_lin4080_2026-12-04.csv")
    parser.add_argument("--class-c", type=Path, default=RES / "frame_timing/class_c_segments.csv")
    parser.add_argument("--pickle", type=Path, default=HOME / "results_all.pkl")
    parser.add_argument("--windows", type=Path, default=ROOT / "results/audit_windows.csv")
    parser.add_argument("--countries", nargs="+",
                        default=["Myanmar", "Hong Kong", "United Arab Emirates", "Pakistan", "Argentina"])
    parser.add_argument("--variants", nargs="+", default=["full", "without_ge3", "without_ge15"])
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for part in args.parts:
        {"table": part_table, "sample": part_sample, "stage2": part_stage2, "whatif": part_whatif,
         "repair": part_repair, "compare": part_compare}[part](args)


if __name__ == "__main__":
    main()
