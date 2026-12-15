"""Videos with altered playback speed, and crossings that may be counted twice (exploratory robustness work).

Inputs (read only): the reported videos (configs/playback_speed_reports.csv), the run summaries and the per-person
table of the counted runs, the CROWD mapping kept in the repo (channels), the item lists of the hand checks, and
local copies of the data set's speed checks (a folder given with --scan: results.jsonl, jobs.jsonl,
confirmed.jsonl, slowed.jsonl, steps_checked.jsonl, analysed_findings.json, pace_candidates.json, gambia_cad.jsonl,
cad_gambia.json, rep_all.out). Video ids: the run's video_key drops a leading underscore of the YouTube id (11
characters); the true id is the key's id padded with "_" to 11 characters, checked against the mapping.

Parts (outputs in --output-dir):
  items     review items, counted segments and channel videos of the reported videos (items_on_reported.csv,
            reported_segments.csv, channel_videos.csv)
  scan      counted videos in the speed scan: queued, scanned, with a confirmed sped-up or slowed stretch; counted
            segments and stage-1 candidates inside such stretches by class; prevalence (Wilson); whether crossings
            inside sped-up stretches are more often at a marking than the same videos' crossings outside them
            (scan_videos.csv, scan_segments.csv, scan_summary.json); Gambia walking pace (gambia_pace.csv)
  pairs     crossings of one segment whose tracks overlap in time and that step on within 1 s: pairs and clusters
            (pairs_summary.json, clusters.csv)
  whatif    the paper's estimators unchanged on reduced or re-counted summaries: without the reported videos,
            without every counted video of their channels, without segments overlapping a confirmed stretch, and
            one crossing per cluster of E (two variants where the classes differ) (whatif/, sensitivity_table.csv)

    uv run --no-project -p 3.12 --with 'pandas>=3' --with statsmodels --with scipy --with plotly --with kaleido \\
        --with numpyro --with jax --with matplotlib \\
        python scripts/crowd/speed_duplicates.py --scan SCAN_DIR --output-dir work/speed_duplicates
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ROOT = HERE.parents[1]
HOME = Path.home() / "crowd-jaywalking-results"
RES = ROOT / "work"
KEY = re.compile(r"^crowd_(.+)_s(\d{6})_e(\d{6})$")
VARIANTS = ("full", "without_reported", "without_channels", "without_confirmed", "one_per_cluster_keep_unmarked",
            "one_per_cluster_keep_marked")


def true_id(key_id: str) -> str:
    """The YouTube id of a run's video_key id (a leading underscore is dropped in the key)."""
    return key_id.rjust(11, "_") if len(key_id) < 11 else key_id


def overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def wilson(x: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = x / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def clusters_of(rows: list[tuple[int, float, float, float]], gap: float) -> list[list[int]]:
    """Clusters (connected components) of crossings of one segment: (index, track start s, track end s, step-on s);
    two are linked when their tracks overlap in time and they step on within `gap` seconds."""
    parent = {i: i for i, *_ in rows}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    ordered = sorted(rows, key=lambda r: r[3])
    for a in range(len(ordered)):
        for b in range(a + 1, len(ordered)):
            if ordered[b][3] - ordered[a][3] > gap:
                break
            if overlap(ordered[a][1], ordered[a][2], ordered[b][1], ordered[b][2]) > 0:
                parent[find(ordered[a][0])] = find(ordered[b][0])
    groups: dict[int, list[int]] = {}
    for i, *_ in rows:
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


# ------------------------------------------------------------------------------------------------------ loading

def load_base(args):
    import pandas as pd
    from counted_runs import counted_people, counted_runs, load_summaries, with_supplement
    counted, runs_of = load_summaries(sorted(args.stats.glob("summary_*.json")))
    seg = pd.DataFrame(counted.values())
    parts = seg.video_key.str.extract(KEY)
    seg["key_id"], seg["start"], seg["end"] = parts[0], parts[1].astype(int), parts[2].astype(int)
    seg["video_id"] = seg.key_id.map(true_id)
    fps = pd.read_csv(RES / "countries/segment_fps.csv")
    seg["fps"] = seg.video_key.map(dict(zip(fps.video_key, fps.fps)))
    people = with_supplement(pd.read_pickle(args.pickle)["per_person"])
    people = counted_people(people, counted, counted_runs(people, counted, runs_of))
    people = people[people.predicted_crossing == True].copy()  # noqa: E712  stage-1 candidates
    people["fps"] = people.video_key.map(dict(zip(seg.video_key, seg.fps)))
    people["start"] = people.video_key.map(dict(zip(seg.video_key, seg.start)))
    for col in ("track_start_frame", "track_end_frame", "transition_start_frame"):
        people[col] = pd.to_numeric(people[col])
    people["t_on"] = people.start + people.transition_start_frame / people.fps
    people["t0"] = people.start + people.track_start_frame / people.fps
    people["t1"] = people.start + people.track_end_frame / people.fps
    people["cls"] = people.jaywalking_label.map({"JAYWALKING": "unmarked", "COMPLIANT": "at a marking",
                                                 "UNCERTAIN": "uncertain", "NOT_EVALUATED": "rejected"})
    return seg, people


def read_mapping(path: Path) -> dict:
    """{video id: (channel, country, locality)} from the mapping's per-locality lists."""
    out = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            videos = row["videos"].strip("[]").split(",")
            channels = row["channel"].strip("[]").split(",")
            for i, v in enumerate(videos):
                v = v.strip()
                if v:
                    out.setdefault(v, (channels[i].strip() if i < len(channels) else "", row["country"],
                                       row["locality"]))
    return out


def reported(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


# -------------------------------------------------------------------------------------------------------- items

def part_items(args, seg, people) -> None:
    import pandas as pd
    out = args.output_dir
    rep = reported(args.reports)
    ids = {r["video_id"] for r in rep}
    mapping = read_mapping(args.mapping)
    lists = [("A claims", HOME / "validation/sample.csv", "claim_id"),
             ("B audit windows", HOME / "audit_check/sample.csv", "window_id"),
             ("D marking items", HOME / "marking_check/marking_sample.csv", "claim_id"),
             ("picture items (not on the form)", RES / "where_sample/sample.csv", "crossing_id")]
    rows = []
    law = pd.read_csv(HOME / "law_check/form/law/sample.csv", dtype=str)
    claims = pd.read_csv(HOME / "validation/sample.csv", dtype=str)
    for task, path, col in lists:
        t = pd.read_csv(path, dtype=str)
        t["video_id"] = t.video_key.str.extract(KEY)[0].map(true_id)
        for r in t[t.video_id.isin(ids)].itertuples():
            rows.append({"task": task, "item": getattr(r, col), "video_id": r.video_id, "video_key": r.video_key})
    claims["video_id"] = claims.video_key.str.extract(KEY)[0].map(true_id)
    for r in claims[claims.video_id.isin(ids) & claims.claim_id.isin(set(law.claim_id))].itertuples():
        rows.append({"task": "C law items", "item": r.claim_id, "video_id": r.video_id, "video_key": r.video_key})
    pd.DataFrame(rows).to_csv(out / "items_on_reported.csv", index=False)
    s = seg[seg.video_id.isin(ids)].copy()
    claims = claims[claims.video_id.isin(ids)].groupby("video_key").claim_id.agg(" ".join)
    s["claims_on_form"] = s.video_key.map(claims).fillna("")
    s[["video_key", "video_id", "country", "locality", "start", "end", "hours", "detected", "rejected", "compliant",
       "jaywalking", "uncertain", "claims_on_form"]].to_csv(out / "reported_segments.csv", index=False)
    channels = {mapping.get(v, ("",))[0] for v in ids} - {""}
    seg["channel"] = seg.video_id.map(lambda v: mapping.get(v, ("",))[0])
    ch = seg[seg.channel.isin(channels)].groupby(["channel", "country", "video_id"]).agg(
        segments=("video_key", "size"), hours=("hours", "sum"), detected=("detected", "sum"),
        unmarked=("jaywalking", "sum"), marked=("compliant", "sum")).reset_index()
    ch["reported"] = ch.video_id.isin(ids)
    ch.to_csv(out / "channel_videos.csv", index=False)
    check = {"reported_in_mapping": {v: v in mapping for v in sorted(ids)},
             "counted_ids_not_in_mapping": int((~seg.video_id.isin(set(mapping))).sum()),
             "channels": sorted(channels)}
    (out / "items_check.json").write_text(json.dumps(check, indent=1), encoding="utf-8")
    print(pd.DataFrame(rows).to_string(), "\n", s.to_string(), "\n", ch.groupby("channel").agg(
        videos=("video_id", "size"), hours=("hours", "sum"), unmarked=("unmarked", "sum"),
        marked=("marked", "sum")).to_string(), "\n", json.dumps(check))


# --------------------------------------------------------------------------------------------------------- scan

def jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def stretches(scan: Path) -> dict:
    """{video: [(start s, end s, rate, kind)]}: confirmed sped-up stretches (their cuts) and slowed ones."""
    out: dict = {}
    for r in jsonl(scan / "confirmed.jsonl"):
        for c in r.get("cuts") or []:
            out.setdefault(r["video"], []).append((float(c[0]), float(c[1]), float(c[2]), "sped up"))
    for r in jsonl(scan / "slowed.jsonl"):
        for c in r.get("slowed") or []:
            out.setdefault(r["video"], []).append((float(c[0]), float(c[1]), float(c[2]), "slowed"))
    return out


def part_scan(args, seg, people) -> None:
    import pandas as pd
    from scipy.stats import fisher_exact
    out, scan = args.output_dir, args.scan
    videos = sorted(set(seg.video_id))
    queued = {r["video"] for r in jsonl(scan / "jobs.jsonl")}
    results = {r["video"]: r for r in jsonl(scan / "results.jsonl")}
    steps = {r["video"] for r in jsonl(scan / "steps_checked.jsonl")}
    found = {r["video"]: r for r in json.loads((scan / "analysed_findings.json").read_text())}
    pace = {r["video"]: r for r in json.loads((scan / "pace_candidates.json").read_text())}
    repeat = {}
    for line in (scan / "rep_all.out").open(encoding="utf-8"):
        p = line.split()
        if len(p) >= 3:
            try:
                repeat[p[0]] = float(p[2])
            except ValueError:
                pass
    st = stretches(scan)
    hours = seg.groupby("video_id").hours.sum()
    rows = []
    for v in videos:
        r = results.get(v, {})
        s = st.get(v, [])
        rows.append({"video_id": v, "hours": round(float(hours[v]), 4), "queued": v in queued,
                     "scanned": v in results and "error" not in r, "overlay": r.get("overlay", ""),
                     "steps_checked": v in steps, "sped_up": any(k == "sped up" for *_, k in s),
                     "slowed": any(k == "slowed" for *_, k in s),
                     "stretches": json.dumps(s) if s else "",
                     "analysed_findings": json.dumps(found[v]["found"]) if v in found else "",
                     "pace_candidate": pace[v]["median_pace"] if v in pace else "",
                     "repeat_share": repeat.get(v, "")})
    vt = pd.DataFrame(rows)
    vt.to_csv(out / "scan_videos.csv", index=False)
    # segments and candidates inside stretches
    srows, inside = [], []
    for r in seg.itertuples():
        for a, b, rate, kind in st.get(r.video_id, []):
            ov = overlap(r.start, r.end, a, b)
            if ov <= 0:
                continue
            p = people[(people.video_key == r.video_key) & (people.t_on >= a) & (people.t_on <= b)]
            inside += list(p.index)
            srows.append({"video_key": r.video_key, "video_id": r.video_id, "country": r.country, "kind": kind,
                          "rate": rate, "stretch": f"{a:g}-{b:g}", "overlap_s": round(ov, 1),
                          "segment_hours": r.hours, "candidates_inside": len(p),
                          "rejected_inside": int((p.cls == "rejected").sum()),
                          "unmarked_inside": int((p.cls == "unmarked").sum()),
                          "marked_inside": int((p.cls == "at a marking").sum())})
    sg = pd.DataFrame(srows)
    sg.to_csv(out / "scan_segments.csv", index=False)
    scanned = vt[vt.scanned]
    flagged = scanned[scanned.sped_up | scanned.slowed]
    any_flag = vt[vt.sped_up | vt.slowed]
    lo, hi = wilson(len(flagged), len(scanned))
    clock = scanned[scanned.overlay == "read"]
    clo, chi = wilson(int((clock.sped_up | clock.slowed).sum()), len(clock))
    # inside vs outside, same videos, judged crossings
    vids = set(sg.video_id) if len(sg) else set()
    same = people[people.video_key.isin(set(seg[seg.video_id.isin(vids)].video_key))]
    same = same[same.cls.isin(["unmarked", "at a marking"])]
    ins = same.index.isin(inside)
    table = [[int(((same.cls == "at a marking") & ins).sum()), int(((same.cls == "unmarked") & ins).sum())],
             [int(((same.cls == "at a marking") & ~ins).sum()), int(((same.cls == "unmarked") & ~ins).sum())]]
    fisher = fisher_exact(table) if min(sum(table[0]), sum(table[1])) > 0 else (math.nan, math.nan)
    summary = {
        "counted_videos": len(vt), "counted_hours": round(float(vt.hours.sum()), 2),
        "queued": int(vt.queued.sum()), "not_queued": int((~vt.queued).sum()),
        "not_queued_hours": round(float(vt[~vt.queued].hours.sum()), 2),
        "scanned": len(scanned), "scanned_hours": round(float(scanned.hours.sum()), 2),
        "scanned_with_clock_read": len(clock),
        "flagged_among_scanned": len(flagged), "prevalence_among_scanned": len(flagged) / max(len(scanned), 1),
        "prevalence_95": [lo, hi],
        "flagged_among_scanned_with_clock": int((clock.sped_up | clock.slowed).sum()),
        "prevalence_among_clock_95": [clo, chi],
        "flagged_any_source": len(any_flag), "flagged_any_source_hours": round(float(any_flag.hours.sum()), 2),
        "sped_up_videos": int(vt.sped_up.sum()), "slowed_videos": int(vt.slowed.sum()),
        "steps_checked": int(vt.steps_checked.sum()),
        "analysed_findings_counted": int((vt.analysed_findings != "").sum()),
        "pace_candidates_counted": int((vt.pace_candidate != "").sum()),
        "segments_overlapping_a_stretch": int(sg.video_key.nunique()) if len(sg) else 0,
        "hours_of_those_segments": round(float(sg.drop_duplicates("video_key").segment_hours.sum()), 3)
        if len(sg) else 0,
        "seconds_inside_stretches": round(float(sg.overlap_s.sum()), 1) if len(sg) else 0,
        "candidates_inside": int(sg.candidates_inside.sum()) if len(sg) else 0,
        "inside_by_class": {k: int(sg[f"{k}_inside"].sum()) for k in ("rejected", "unmarked", "marked")}
        if len(sg) else {},
        "judged_inside_vs_outside_same_videos": {"rows": ["inside", "outside"], "cols": ["at a marking", "unmarked"],
                                                 "table": table, "fisher_odds_ratio": float(fisher[0]),
                                                 "fisher_p": float(fisher[1])},
    }
    (out / "scan_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    # Gambia walking pace
    cad = json.loads((scan / "cad_gambia.json").read_text())
    close = {r["video"] for r in jsonl(scan / "gambia_cad.jsonl")}
    g = seg[seg.country == "Gambia"].groupby("video_id").hours.sum()
    rep_ids = {r["video_id"] for r in reported(args.reports)}
    grows = [{"video_id": v, "counted_hours": round(float(g.get(v, 0.0)), 4), "reported": v in rep_ids,
              "walkers": cad.get(v, [None, None])[0], "median_steps_per_s": cad.get(v, [None, None])[1],
              "in_cadence_file": v in cad, "measured_closely": v in close}
             for v in sorted(set(g.index) | (rep_ids & set(cad)))]
    pd.DataFrame(grows).to_csv(out / "gambia_pace.csv", index=False)


# -------------------------------------------------------------------------------------------------------- pairs

def part_pairs(args, seg, people) -> None:
    import pandas as pd
    out = args.output_dir
    release = pd.read_csv(HOME / "release_4tu/crossings.csv", dtype={"video_id": str})
    fps = dict(zip(seg.video_key, seg.fps))
    summary = {}
    for name, table in (("release (all stage-1 crossings)", release),
                        ("counted run, all stage-1 candidates", people),
                        ("counted run, judged crossings", people[people.cls.isin(["unmarked", "at a marking"])])):
        t = table.copy()
        f = t.video_key.map(fps)
        for col in ("track_start_frame", "track_end_frame", "transition_start_frame"):
            t[col] = pd.to_numeric(t[col])
        t["a"], t["b"], t["on"] = t.track_start_frame / f, t.track_end_frame / f, t.transition_start_frame / f
        t = t.reset_index(drop=True)
        in_pair, n_pairs, mixed, sizes = set(), 0, 0, []
        cluster_id = {}
        for key, g in t.groupby("video_key"):
            rows = list(zip(g.index, g.a, g.b, g.on))
            for c in clusters_of(rows, 1.0):
                sizes.append(len(c))
                for i in c:
                    cluster_id[i] = f"{key}#{min(c)}"
                if len(c) > 1:
                    in_pair.update(c)
            ordered = sorted(rows, key=lambda r: r[3])
            for x in range(len(ordered)):
                for y in range(x + 1, len(ordered)):
                    if ordered[y][3] - ordered[x][3] > 1.0:
                        break
                    if overlap(ordered[x][1], ordered[x][2], ordered[y][1], ordered[y][2]) > 0:
                        n_pairs += 1
                        labels = {t.at[ordered[x][0], "jaywalking_label"], t.at[ordered[y][0], "jaywalking_label"]}
                        mixed += labels == {"JAYWALKING", "COMPLIANT"}
        summary[name] = {"rows": len(t), "missing_fps": int(f.isna().sum()), "in_a_pair": len(in_pair),
                         "share_in_a_pair": round(len(in_pair) / len(t), 4), "pairs": n_pairs,
                         "mixed_pairs_unmarked_and_marked": int(mixed),
                         "clusters": len(sizes), "clusters_of_2_or_more": sum(s > 1 for s in sizes),
                         "largest_cluster": max(sizes)}
        if name == "counted run, judged crossings":
            t["cluster"] = t.index.map(cluster_id)
            t[["video_key", "person_id", "jaywalking_label", "cluster"]].to_csv(out / "clusters.csv", index=False)
    (out / "pairs_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


# ------------------------------------------------------------------------------------------------------- whatif

def part_whatif(args, seg, people) -> None:
    import pandas as pd
    from box_file_whatif import AUDITS, load_segments
    from locality_multilevel import build, load_windows
    out = args.output_dir
    mapping = read_mapping(args.mapping)
    rep_ids = {r["video_id"] for r in reported(args.reports)}
    channels = {mapping.get(v, ("",))[0] for v in rep_ids} - {""}
    seg_channel = seg.video_id.map(lambda v: mapping.get(v, ("",))[0])
    sg = pd.read_csv(out / "scan_segments.csv") if (out / "scan_segments.csv").stat().st_size > 5 else None
    clusters = pd.read_csv(out / "clusters.csv")
    # one crossing per cluster: counts to remove per segment
    multi = clusters[clusters.duplicated("cluster", keep=False)]
    remove = {}
    for keep in ("JAYWALKING", "COMPLIANT"):
        drop_u, drop_m = {}, {}
        for _, g in multi.groupby("cluster"):
            labels = list(g.jaywalking_label)
            kept = keep if keep in labels else labels[0]
            rest = labels.copy()
            rest.remove(kept)
            k = g.video_key.iloc[0]
            drop_u[k] = drop_u.get(k, 0) + rest.count("JAYWALKING")
            drop_m[k] = drop_m.get(k, 0) + rest.count("COMPLIANT")
        remove[keep] = (drop_u, drop_m)
    plans = {"full": (set(), None),
             "without_reported": (set(seg[seg.video_id.isin(rep_ids)].video_key), None),
             "without_channels": (set(seg[seg_channel.isin(channels)].video_key), None),
             "without_confirmed": (set(sg.video_key) if sg is not None else set(), None),
             "one_per_cluster_keep_unmarked": (set(), remove["JAYWALKING"]),
             "one_per_cluster_keep_marked": (set(), remove["COMPLIANT"])}
    base = out / "whatif"
    meta = {}
    for variant in args.variants:
        drop, recount = plans[variant]
        v = base / variant
        folder = v / "inputs" / "summaries"
        folder.mkdir(parents=True, exist_ok=True)
        removed = changed_u = changed_m = 0
        for path in sorted(args.stats.glob("summary_*.json")):
            payload = json.loads(path.read_text(encoding="utf-8"))
            before = len(payload["segments"])
            payload["segments"] = [s for s in payload["segments"] if s["video_key"] not in drop]
            removed += before - len(payload["segments"])
            if recount:
                for s in payload["segments"]:
                    du, dm = recount[0].get(s["video_key"], 0), recount[1].get(s["video_key"], 0)
                    s["jaywalking"] -= du
                    s["compliant"] -= dm
                    changed_u += du
                    changed_m += dm
            (folder / path.name).write_text(json.dumps(payload), encoding="utf-8")
        windows = pd.read_csv(args.windows)
        windows = windows[~windows.video_key.isin(drop)]
        wpath = v / "inputs" / "audit_windows.csv"
        windows.to_csv(wpath, index=False)
        summaries = sorted(folder.glob("summary_*.json"))
        segs = load_segments(summaries)
        meta[variant] = {"dropped_segments": len(drop), "summary_records_removed": removed,
                         "unmarked_removed": changed_u, "marked_removed": changed_m, "windows_kept": len(windows),
                         "countries": int(segs[(segs.jaywalking + segs.compliant) > 0].country.nunique()),
                         "countries_with_footage": int(segs.country.nunique())}
        (v / "1A").mkdir(parents=True, exist_ok=True)
        (v / "1A/segment_fps.csv").write_bytes((RES / "countries/segment_fps.csv").read_bytes())
        run(HERE / "channelling.py", "--parts", "A", "--windows", wpath, "--output-dir", v / "1A",
            "--summaries", *summaries)
        (v / "2C").mkdir(parents=True, exist_ok=True)
        for audit in AUDITS:
            d = build(segs, load_windows(wpath, audit), "none")
            d["loc"].to_csv(v / "2C" / f"J_localities_counts_{audit}.csv", index=False)
        (v / "4B").mkdir(parents=True, exist_ok=True)
        run(HERE / "osm_provision_models.py", "--output-dir", v / "4B",
            "--osm", RES / "map/D_osm_locality_measures.csv", "--countries", str(v / "1A/A1_countries_{audit}.csv"),
            "--localities", str(v / "2C/J_localities_counts_{audit}.csv"))
        run(HERE / "primary_analysis.py", "--parts", "preference", "countries", "table", "--output-dir", v / "4A",
            "--countries", str(v / "1A/A1_countries_{audit}.csv"), "--cities", str(v / "1A/A5_cities_{audit}.csv"),
            "--localities", str(v / "2C/J_localities_counts_{audit}.csv"), "--windows", wpath,
            "--summaries", *summaries)
        (v / "meta.json").write_text(json.dumps(meta[variant], indent=1), encoding="utf-8")
    print(json.dumps(meta, indent=1))


def run(*cmd) -> None:
    print(" ".join(map(str, cmd)), flush=True)
    subprocess.run([sys.executable, *map(str, cmd)], check=True)


ROWS = (("Pooled psi", "p", "preference", "preference_pooled_psi", "all countries, REML, Hartung-Knapp"),
        ("Countries: logit u on logit s", "p", "countries", "composition_slope", "logit s only (all countries)"),
        ("  with controls", "p", "countries", "composition_slope", "with log GDP, urban share, road deaths"),
        ("  points per 10 points of s", "p", "countries", "composition_pp_linear", "logit s only (all countries)"),
        ("Countries: logit u on x", "d", "planned", "composition", "country"),
        ("Localities: logit u on x, within country", "d", "planned", "composition", "locality"),
        ("Localities: audit on map", "d", "planned", "audit", "locality"))


def part_compare(args, seg, people) -> None:
    import pandas as pd
    out = args.output_dir
    rows = []
    for variant in VARIANTS:
        v = out / "whatif" / variant
        if not (v / "4A/primary_models.csv").is_file():
            continue
        p = pd.read_csv(v / "4A/primary_models.csv")
        d = pd.read_csv(v / "4B/D_models.csv")
        meta = json.loads((v / "meta.json").read_text())
        rows.append({"variant": variant, "estimate": "countries with a judged crossing", "audit": "",
                     "value": meta["countries"]})
        for name, src, a, b, c in ROWS:
            for audit in ("qwen", "gemma"):
                if src == "p":
                    r = p[(p.part == a) & (p.analysis == b) & (p.specification == c) & (p.audit_model == audit)
                          & (p.unit == "country")]
                else:
                    r = d[(d.kind == a) & (d.outcome == b) & (d.unit == c) & (d.spec == "5 km, primary")
                          & (d.audit == audit)].rename(columns={"slope": "estimate"})
                    if b == "composition" and audit == "gemma":
                        continue
                r = r.iloc[0]
                rows.append({"variant": variant, "estimate": name, "audit": audit if not (src == "d" and
                             b == "composition") else "map", "n": int(r.n), "value": r.estimate,
                             "low": r.low, "high": r.high})
    long = pd.DataFrame(rows)
    full = long[long.variant == "full"].set_index(["estimate", "audit"])
    long["change_pct"] = [round(100 * (x / full.loc[(e, a), "value"] - 1), 2) if (e, a) in full.index else None
                          for x, e, a in zip(long.value, long.estimate, long.audit)]
    long["inside_full_interval"] = [bool(full.loc[(e, a), "low"] <= x <= full.loc[(e, a), "high"])
                                    if (e, a) in full.index and full.loc[(e, a), "low"] == full.loc[(e, a), "low"]
                                    else None for x, e, a in zip(long.value, long.estimate, long.audit)]
    long.to_csv(out / "sensitivity_long.csv", index=False)
    cell = [f"{x:.4g} ({lo:.3g} to {hi:.3g})" if lo == lo else f"{x:g}"
            for x, lo, hi in zip(long.value, long.get("low"), long.get("high"))]
    long["cell"] = cell
    wide = long.pivot_table(index=["estimate", "audit"], columns="variant", values="cell", aggfunc="first",
                            sort=False)
    wide = wide[[v for v in VARIANTS if v in wide.columns]]
    wide.to_csv(out / "sensitivity_table.csv")
    print(wide.to_string())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--scan", type=Path, required=True, help="folder with local copies of the speed checks")
    parser.add_argument("--parts", nargs="+", default=["items", "scan", "pairs", "whatif", "compare"])
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS))
    parser.add_argument("--reports", type=Path, default=ROOT / "configs/playback_speed_reports.csv")
    parser.add_argument("--mapping", type=Path, default=ROOT / "mapping.csv")
    parser.add_argument("--stats", type=Path, default=ROOT / "paper_data/stats")
    parser.add_argument("--pickle", type=Path, default=HOME / "results_all.pkl")
    parser.add_argument("--windows", type=Path, default=ROOT / "results/audit_windows.csv")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    seg, people = load_base(args)
    for part in args.parts:
        {"items": part_items, "scan": part_scan, "pairs": part_pairs, "whatif": part_whatif,
         "compare": part_compare}[part](args, seg, people)


if __name__ == "__main__":
    main()
