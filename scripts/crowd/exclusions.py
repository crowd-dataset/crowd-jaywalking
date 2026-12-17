"""Segments left out of every analysis, the rules of the final counted data, and the one place where both apply.

`configs/excluded_segments.csv` lists counted segments (video_key, reason, date) whose results are withdrawn: since
2026-12-09 the 52 analysed segments whose detection (box) file was withdrawn from the CROWD data set on 2026-12-08,
so that their crossings can no longer be reproduced from CROWD.

The rules of the final counted data (below, `apply_rules`; inputs listed in `configs/final_rules.json`) are applied
on load when they are in force: the flag "in_force" of the rules file, or the environment variable CROWD_FINAL_RULES
("1" or "on": the rules file in configs; a path: that rules file; "0" or "off": not in force, whatever the flag says).
When they are not in force every function here returns what it returned before the rules existed.

The run summaries, the audit windows and the per-person table stay as they were written; every analysis reads them
through the functions here:

    load_summary(path)       a run summary with the excluded segments taken out of `segments` (their keys kept in
                             `withdrawn`; `planned` and `planned_keys` unchanged: they were planned and analysed, then
                             withdrawn); with the rules in force, the final record of every segment
    read_windows(path)       the audit windows file; with the rules in force without the windows of excluded
                             segments and those overlapping a confirmed stretch
    load_results(path)       the combined results pickle; with the rules in force its per-person table (with the
                             rebuilt rows of per_person_missing_rows.csv) carries the corrected labels, and the rows of
                             excluded segments, of stretch candidates and the stage-3 records of crossings that are no
                             longer unmarked are taken out
    drop_excluded(table)     a DataFrame or list of dicts without rows whose video_key (or key column) is excluded;
                             with the rules in force also windows (start_second, seconds) and per-person rows
                             (machine, run, person_id) that the stretch rule leaves out
    assert_clean(table)      raises if an excluded segment reached a derived table
    where_sample(table)      the sample of unmarked crossings for the where analysis: with the rules in force without
                             the items that are no longer unmarked crossings, weights N_c / n_c from the final counts
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import pickle
import re
import tempfile
from pathlib import Path
from typing import Any

# CROWD_EXCLUDED_LIST names another list of the same form (robustness only: an empty list loads the withdrawn
# segments back); unset, the config's list
LIST = Path(os.environ.get("CROWD_EXCLUDED_LIST") or
            Path(__file__).resolve().parents[2] / "configs" / "excluded_segments.csv")
ENV = "CROWD_FINAL_RULES"
_KEYS: frozenset[str] | None = None
_CLIP = re.compile(r"^(crowd_.+_s\d{6}_e\d{6})(_w\d+)?$")


def _listed_keys() -> frozenset[str]:
    global _KEYS
    if _KEYS is None:
        with LIST.open(encoding="utf-8", newline="") as handle:
            _KEYS = frozenset(row["video_key"] for row in csv.DictReader(handle))
    return _KEYS


def excluded_keys() -> frozenset[str]:
    st = state()
    return _listed_keys() | frozenset(st["rule2"]) if st else _listed_keys()


def _raw_summary(path: str | Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    keys = _listed_keys()
    payload["withdrawn"] = [s["video_key"] for s in payload["segments"] if s["video_key"] in keys]
    payload["segments"] = [s for s in payload["segments"] if s["video_key"] not in keys]
    return payload


def load_summary(path: str | Path) -> dict[str, Any]:
    payload = _raw_summary(path)
    st = state()
    if st:
        out = st["rule2"]
        payload["withdrawn"] += [s["video_key"] for s in payload["segments"] if s["video_key"] in out]
        payload["segments"] = [dict(st["segments"].get(s["video_key"], s)) for s in payload["segments"]
                               if s["video_key"] not in out]
        payload["final_rules"] = st["rules_file"]
    return payload


def _key(value: Any) -> str:
    m = _CLIP.match(str(value))
    return m.group(1) if m else str(value)


def drop_excluded(table: Any, column: str = "video_key") -> Any:
    """Rows of a DataFrame (or dicts of a list) whose `column` names an excluded segment (or a window of one)."""
    keys = excluded_keys()
    st = state()
    if isinstance(table, list):
        rows = [row for row in table if _key(row[column]) not in keys]
        if st:
            rows = [r for r in rows if not _dropped_by_stretch(st, r, column)]
        return rows
    out = table[~table[column].map(_key).isin(keys)].copy()
    if st and len(out):
        cols = set(out.columns)
        if {"start_second", "seconds"} <= cols:
            out = out[[(_key(k), int(a)) not in st["drop_windows"]
                       for k, a in zip(out[column], out.start_second)]]
        if {"machine", "run", "person_id"} <= cols:
            out = out[[(m, r, _key(k), int(p)) not in st["drop_people"]
                       for m, r, k, p in zip(out.machine, out.run, out[column], out.person_id)]]
    return out


def _dropped_by_stretch(st: dict, row: dict, column: str) -> bool:
    key = _key(row[column])
    if "start_second" in row and "seconds" in row and (key, int(row["start_second"])) in st["drop_windows"]:
        return True
    return all(c in row for c in ("machine", "run", "person_id")) and \
        (row["machine"], row["run"], key, int(row["person_id"])) in st["drop_people"]


def assert_clean(table: Any, column: str = "video_key", where: str = "") -> None:
    values = [row[column] for row in table] if isinstance(table, list) else list(table[column])
    hits = sorted({_key(v) for v in values} & excluded_keys())
    if hits:
        raise AssertionError(f"{len(hits)} excluded segment(s) reached {where or 'a derived table'}: {hits[:3]}")


def read_windows(path: str | Path) -> Any:
    """The audit windows file as written; with the rules in force through drop_excluded."""
    import pandas as pd
    table = pd.read_csv(path)
    return drop_excluded(table) if state() else table


def load_results(path: str | Path) -> dict[str, Any]:
    """The combined results pickle as written; with the rules in force with the final per-person table and stage-3
    records (see the module's docstring)."""
    import pandas as pd
    data = pd.read_pickle(path)
    st = state()
    if not st:
        return data
    from counted_runs import with_missing_rows
    pp = with_missing_rows(data["per_person"]).copy()
    pp["traffic_light"] = None
    idx = {(m, r, k, int(p)): i for i, m, r, k, p in zip(pp.index, pp.machine, pp.run, pp.video_key, pp.person_id)
           if (m, r, k, int(p)) in st["relabel"]}
    for t, i in idx.items():
        label, context = st["relabel"][t]
        pp.at[i, "jaywalking_label"] = label
        for col in CONTEXT_COLUMNS:
            pp.at[i, col] = (context or {}).get(col)
    missing = set(st["relabel"]) - set(idx)
    if missing:
        raise ValueError(f"{len(missing)} corrected candidates not in the per-person table: {sorted(missing)[:2]}")
    data["per_person"] = drop_excluded(pp)
    law = data["law"]
    gone = {t for t, (label, _) in st["relabel"].items() if label != "JAYWALKING"} | st["drop_people"]
    keep = [(m, r, k, int(p)) not in gone and _key(k) not in excluded_keys()
            for m, r, k, p in zip(law.machine, law.run, law.video_id.astype(str), law.person_id)]
    law = law[keep].copy()
    links = st.get("law_links") or {}
    if links:  # records of a second copy, linked to the counted crossing: they take the counted copy's machine
        law["machine"] = [links.get((m, r, k, int(p)), m)
                          for m, r, k, p in zip(law.machine, law.run, law.video_id.astype(str), law.person_id)]
    data["law"] = law
    return data


def where_sample(table: Any) -> Any:
    """The where analysis' sample (crossing_id, country, machine, run, video_key, person_id, N_c, n_c, weight): with
    the rules in force, items that are no longer unmarked crossings leave and N_c, n_c and the weight are made again
    from the final counts of unmarked crossings by country."""
    st = state()
    if not st:
        return table
    t = table.copy()
    gone = {k for k, (label, _) in st["relabel"].items() if label != "JAYWALKING"} | st["drop_people"]
    excl = excluded_keys()
    t = t[[(m, r, k, int(p)) not in gone and _key(k) not in excl
           for m, r, k, p in zip(t.machine, t.run, t.video_key, t.person_id)]].copy()
    final = {}
    for s in st["segments"].values():
        final[s["country"]] = final.get(s["country"], 0) + int(s["jaywalking"])
    t["N_c"] = t.country.map(final)
    t["n_c"] = t.country.map(t.country.value_counts())
    t["weight"] = t.N_c / t.n_c
    return t


# ------------------------------------------------------------------------------------------------------------------
# The rules (applied by state() for the loaders above and by scripts/crowd/final_data.py for the audit of each step)
#
#   1  corrected labels  the candidates of the segments whose box rows were offset from the video, judged again on
#                        correctly paired pictures (configs/box_timing_corrected_labels.csv; a candidate without such
#                        pictures is there as UNCERTAIN, no decision); the segment's counts are made from them
#   2  whole segments    left out with their hours, candidates and audit windows: the segments of the timing work
#                        that could not be corrected (configs/box_timing_left_out.csv), every counted segment of the
#                        videos reported with altered playback speed (configs/playback_speed_reports.csv) and of the
#                        videos removed from the CROWD mapping as sped up (configs/mapping_removed_videos.csv)
#   3  stretches         sped-up or slowed stretches confirmed by the data set's speed scan: only the stretch is left
#                        out (its seconds come out of the segment's hours; a candidate whose track overlaps it, a
#                        tracked person whose track overlaps it (out of the count of tracked people) and an audit
#                        window that overlaps it are left out)

ROOT = Path(__file__).resolve().parents[2]
RULES = ROOT / "configs" / "final_rules.json"
_FIELD = {"JAYWALKING": "jaywalking", "COMPLIANT": "compliant", "UNCERTAIN": "uncertain", "REJECTED": "rejected",
          "NOT_EVALUATED": "rejected"}
_SEGMENT = re.compile(r"^crowd_(.+)_s(\d{6})_e(\d{6})$")
CONTEXT_COLUMNS = ("marked_crosswalk", "permissive_pedestrian_signal", "authorised_crossing_sign", "traffic_light")


def read_rules(path: str | Path = RULES) -> dict[str, Any]:
    """{input name: path} of a rules file (paths relative to the repository root, "~" expanded); "in_force" as is."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    out: dict[str, Any] = {}
    for k, v in raw.items():
        if k.startswith("_"):
            continue
        if isinstance(v, str):
            p = Path(v).expanduser()
            out[k] = p if p.is_absolute() else ROOT / p
        else:
            out[k] = v
    return out


def video_of(key: str) -> tuple[str, int, int]:
    """(YouTube id, start s, end s) of a segment key; the key drops a leading underscore of the 11-character id."""
    m = _SEGMENT.match(key)
    vid = m.group(1)
    return (vid.rjust(11, "_") if len(vid) < 11 else vid), int(m.group(2)), int(m.group(3))


def flags(label: str, context: dict | None) -> dict[str, int]:
    """zebra / light / sign of one candidate as the run summaries count them (compliant candidates only)."""
    if label != "COMPLIANT":
        return {"zebra": 0, "light": 0, "sign": 0}
    c = context or {}
    return {"zebra": int(c.get("marked_crosswalk") == "YES"),
            "light": int(c.get("traffic_light") == "YES" or c.get("permissive_pedestrian_signal") == "YES"),
            "sign": int(c.get("authorised_crossing_sign") == "YES")}


def counts_from_labels(labels: list[str], contexts: list[dict | None]) -> dict[str, int]:
    row = {"detected": 0, "rejected": 0, "compliant": 0, "jaywalking": 0, "uncertain": 0, "zebra": 0, "light": 0,
           "sign": 0}
    for label, context in zip(labels, contexts):
        row["detected"] += 1
        row[_FIELD[label]] += 1
        for k, v in flags(label, context).items():
            row[k] += v
    return row


def _read_csv(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def merged(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    out: list[list[float]] = []
    for a, b in sorted(intervals):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def _overlaps(a0: float, a1: float, spans: list[tuple[float, float]]) -> bool:
    return any(min(a1, b1) - max(a0, b0) > 0 for b0, b1 in spans)


def _context_of(row: Any) -> dict:
    return {c: (row[c] if c in row and isinstance(row[c], str) else None) for c in CONTEXT_COLUMNS}


def apply_rules(segments: list[dict], people: Any, windows: Any, rules: dict[str, Path],
                fps: dict[str, float], tracked: Any = None) -> dict[str, Any]:
    """The final counted data from the counted run.

    segments  the counted run's summary records (one per segment, as load_summary gives them)
    people    the stage-1 candidates of the counted run of each segment (DataFrame: video_key, person_id,
              jaywalking_label, track_start_frame, track_end_frame, the context columns; frames relative to the
              segment's start)
    windows   the audit windows (DataFrame: video_key, start_second, seconds)
    rules     read_rules(); fps: {video_key: frames per second of the segment}
    tracked   optional: every tracked person of the counted run (video_key, person_id, track_start_frame,
              track_end_frame), for the count of tracked people under the stretch rule
    Returns {"segments", "people", "windows", "excluded" (rows video_key, reason, date), "steps", "log"}.
    """
    import pandas as pd
    segs = {s["video_key"]: dict(s) for s in segments}
    people = people.copy()
    people["person_id"] = people.person_id.astype(int)
    people["final_rule"] = ""
    windows = windows.copy()
    steps, log, excluded = [], [], []

    def step(name: str) -> None:
        steps.append({"step": name, "segments": len(segs), "hours": round(sum(s["hours"] for s in segs.values()), 2),
                      "candidates": sum(int(s["detected"]) for s in segs.values()),
                      "unmarked": sum(int(s["jaywalking"]) for s in segs.values()),
                      "at a marking": sum(int(s["compliant"]) for s in segs.values()),
                      "rejected": sum(int(s["rejected"]) for s in segs.values()),
                      "uncertain": sum(int(s["uncertain"]) for s in segs.values()),
                      "audit windows": len(windows), "candidate rows": len(people)})

    step("counted run")
    # 1 corrected labels
    by_key: dict[str, list[dict]] = {}
    for r in _read_csv(rules["corrected_labels"]):
        by_key.setdefault(r["video_key"], []).append(r)
    for key, rows in sorted(by_key.items()):
        if key not in segs:
            log.append({"rule": "1 corrected labels", "video_key": key, "person_id": "",
                        "what": "segment not in the counted run: nothing to correct"})
            continue
        contexts = [json.loads(r["context"]) if r["context"] else None for r in rows]
        new = counts_from_labels([r["label"] for r in rows], contexts)
        if new["detected"] != int(segs[key]["detected"]):
            raise ValueError(f"{key}: {new['detected']} corrected labels, {segs[key]['detected']} candidates")
        segs[key].update(new)
        mine = people.video_key == key
        have = set(people.loc[mine, "person_id"])
        if not have:
            log.append({"rule": "1 corrected labels", "video_key": key, "person_id": "",
                        "what": "no candidate rows of the counted run: counts corrected, candidate table not"})
            continue
        if have != {int(r["person_id"]) for r in rows}:
            raise ValueError(f"{key}: the corrected labels name other candidates than the counted run")
        for r, c in zip(rows, contexts):
            at = mine & (people.person_id == int(r["person_id"]))
            people.loc[at, "jaywalking_label"] = r["label"]
            for col in CONTEXT_COLUMNS:
                people.loc[at, col] = (c or {}).get(col)
            people.loc[at, "final_rule"] = "1 corrected label"
    step("1 corrected labels")
    # 2 whole segments
    reasons: list[tuple[str, dict]] = []
    reasons.append(("2a segments of the timing work left out",
                    {r["video_key"]: (r["reason"], r["date"]) for r in _read_csv(rules["left_out_timing"])}))
    vids: dict[str, list[str]] = {}
    for key in segs:
        vids.setdefault(video_of(key)[0], []).append(key)
    reports = {}
    for r in _read_csv(rules["playback_reports"]):
        for key in vids.get(r["video_id"], []):
            reports[key] = (f"video reported with {r['direction']} playback ({r['found_by']})", r["found_on"])
    reasons.append(("2b videos reported with altered playback speed", reports))
    removed = {}
    for r in _read_csv(rules["mapping_removed"]):
        for key in vids.get(r["video_id"], []):
            removed[key] = (r["reason"], r["removed_on"])
    reasons.append(("2c videos removed from the CROWD mapping as sped up", removed))
    for name, keys in reasons:
        for key, (reason, date) in sorted(keys.items()):
            if key in segs:
                del segs[key]
                excluded.append({"video_key": key, "reason": reason, "date": date})
                log.append({"rule": name, "video_key": key, "person_id": "", "what": "segment left out"})
        people = people[~people.video_key.isin(keys)]
        windows = windows[~windows.video_key.isin(keys)]
        step(name)
    # 3 stretches
    spans: dict[str, list[tuple[float, float]]] = {}
    for r in _read_csv(rules["stretches"]):
        a, b = (float(x) for x in r["stretch"].split("-"))
        spans.setdefault(r["video_key"], []).append((a, b))
    drop_people, drop_windows = [], []
    for key, sp in sorted(spans.items()):
        if key not in segs:
            log.append({"rule": "3 stretches", "video_key": key, "person_id": "",
                        "what": "segment not in the data any more (left out whole or not counted)"})
            continue
        s = segs[key]
        _, start, _ = video_of(key)
        end = start + float(s["hours"]) * 3600
        inside = [(max(a, start), min(b, end)) for a, b in merged(sp) if min(b, end) > max(a, start)]
        seconds = sum(b - a for a, b in inside)
        s["hours"] = round(float(s["hours"]) - seconds / 3600, 5)
        log.append({"rule": "3 stretches", "video_key": key, "person_id": "",
                    "what": f"{seconds:.1f} s out of the hours"})
        mine = people[people.video_key == key]
        if int(s["detected"]) and mine.empty:
            raise ValueError(f"{key}: candidates in the summary but no candidate rows to place in time")
        if key not in fps:
            if not mine.empty or (tracked is not None and (tracked.video_key == key).any()):
                raise ValueError(f"{key}: no frame rate to place its people in time")
            fps = dict(fps, **{key: 30.0})  # nobody to place: the value is not used
        f = float(fps[key])
        for i, p in mine.iterrows():
            t0 = start + float(p.track_start_frame) / f
            t1 = start + float(p.track_end_frame) / f
            if _overlaps(t0, t1, inside):
                drop_people.append(i)
                s["detected"] = int(s["detected"]) - 1
                s[_FIELD[p.jaywalking_label]] = int(s[_FIELD[p.jaywalking_label]]) - 1
                for k, v in flags(p.jaywalking_label, _context_of(p)).items():
                    s[k] = int(s[k]) - v
                log.append({"rule": "3 stretches", "video_key": key, "person_id": int(p.person_id),
                            "what": f"candidate left out ({p.jaywalking_label})"})
        if tracked is not None:
            t = tracked[tracked.video_key == key]
            n = sum(_overlaps(start + float(a) / f, start + float(b) / f, inside)
                    for a, b in zip(t.track_start_frame, t.track_end_frame))
            if n:
                s["tracked"] = int(s["tracked"]) - int(n)
                log.append({"rule": "3 stretches", "video_key": key, "person_id": "",
                            "what": f"{n} tracked people out of the count"})
        w = windows[windows.video_key == key]
        for i, r in w.iterrows():
            if _overlaps(float(r.start_second), float(r.start_second) + float(r.seconds), inside):
                drop_windows.append(i)
                log.append({"rule": "3 stretches", "video_key": key, "person_id": "",
                            "what": f"audit window at {r.start_second} s left out"})
    people = people.drop(index=drop_people)
    windows = windows.drop(index=drop_windows)
    step("3 sped-up or slowed stretches")
    return {"segments": list(segs.values()), "people": people, "windows": windows,
            "excluded": pd.DataFrame(excluded, columns=["video_key", "reason", "date"]), "steps": steps, "log": log}


# ------------------------------------------------------------------------------------------------------------------
# The state of the rules for the loaders: built once per rules file and inputs, cached on disk

PEOPLE_COLUMNS = ["video_key", "person_id", "machine", "run", "country", "jaywalking_label", "track_start_frame",
                  "track_end_frame", "transition_start_frame", "transition_end_frame", "marked_crosswalk",
                  "permissive_pedestrian_signal", "authorised_crossing_sign", "traffic_light"]
_STATE: dict | None = None
_STATE_FOR: Path | None = None
_BUILDING = False


def rules_file() -> Path | None:
    """The rules file in force, or None (see the module's docstring)."""
    v = os.environ.get(ENV)
    if v is not None:
        w = v.strip().lower()
        if w in ("", "0", "off", "false", "no"):
            return None
        if w in ("1", "on", "true", "yes"):
            return RULES
        return Path(v).expanduser().resolve()
    if RULES.is_file() and json.loads(RULES.read_text(encoding="utf-8")).get("in_force") is True:
        return RULES
    return None


def state() -> dict | None:
    global _STATE, _STATE_FOR
    if _BUILDING:
        return None
    f = rules_file()
    if f is None:
        return None
    if _STATE is None or _STATE_FOR != f:
        _STATE, _STATE_FOR = build_state(f), f
    return _STATE


def _fingerprint(f: Path, rules: dict) -> str:
    h = hashlib.sha256(Path(f).read_bytes())
    here = Path(__file__).resolve().parent
    for name in ("exclusions.py", "counted_runs.py"):
        h.update((here / name).read_bytes())
    paths = []
    for v in rules.values():
        if isinstance(v, Path):
            paths += sorted(v.glob("summary_*.json")) if v.is_dir() else [v]
    sup = Path(rules["pickle"]).parent / "per_person_missing_rows.csv" if "pickle" in rules else None
    for p in paths + ([sup] if sup else []):
        st = p.stat() if p.exists() else None
        h.update(f"{p}|{st.st_size if st else -1}|{st.st_mtime_ns if st else -1}".encode())
    return h.hexdigest()[:20]


def build_state(f: str | Path, cache: bool = True) -> dict:
    """The final counted data under the rules file f, from its inputs "summaries" (folder of the run summaries),
    "pickle" (combined results), "windows" (audit windows) and optional "segment_fps" (video_key, fps)."""
    global _BUILDING
    f = Path(f)
    rules = read_rules(f)
    folder = Path(os.environ.get("CROWD_FINAL_RULES_CACHE", Path(tempfile.gettempdir()) / "crowd_final_rules"))
    target = folder / f"state_{_fingerprint(f, rules)}.pkl"
    if cache and target.is_file():
        return pickle.loads(target.read_bytes())
    _BUILDING = True
    try:
        st = _build(f, rules)
    finally:
        _BUILDING = False
    if cache:
        folder.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".tmp")
        tmp.write_bytes(pickle.dumps(st))
        tmp.replace(target)
    return st


def _build(f: Path, rules: dict) -> dict:
    import pandas as pd
    from counted_runs import counted_people, counted_runs, with_missing_rows
    counted: dict[str, dict] = {}
    runs_of: dict[str, set] = {}
    for path in sorted(Path(rules["summaries"]).glob("summary_*.json")):
        machine = re.match(r"summary_([a-z0-9]+)", path.name).group(1)
        payload = _raw_summary(path)
        runs = {(machine, run) for run in payload.get("failed_by_run", {})}
        for s in payload["segments"]:
            if s["video_key"] not in counted:
                counted[s["video_key"]] = s
                runs_of[s["video_key"]] = runs
    data = pd.read_pickle(rules["pickle"])
    everyone = with_missing_rows(data["per_person"])
    status = counted_runs(everyone, counted, runs_of)
    rows = counted_people(everyone, counted, status).copy()
    rows["person_id"] = rows.person_id.astype(int)
    fps, light = {}, {}
    for (machine, run, key), d in data["details"].items():
        fps[(machine, run, key)] = d.get("fps")
        for p in ((d.get("result") or {}).get("person_decisions") or []):
            light[(machine, run, key, int(p["person_id"]))] = (p.get("context") or {}).get("traffic_light")
    rows["traffic_light"] = [light.get(t) for t in zip(rows.machine, rows.run, rows.video_key, rows.person_id)]
    seg_fps = {}
    if rules.get("segment_fps") and Path(rules["segment_fps"]).is_file():
        t = pd.read_csv(rules["segment_fps"])
        seg_fps.update(dict(zip(t.video_key, t.fps)))
    for key, c in status.items():
        run = c.run if c.status == "in_table" else c.fallback
        if run and fps.get((*run, key)):
            seg_fps[key] = float(fps[(*run, key)])
    # tracked people: the counted run's rows, or for a segment without judged crossings the rows of its last run
    pick = {k: c.fallback for k, c in status.items() if c.status != "in_table" and c.fallback}
    extra = everyone[[pick.get(k) == (m, r) for k, m, r in zip(everyone.video_key, everyone.machine, everyone.run)]]
    tracked = pd.concat([rows, extra], ignore_index=True)
    windows = pd.read_csv(rules["windows"])
    windows = windows[~windows.video_key.map(_key).isin(_listed_keys())]
    cands = rows[rows.predicted_crossing == True][PEOPLE_COLUMNS]  # noqa: E712
    res = apply_rules(list(counted.values()), cands, windows, rules, seg_fps,
                      tracked=tracked[["video_key", "person_id", "track_start_frame", "track_end_frame"]])
    rule2 = {r.video_key: r.reason for r in res["excluded"].itertuples()}
    out_people = res["people"]
    relabel = {}
    for r in out_people[out_people.final_rule == "1 corrected label"].itertuples():
        relabel[(r.machine, r.run, r.video_key, int(r.person_id))] = (
            r.jaywalking_label, {c: getattr(r, c) for c in CONTEXT_COLUMNS if isinstance(getattr(r, c), str)})
    before = set(zip(cands.machine, cands.run, cands.video_key, cands.person_id.astype(int)))
    after = set(zip(out_people.machine, out_people.run, out_people.video_key, out_people.person_id.astype(int)))
    drop_people = {t for t in before - after if t[2] not in rule2}
    wb = set(zip(windows.video_key, windows.start_second.astype(int)))
    wa = set(zip(res["windows"].video_key, res["windows"].start_second.astype(int)))
    drop_windows = {t for t in wb - wa if t[0] not in rule2}
    return {"rules_file": str(f), "segments": {s["video_key"]: s for s in res["segments"]}, "rule2": rule2,
            "relabel": relabel, "drop_people": drop_people, "drop_windows": drop_windows,
            "excluded": res["excluded"], "steps": res["steps"], "log": res["log"], "people": out_people,
            "windows": res["windows"],
            "status": pd.Series([c.status for c in status.values()]).value_counts().to_dict(),
            "candidate_rows_with_traffic_light": int(cands.traffic_light.notna().sum()),
            "law_links": law_links(rules)}


def law_links(rules: dict) -> dict:
    """{(machine of the record, run, segment, person): counted machine} for the stage-3 records made on a second copy
    of a counted segment that may count for the counted crossing (rules key "law_second_copy", a file written by
    scripts/crowd/law_second_copy.py: same detection file and same stage-2 result in both copies; only rows whose
    check holds are linked)."""
    if not rules.get("law_second_copy"):
        return {}
    return {(r["record_machine"], r["run"], r["video_key"], int(r["person_id"])): r["counted_machine"]
            for r in _read_csv(rules["law_second_copy"]) if str(r["linked"]).lower() == "true"}
