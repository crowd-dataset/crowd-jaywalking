"""The final counted data: audit of the rules of scripts/crowd/exclusions.py, checks, and the estimator chain.

The rules are implemented once, in exclusions.apply_rules, and applied on load by exclusions' loaders when they are
in force (the flag of configs/final_rules.json, or CROWD_FINAL_RULES). The counted run as written (run summaries,
audit windows, per-person table) is never replaced. This script writes into --output-dir only:

  build      steps.csv (segments, hours, candidates, unmarked, at a marking after each rule), changes.csv (every
             change), excluded_segments.csv (the list of configs/excluded_segments.csv plus the segments left out by
             rule 2), candidates.csv.gz (the final stage-1 candidates), build.json; and the check that the loaders
             agree with the rules' own result: the loaded summaries equal the final records, the per-person table
             loaded by load_results gives every segment's counts, and the loaded audit windows are the final ones
  coverage   (rules in force) where_frame_by_country.csv: by country the final unmarked crossings, those outside the
             where sample's frame (--where-frame: the unmarked rows of the release's crossings.csv the sample was
             drawn from; in it: the same machine, run, segment and person, or the same segment and person with the
             same track and crossing frames from another run) and among them those that became unmarked only
             through the label correction, and those in it as another run; where_outside_frame.csv: those
             crossings; law_coverage.csv: by country with a rule set, stage-3 records (after the loader) and
             unmarked crossings; law_missing.csv: the unmarked crossings in such countries without a record
  estimates  the estimator chain of the what-if analyses (channelling A, locality counts, map models,
             primary_analysis preference and countries) on the counted run through the loaders, into estimates/
  compare    estimators before (--before, a folder of that chain) and after, and the countries that change most

    uv run --no-project -p 3.12 --with 'pandas>=3' --with statsmodels --with scipy --with plotly --with kaleido \\
        --with numpyro --with jax --with matplotlib \\
        python scripts/crowd/final_data.py --output-dir OUTPUT_DIR [--rules RULES] [--parts build coverage ...] \\
        [--before COUNTED_RUN_ESTIMATES_DIR]
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ROOT = HERE.parents[1]

import exclusions  # noqa: E402


def _rules_on(path: Path) -> None:
    os.environ[exclusions.ENV] = str(Path(path).resolve())
    exclusions._STATE = None


@contextlib.contextmanager
def rules_off():
    old = os.environ.get(exclusions.ENV)
    os.environ[exclusions.ENV] = "off"
    exclusions._STATE = None
    try:
        yield
    finally:
        if old is None:
            del os.environ[exclusions.ENV]
        else:
            os.environ[exclusions.ENV] = old
        exclusions._STATE = None


def build(args) -> None:
    import pandas as pd
    from counted_runs import counted_people, counted_runs, load_summaries
    out = args.output_dir
    st = exclusions.build_state(args.rules, cache=False)
    rules = exclusions.read_rules(args.rules)
    st["people"].to_csv(out / "candidates.csv.gz", index=False)
    listed = pd.read_csv(exclusions.LIST)
    pd.concat([listed, st["excluded"]], ignore_index=True).to_csv(out / "excluded_segments.csv", index=False)
    pd.DataFrame(st["steps"]).to_csv(out / "steps.csv", index=False)
    pd.DataFrame(st["log"]).to_csv(out / "changes.csv", index=False)
    # the loaders against the rules' own result
    _rules_on(args.rules)
    summaries = sorted(Path(rules["summaries"]).glob("summary_*.json"))
    loaded, runs_of = load_summaries(summaries)
    check = {"summaries_equal_final_records": loaded == st["segments"]}
    people = exclusions.load_results(rules["pickle"])["per_person"]
    status = counted_runs(people, loaded, runs_of)
    cand = counted_people(people, loaded, status)
    cand = cand[cand.predicted_crossing == True]  # noqa: E712
    g = cand.groupby("video_key").jaywalking_label.agg(j=lambda x: int((x == "JAYWALKING").sum()),
                                                       c=lambda x: int((x == "COMPLIANT").sum()), d="size")
    bad = [k for k, r in g.iterrows() if (loaded[k]["jaywalking"], loaded[k]["compliant"], loaded[k]["detected"])
           != (r.j, r.c, r.d)]
    check["segments_with_candidate_rows"] = len(g)
    check["segments_whose_loaded_rows_differ_from_their_summary"] = bad[:20]
    check["segments_with_candidates_but_no_matching_rows"] = sorted(
        k for k, s in loaded.items() if int(s["detected"]) and k not in g.index)[:20]
    check["loaded_candidates_equal_final_candidates"] = (
        set(zip(cand.machine, cand.run, cand.video_key, cand.person_id.astype(int)))
        == set(zip(st["people"].machine, st["people"].run, st["people"].video_key, st["people"].person_id)))
    w = exclusions.read_windows(rules["windows"])
    check["loaded_windows_equal_final_windows"] = (
        set(zip(w.video_key, w.start_second)) == set(zip(st["windows"].video_key, st["windows"].start_second)))
    meta = {"rules": {k: str(v) for k, v in rules.items()}, "counted_run_status": st["status"],
            "candidate_rows_with_traffic_light": st["candidate_rows_with_traffic_light"], "check": check}
    (out / "build.json").write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")
    print(pd.DataFrame(st["steps"]).to_string(index=False))
    print(json.dumps(check, indent=1, default=str))
    ok = (check["summaries_equal_final_records"] and not bad and check["loaded_candidates_equal_final_candidates"]
          and check["loaded_windows_equal_final_windows"])
    if not ok:
        raise SystemExit("the loaders do not agree with the rules' own result (build.json)")


FRAME_COLUMNS = ("track_start_frame", "track_end_frame", "transition_start_frame", "transition_end_frame")


def _frames(values) -> tuple:
    return tuple(None if v is None or str(v) in ("", "nan") else int(float(v)) for v in values)


def frame_keys(path: Path) -> dict[tuple, tuple]:
    """The where sample's frame: {(machine, run, segment, person): (track and crossing frames)} of the unmarked rows of
    the release's crossings.csv, checked by its hash and row count (scripts/crowd/where_sample.py)."""
    from where_sample import unmarked_rows
    return {(r["machine"], r["run"], r["video_key"], int(r["person_id"])): _frames(r[c] for c in FRAME_COLUMNS)
            for r in unmarked_rows(path)}


def where_frame_table(unmarked, frame: dict, newly: set, was: set):
    """Marks each final unmarked crossing: relabelled_in (unmarked only through the label correction);
    in_frame_as_other_run (the frame holds no row with its full key, but one with the same segment and person and the
    same track and crossing frames, from another run of the segment; frame_key gives that row's key); outside_frame
    (neither its key nor such a row in the frame: it could not be drawn). Returns (crossings, table by country)."""
    unmarked = unmarked.copy()
    keys = list(zip(unmarked.machine, unmarked.run, unmarked.video_key, unmarked.person_id.astype(int)))
    frames = [_frames(v) for v in zip(*(unmarked[c] for c in FRAME_COLUMNS))]
    by_person: dict[tuple, list] = {}
    for k, f in frame.items():
        by_person.setdefault(k[2:], []).append((k, f))
    other = []
    for t, f in zip(keys, frames):
        match = None if t in frame else next((k for k, g in by_person.get(t[2:], []) if g == f), None)
        other.append(match)
    unmarked["relabelled_in"] = [t in newly and t[2:] not in was for t in keys]
    unmarked["in_frame_as_other_run"] = [m is not None for m in other]
    unmarked["frame_key"] = ["/".join(map(str, m)) if m else "" for m in other]
    unmarked["outside_frame"] = [t not in frame and m is None for t, m in zip(keys, other)]
    by = unmarked.groupby("country").agg(final_unmarked=("person_id", "size"),
                                         outside_frame=("outside_frame", "sum"),
                                         relabelled_in=("relabelled_in", "sum"),
                                         in_frame_as_other_run=("in_frame_as_other_run", "sum")).reset_index()
    by["share_outside"] = (by.outside_frame / by.final_unmarked).round(5)
    return unmarked, by.sort_values(["share_outside", "country"], ascending=[False, True]).reset_index(drop=True)


def coverage(args) -> None:
    """Where sample's frame and stage-3 coverage under the rules (descriptive)."""
    import pandas as pd
    _rules_on(args.rules)
    st = exclusions.state()
    rules = exclusions.read_rules(args.rules)
    out = args.output_dir
    people = st["people"]
    unmarked = people[people.jaywalking_label == "JAYWALKING"].copy()
    newly = {t for t, (label, _) in st["relabel"].items() if label == "JAYWALKING"}
    old = pd.read_csv(exclusions.read_rules(args.rules)["corrected_labels"])
    was = {(k, int(p)) for k, p, o in zip(old.video_key, old.person_id, old.old_label) if o == "JAYWALKING"}
    frame = frame_keys(args.where_frame)
    unmarked, by = where_frame_table(unmarked, frame, newly, was)
    by.to_csv(out / "where_frame_by_country.csv", index=False)
    cols = ["video_key", "person_id", "machine", "run", "country", "relabelled_in", "outside_frame",
            "in_frame_as_other_run", "frame_key"]
    unmarked.loc[unmarked.outside_frame | unmarked.in_frame_as_other_run, cols].to_csv(
        out / "where_outside_frame.csv", index=False)
    drawn = set(pd.read_csv(args.where_sample, dtype=str, keep_default_na=False).crossing_id)
    data = exclusions.load_results(rules["pickle"])
    law = data["law"]
    law = law[law.source == "."]
    iso = data["per_person"][["country", "iso3"]].drop_duplicates("country").set_index("country").iso3
    unmarked["iso3"] = unmarked.country.map(iso)
    keys = set(zip(law.machine, law.run, law.video_id.astype(str), law.person_id.astype(int)))
    unmarked["law"] = [(m, r, k, int(p)) in keys for m, r, k, p in
                       zip(unmarked.machine, unmarked.run, unmarked.video_key, unmarked.person_id)]
    ruled = unmarked[unmarked.iso3.isin(set(law.country))]
    c = ruled.groupby("country").agg(unmarked=("law", "size"), records=("law", "sum")).reset_index()
    c["coverage"] = (c.records / c.unmarked).round(4)
    c.to_csv(out / "law_coverage.csv", index=False)
    miss = ruled[~ruled.law].copy()
    miss["unmarked_only_after_correction"] = miss.relabelled_in
    miss[["video_key", "person_id", "machine", "run", "country", "unmarked_only_after_correction"]].to_csv(
        out / "law_missing.csv", index=False)
    on_final = set(zip(unmarked.machine, unmarked.run, unmarked.video_key, unmarked.person_id.astype(int)))
    summary = {"final_unmarked": len(unmarked), "where_frame_rows": len(frame),
               "outside_where_frame": int(unmarked.outside_frame.sum()),
               "outside_where_frame_relabelled_in": int((unmarked.outside_frame & unmarked.relabelled_in).sum()),
               "outside_where_frame_not_relabelled": int((unmarked.outside_frame & ~unmarked.relabelled_in).sum()),
               "in_frame_as_other_run": int(unmarked.in_frame_as_other_run.sum()),
               "in_frame_as_other_run_drawn": int(sum(k in drawn for k in unmarked.frame_key if k)),
               "unmarked_only_after_correction": int(unmarked.relabelled_in.sum()),
               "law_countries": int(c.shape[0]), "unmarked_in_law_countries": int(len(ruled)),
               "law_records_on_final_unmarked": int(ruled.law.sum()),
               "law_records_after_loader": int(len(law)),
               "law_records_after_loader_not_on_a_final_unmarked_crossing": int(sum(
                   t not in on_final for t in zip(law.machine, law.run, law.video_id.astype(str),
                                                  law.person_id.astype(int)))),
               "missing": int((~ruled.law).sum()),
               "missing_unmarked_only_after_correction": int(miss.relabelled_in.sum())}
    (out / "coverage.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


def estimates(args) -> None:
    """The estimator chain of the what-if analyses on the counted run as written; the loaders apply the rules when
    they are in force (in this process and in the scripts it starts)."""
    from box_file_whatif import AUDITS, load_segments
    from locality_multilevel import build as build_localities, load_windows
    v = args.output_dir / "estimates"
    summaries = sorted(args.stats.glob("summary_*.json"))
    windows = args.windows
    py = sys.executable

    def run(*cmd):
        print(" ".join(map(str, cmd)), flush=True)
        subprocess.run([py, *map(str, cmd)], check=True)

    (v / "1A").mkdir(parents=True, exist_ok=True)
    shutil.copy(args.segment_fps, v / "1A/segment_fps.csv")
    run(HERE / "channelling.py", "--parts", "A", "--windows", windows, "--output-dir", v / "1A",
        "--summaries", *summaries)
    (v / "2C").mkdir(parents=True, exist_ok=True)
    segments = load_segments(summaries)
    for audit in AUDITS:
        d = build_localities(segments, load_windows(windows, audit), "none")
        d["loc"].to_csv(v / "2C" / f"J_localities_counts_{audit}.csv", index=False)
    (v / "4B").mkdir(parents=True, exist_ok=True)
    run(HERE / "osm_provision_models.py", "--output-dir", v / "4B", "--osm", args.osm,
        "--countries", str(v / "1A/A1_countries_{audit}.csv"),
        "--localities", str(v / "2C/J_localities_counts_{audit}.csv"))
    run(HERE / "primary_analysis.py", "--parts", "preference", "countries", "table", "--output-dir", v / "4A",
        "--countries", str(v / "1A/A1_countries_{audit}.csv"), "--cities", str(v / "1A/A5_cities_{audit}.csv"),
        "--localities", str(v / "2C/J_localities_counts_{audit}.csv"), "--windows", windows,
        "--summaries", *summaries)
    (v / "inputs").mkdir(exist_ok=True)
    (v / "inputs/summaries").mkdir(exist_ok=True)
    for path in summaries:  # as written; read through load_summary like every summary
        shutil.copy(path, v / "inputs/summaries" / path.name)


def compare(args) -> None:
    import pandas as pd
    from box_file_whatif import load_segments
    from retime_estimates import cell, estimates as rows_of
    if args.before is None:
        raise SystemExit("part compare needs --before")
    out = args.output_dir / "compare"
    out.mkdir(exist_ok=True)
    with rules_off():  # the counted run before the rules
        before = rows_of(args.before)
        s_before = load_segments(sorted((args.before / "inputs/summaries").glob("summary_*.json")))
    after = rows_of(args.output_dir / "estimates")
    pd.DataFrame([{"estimate": b["estimate"], "counted run": cell(b), "final": cell(a),
                   "value_before": b["value"], "value_after": a["value"], "low_after": a.get("low", ""),
                   "high_after": a.get("high", ""), "n_after": a.get("n", "")}
                  for b, a in zip(before, after)]).to_csv(out / "estimators.csv", index=False)
    rows = []
    after_dir = args.output_dir / "estimates/inputs/summaries"
    for name, s in (("before", s_before), ("after", load_segments(sorted(after_dir.glob("summary_*.json"))))):
        g = s.groupby("country")[["hours", "jaywalking", "compliant", "detected"]].sum()
        g["share"] = g.jaywalking / (g.jaywalking + g.compliant)
        g["rate"] = g.jaywalking / g.hours
        rows.append(g.add_suffix(f"_{name}"))
    c = rows[0].join(rows[1], how="outer")
    c["share_change"] = c.share_after - c.share_before
    c["rate_change"] = c.rate_after - c.rate_before
    c["rank_share"] = c.share_change.abs().rank(ascending=False)
    c["rank_rate"] = c.rate_change.abs().rank(ascending=False)
    c.round(5).sort_values("rank_share").to_csv(out / "countries.csv")
    print(pd.read_csv(out / "estimators.csv")[["estimate", "counted run", "final"]].to_string(index=False))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--rules", type=Path, default=exclusions.RULES)
    p.add_argument("--parts", nargs="+", default=["build", "coverage"])
    p.add_argument("--stats", type=Path, default=ROOT / "paper_data/stats")
    p.add_argument("--windows", type=Path, default=ROOT / "results/audit_windows.csv")
    p.add_argument("--segment-fps", type=Path, default=ROOT / "work/countries/segment_fps.csv")
    p.add_argument("--osm", type=Path, default=ROOT / "work/map/D_osm_locality_measures.csv")
    p.add_argument("--where-frame", type=Path,
                   default=Path.home() / "crowd-jaywalking-results/release_4tu/crossings.csv",
                   help="the release's crossings.csv the where sample was drawn from (part coverage)")
    p.add_argument("--where-sample", type=Path, default=ROOT / "work/where_sample/sample.csv",
                   help="the where sample (part coverage: which crossings in the frame as another run were drawn)")
    p.add_argument("--before", type=Path,
                   help="the estimator chain's output on the counted run (with inputs/summaries), for part compare")
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for part in args.parts:
        {"build": build, "coverage": coverage, "estimates": estimates, "compare": compare}[part](args)


if __name__ == "__main__":
    main()
