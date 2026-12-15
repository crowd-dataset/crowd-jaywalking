"""Re-timing of the segments with displaced box rows: stage 2 answers on the corrected pictures, and the estimates.

Inputs: the stage 2 output of the corrected segments and the controls (<stage2>/segments/<key>.json, written by
spike/retime_stage2.py), the work lists (work/retiming/work: candidates.csv with the counted run's
answer and label of every candidate), the alignment table (align_segments.csv) and the segment table with the
restored ids (box_lead_v2.py: all_segments.csv).

Decisions (fixed on the alignment measurement, before any stage 2 answer of the corrected pictures existed):
  corrected   segments whose corrected pairing was confirmed ("N confirmed")
  old         segments whose old pairing is right ("O passes"), and the one segment without a usable row
  left out    LEFT_OUT below: the 3 unreadable segments, the one with a third shift, and the 4 where neither
              pairing fits (a deviation from the rule written earlier, which corrected "cannot tell" by rule)

Parts (--parts):
  collect     one row per judged candidate (new and old answer and label, role, country, machine of the counted
              run): candidates_new.csv; completeness against the stage 2 list: completeness.json
  compare     controls (unchanged pairing): new against old (run-to-run agreement), overall and by machine;
              corrected candidates: transition table of the labels, rejected share before and after (Wilson 95%),
              counts by country before and after: compare.json, transitions.csv, controls_by_machine.csv,
              by_country.csv
  variants    the counted summaries copied and changed: corrected (new labels in the corrected segments, the
              left-out segments removed with their hours and audit windows) and corrected_portugal_old (the same,
              with the 3 unreadable Portugal segments kept at their old answers); the estimates of
              scripts/crowd/primary_analysis.py and the map models on each (as box_lead.py's what-if does)
  table       one table: as counted and without |lead| >= 3 (from box_lead_v2.py's what-if) next to the two
              corrected variants (estimates_compare.csv), and the column for the robustness table from the
              corrected variant (robust_column.csv)

A candidate of a corrected segment that stage 2 could not judge again (no pictures) counts as no decision
(uncertain) only if it is on the explicit list --not-judged (with its reason); it is in no rejected share. Any other
mismatch between judged and detected candidates stops the variants part.

    uv run --no-project -p 3.12 --with 'pandas>=3' --with statsmodels --with scipy --with plotly --with kaleido \\
        --with numpyro --with jax --with matplotlib \\
        python scripts/crowd/retime_estimates.py --parts collect compare variants table
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ROOT = HERE.parents[1]
RES = ROOT / "work"
R21 = RES / "retiming"

LEFT_OUT = {
    "crowd_MFn0KOlh6n4_s000160_e001177": "unreadable", "crowd_MI785dJ8ips_s000145_e002280": "unreadable",
    "crowd_j_aOUr8eaSQ_s000148_e001371": "unreadable", "crowd_-loKmVacOPU_s000070_e001439": "third shift",
    "crowd_JmM5VsYxlsU_s000035_e000049": "neither pairing fits", "crowd_JmM5VsYxlsU_s000050_e005232":
    "neither pairing fits", "crowd_l9UQNCyozc0_s001391_e002179": "neither pairing fits",
    "crowd_zz4HCRvruLU_s000015_e000797": "neither pairing fits"}
PORTUGAL = {k for k, why in LEFT_OUT.items() if why == "unreadable"}
LABEL = {"REJECTED": "rejected", "NOT_EVALUATED": "rejected", "JAYWALKING": "unmarked", "COMPLIANT": "at a marking",
         "UNCERTAIN": "uncertain"}
FIELD = {"rejected": "rejected", "unmarked": "jaywalking", "at a marking": "compliant", "uncertain": "uncertain"}
CLASSES = ("rejected", "unmarked", "at a marking", "uncertain")


def wilson(k: int, n: int, z: float = 1.959964) -> list:
    if n == 0:
        return [None, None]
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5 / (1 + z * z / n)
    return [round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)]


def segment_counts(labels: list[str], contexts: list[dict | None]) -> dict:
    """A segment's counts as scripts/crowd/summarise_runs.py makes them, from its candidates' labels (stage 2's
    names) and contexts: detected, rejected, compliant, jaywalking, uncertain, and zebra / light / sign among the
    compliant ones."""
    row = {"detected": 0, "rejected": 0, "compliant": 0, "jaywalking": 0, "uncertain": 0, "zebra": 0, "light": 0,
           "sign": 0}
    for label, context in zip(labels, contexts):
        row["detected"] += 1
        row[FIELD[LABEL[label]]] += 1
        if label == "COMPLIANT":
            context = context or {}
            row["zebra"] += context.get("marked_crosswalk") == "YES"
            row["light"] += (context.get("traffic_light") == "YES"
                             or context.get("permissive_pedestrian_signal") == "YES")
            row["sign"] += context.get("authorised_crossing_sign") == "YES"
    return row


# ------------------------------------------------------------------------------------------------------ collect

def collect(args) -> None:
    align = {r["video_key"]: r for r in csv.DictReader(open(args.align, encoding="utf-8"))}
    table = {r["video_key"]: r for r in csv.DictReader(open(args.segments, encoding="utf-8"))}
    listed = open(args.keys, encoding="utf-8").read().split()
    old = [c for c in csv.DictReader(open(R21 / "work/candidates.csv", encoding="utf-8"))
           if c["role"] in ("scope", "control")]
    corrected = {k for k, r in align.items() if r["decision"] == "N confirmed" and "scope" in r["groups"].split(";")}
    rows, missing = [], []
    for c in old:
        key, person = c["video_key"], c["person_id"]
        if c["role"] == "scope" and key not in corrected:
            continue
        f = args.stage2 / "segments" / f"{key}.json"
        new = json.loads(f.read_text())["candidates"].get(person) if f.is_file() else None
        if not new or new.get("status") != "judged":
            missing.append({"video_key": key, "person_id": person, "role": c["role"],
                            "reason": "segment not in the output" if not f.is_file() else
                            ("candidate not in the output" if not new else new.get("status"))})
            continue
        rows.append({"video_key": key, "person_id": person, "role": c["role"],
                     "country": table[key]["country"], "machine": table[key]["run"].split("/")[0],
                     "old_answer": c["answer"], "old_label": c["label"], "new_answer": new.get("answer"),
                     "new_label": new.get("label"), "new_context": json.dumps(new.get("context"))})
    with open(args.output_dir / "candidates_new.csv", "w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    out = {"listed_segments": len(listed), "segments_in_output": len(list((args.stage2 / "segments").glob("*.json"))),
           "corrected_segments": len(corrected), "corrected_listed": len(corrected & set(listed)),
           "judged": Counter(r["role"] for r in rows),
           "expected": Counter(c["role"] for c in old if c["role"] == "control" or c["video_key"] in corrected),
           "missing": missing}
    (args.output_dir / "completeness.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "missing"} | {"missing": len(missing)}, indent=1))


# ------------------------------------------------------------------------------------------------------ compare

def compare(args) -> None:
    rows = list(csv.DictReader(open(args.output_dir / "candidates_new.csv", encoding="utf-8")))
    out = {}
    ctl = [r for r in rows if r["role"] == "control"]
    same = [r for r in ctl if r["old_label"] == r["new_label"] and r["old_answer"] == r["new_answer"]]
    out["controls"] = {"n": len(ctl), "identical_answer_and_label": len(same),
                       "share": round(len(same) / len(ctl), 4), "ci95": wilson(len(same), len(ctl)),
                       "label_identical": sum(r["old_label"] == r["new_label"] for r in ctl),
                       "changes": Counter(f"{LABEL[r['old_label']]} -> {LABEL[r['new_label']]}" for r in ctl
                                          if r["old_label"] != r["new_label"])}
    machines = []
    for m in sorted({r["machine"] for r in ctl}):
        g = [r for r in ctl if r["machine"] == m]
        k = sum(r["old_label"] == r["new_label"] and r["old_answer"] == r["new_answer"] for r in g)
        machines.append({"machine": m, "n": len(g), "identical": k, "share": round(k / len(g), 4),
                         "ci95_low": wilson(k, len(g))[0], "ci95_high": wilson(k, len(g))[1]})
    write(args.output_dir / "controls_by_machine.csv", machines)
    cor = [r for r in rows if r["role"] == "scope"]
    trans = Counter((LABEL[r["old_label"]], LABEL[r["new_label"]]) for r in cor)
    write(args.output_dir / "transitions.csv",
          [{"old": a, **{b: trans.get((a, b), 0) for b in CLASSES}, "all": sum(trans.get((a, b), 0) for b in CLASSES)}
           for a in CLASSES])
    n = len(cor)
    before = sum(LABEL[r["old_label"]] == "rejected" for r in cor)
    after = sum(LABEL[r["new_label"]] == "rejected" for r in cor)
    out["corrected"] = {"n": n, "rejected_before": before, "rejected_before_share": round(before / n, 4),
                        "rejected_before_ci95": wilson(before, n), "rejected_after": after,
                        "rejected_after_share": round(after / n, 4), "rejected_after_ci95": wilson(after, n),
                        "label_changed": sum(r["old_label"] != r["new_label"] for r in cor)}
    countries = []
    for country in sorted({r["country"] for r in cor}):
        g = [r for r in cor if r["country"] == country]
        row = {"country": country, "candidates": len(g)}
        for side in ("old", "new"):
            c = Counter(LABEL[r[f"{side}_label"]] for r in g)
            for cls in CLASSES:
                row[f"{side}_{cls}"] = c.get(cls, 0)
        row["change_unmarked"] = row["new_unmarked"] - row["old_unmarked"]
        row["change_at_a_marking"] = row["new_at a marking"] - row["old_at a marking"]
        countries.append(row)
    countries.sort(key=lambda r: -abs(r["change_unmarked"]) - abs(r["change_at_a_marking"]))
    write(args.output_dir / "by_country.csv", countries)
    (args.output_dir / "compare.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


def write(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


# ----------------------------------------------------------------------------------------------------- variants

def not_judged_again(path: Path) -> list[dict]:
    """The explicit list of corrected-segment candidates that stage 2 could not judge again (no pictures), with their
    reason. They are the only exception to the check that every candidate of a corrected segment has a new answer;
    each counts as no decision (UNCERTAIN) and is in no rejected share."""
    if not path.is_file():
        return []
    return [r for r in csv.DictReader(open(path, encoding="utf-8")) if r["role"] == "scope"]


def new_counts(args) -> dict:
    """{video_key: counts} of the corrected segments from the new labels (every candidate of the segment); the
    candidates on the list of args.not_judged count as UNCERTAIN without context."""
    by_key: dict = {}
    seen = set()
    for r in csv.DictReader(open(args.output_dir / "candidates_new.csv", encoding="utf-8")):
        if r["role"] == "scope":
            by_key.setdefault(r["video_key"], []).append((r["new_label"], json.loads(r["new_context"])))
            seen.add((r["video_key"], r["person_id"]))
    for r in not_judged_again(args.not_judged):
        if (r["video_key"], r["person_id"]) in seen:
            raise SystemExit(f"{r['video_key']} person {r['person_id']}: on the list but judged again")
        by_key.setdefault(r["video_key"], []).append(("UNCERTAIN", None))
    return {k: segment_counts([a for a, _ in v], [b for _, b in v]) for k, v in by_key.items()}


def variants(args) -> None:
    import pandas as pd
    from box_file_whatif import AUDITS, load_segments
    from locality_multilevel import build, load_windows
    counts = new_counts(args)
    py = sys.executable

    def run(*cmd):
        print(" ".join(map(str, cmd)), flush=True)
        subprocess.run([py, *map(str, cmd)], check=True)

    meta = {}
    for variant, drop in (("corrected", set(LEFT_OUT)), ("corrected_portugal_old", set(LEFT_OUT) - PORTUGAL)):
        v = args.output_dir / "whatif" / variant
        folder = v / "inputs" / "summaries"
        folder.mkdir(parents=True, exist_ok=True)
        removed = changed = 0
        for path in sorted(args.stats.glob("summary_*.json")):
            payload = json.loads(path.read_text(encoding="utf-8"))
            kept = []
            for s in payload["segments"]:
                if s["video_key"] in drop:
                    removed += 1
                    continue
                if s["video_key"] in counts:
                    new = counts[s["video_key"]]
                    if new["detected"] != s["detected"]:
                        raise SystemExit(f"{s['video_key']}: {new['detected']} judged, {s['detected']} detected")
                    s = dict(s, **new)
                    changed += 1
                kept.append(s)
            payload["segments"] = kept
            (folder / path.name).write_text(json.dumps(payload), encoding="utf-8")
        windows = pd.read_csv(args.windows)
        windows = windows[~windows.video_key.isin(drop)]
        windows.to_csv(v / "inputs" / "audit_windows.csv", index=False)
        windows = v / "inputs" / "audit_windows.csv"
        meta[variant] = {"dropped_segments": len(drop), "summary_records_removed": removed,
                         "summary_records_changed": changed, "audit_windows_kept": int(len(pd.read_csv(windows)))}
        summaries = sorted(folder.glob("summary_*.json"))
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
    (args.output_dir / "whatif" / "whatif_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(json.dumps(meta, indent=1))


# -------------------------------------------------------------------------------------------------------- table

ROBUST = (("Pooled psi, Qwen", "p", ("preference", "preference_pooled_psi", "all countries, REML, Hartung-Knapp",
                                     "qwen")),
          ("Pooled psi, Gemma", "p", ("preference", "preference_pooled_psi", "all countries, REML, Hartung-Knapp",
                                      "gemma")),
          ("Countries: logit u on logit s, Qwen", "p", ("countries", "composition_slope",
                                                        "logit s only (all countries)", "qwen")),
          ("  Gemma", "p", ("countries", "composition_slope", "logit s only (all countries)", "gemma")),
          ("  with controls, Qwen", "p", ("countries", "composition_slope", "with log GDP, urban share, road deaths",
                                          "qwen")),
          ("  with controls, Gemma", "p", ("countries", "composition_slope",
                                           "with log GDP, urban share, road deaths", "gemma")),
          ("  points of u per 10 points of s, Qwen", "p", ("countries", "composition_pp_linear",
                                                           "logit s only (all countries)", "qwen")),
          ("  Gemma", "p", ("countries", "composition_pp_linear", "logit s only (all countries)", "gemma")),
          ("Countries: logit u on x", "d", ("planned", "composition", "country", "5 km, primary", "qwen")),
          ("Localities: logit u on x, within country", "d", ("planned", "composition", "locality", "5 km, primary",
                                                             "qwen")),
          ("Localities: audit on map, Qwen", "d", ("planned", "audit", "locality", "5 km, primary", "qwen")),
          ("  Gemma", "d", ("planned", "audit", "locality", "5 km, primary", "gemma")))


def estimates(folder: Path) -> list[dict]:
    import pandas as pd
    from box_file_whatif import load_segments
    p = pd.read_csv(folder / "4A/primary_models.csv")
    d = pd.read_csv(folder / "4B/D_models.csv")
    segs = load_segments(sorted((folder / "inputs/summaries").glob("summary_*.json")))
    rows = [{"estimate": "segments", "value": len(segs)}, {"estimate": "hours", "value": round(segs.hours.sum(), 2)},
            {"estimate": "unmarked", "value": int(segs.jaywalking.sum())},
            {"estimate": "at a marking", "value": int(segs.compliant.sum())}]
    for name, source, key in ROBUST:
        if source == "p":
            part, analysis, spec, audit = key
            r = p[(p.part == part) & (p.analysis == analysis) & (p.specification == spec) & (p.audit_model == audit)
                  & (p.unit == "country")].iloc[0]
            rows.append({"estimate": name, "n": int(r.n), "value": r.estimate, "low": r.low, "high": r.high})
        else:
            kind, outcome, unit, spec, audit = key
            r = d[(d.kind == kind) & (d.outcome == outcome) & (d.unit == unit) & (d.spec == spec)
                  & (d.audit == audit)].iloc[0]
            rows.append({"estimate": name, "n": int(r.n), "value": r.slope, "low": r.low, "high": r.high})
    return rows


def table(args) -> None:
    sources = {"as counted": args.boxlead / "whatif/full", "without |lead| >= 3": args.boxlead / "whatif/without_ge3",
               "corrected": args.output_dir / "whatif/corrected",
               "corrected, Portugal's 3 kept": args.output_dir / "whatif/corrected_portugal_old"}
    cols = {name: estimates(f) for name, f in sources.items()}
    rows = []
    for i, base in enumerate(cols["as counted"]):
        r = {"estimate": base["estimate"]}
        for name, col in cols.items():
            c = col[i]
            r[name] = cell(c)
        rows.append(r)
    write(args.output_dir / "estimates_compare.csv", rows)
    write(args.output_dir / "robust_column.csv", [{"estimate": c["estimate"], "corrected": cell(c),
                                                   "value": c["value"], "low": c.get("low", ""),
                                                   "high": c.get("high", ""), "n": c.get("n", "")}
                                                  for c in cols["corrected"]])
    for r in rows:
        print(" | ".join(str(v) for v in r.values()))


def cell(c: dict) -> str:
    if "low" not in c:
        return str(c["value"])
    return f"{c['value']:.4g} ({c['low']:.3g} to {c['high']:.3g}); n {c['n']}"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--parts", nargs="+", default=["collect", "compare", "variants", "table"])
    p.add_argument("--output-dir", type=Path, default=R21 / "estimates")
    p.add_argument("--stage2", type=Path, default=R21 / "stage2_full")
    p.add_argument("--keys", type=Path, default=R21 / "stage2_keys_final.txt")
    p.add_argument("--align", type=Path, default=R21 / "align_full/align_segments.csv")
    p.add_argument("--segments", type=Path, default=RES / "box_lead_v2/all_segments.csv")
    p.add_argument("--boxlead", type=Path, default=RES / "box_lead_v2")
    p.add_argument("--stats", type=Path, default=ROOT / "paper_data/stats")
    p.add_argument("--windows", type=Path, default=ROOT / "results/audit_windows.csv")
    p.add_argument("--not-judged", type=Path, default=R21 / "estimates/not_judged_again.csv",
                   help="candidates of corrected segments that stage 2 could not judge again, with the reason")
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for part in args.parts:
        {"collect": collect, "compare": compare, "variants": variants, "table": table}[part](args)


if __name__ == "__main__":
    main()
