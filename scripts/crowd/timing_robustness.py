"""Robustness of the main estimators to the timing correction, from the final data: one table.

Four columns, each the estimator chain of scripts/crowd/final_data.py (part estimates: country tables, locality
counts, map models, primary analysis) on the counted run as written, read through scripts/crowd/exclusions.py:
  as counted                       the rules of the final data off;
  timing faults left out           the rules of the final data, except that every analysed segment with either timing
                                   fault is left out whole instead of corrected: (a) the counted cut-part segments
                                   whose box rows were offset from the video by 3 frames or more (configs/
                                   timing_affected_segments.csv) and (b) every counted segment of a video whose
                                   stored frame rate is not a standard one (--nonstandard, made by
                                   scripts/crowd/frame_pairing_check.py, part list); corrected labels of these
                                   segments are not used (corrections of other segments, if any, stay);
  final                            the rules of the final data;
  with the 52 withdrawn segments   as counted, with the segments of configs/excluded_segments.csv loaded back
                                   (their detection files were withdrawn from the CROWD data set on 2026-12-08;
                                   the estimates were made before), with the audit windows drawn on them
                                   (exclusions.py reads an empty list through CROWD_EXCLUDED_LIST).
Rows: the 16 estimators of scripts/crowd/retime_estimates.py (totals, pooled preference, country slopes with and
without controls, points per 10 points, map slopes, within-country slope, audit on map), as "estimate (low to
high); n".

    uv run --no-project -p 3.12 --with 'pandas>=3' --with statsmodels --with scipy --with plotly --with kaleido \\
        --with numpyro --with jax --with matplotlib python scripts/crowd/timing_robustness.py \\
        --output-dir OUT [--rules RULES] [--segment-fps FILE] [--nonstandard FILE]

Part "composition" (also run before "run") writes composition.json: segments and hours of each set and of their
union among the analysed segments of the final data, and the corrected-label rows that remain.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

import exclusions  # noqa: E402

COLUMNS = ("as counted", "timing faults left out", "final", "with the 52 withdrawn segments")
EXCLUDED_ENV = "CROWD_EXCLUDED_LIST"
FAULT_A = "cut part whose box rows are offset from the video by 3 frames or more"
FAULT_B = "video whose stored frame rate is not a standard one"


DEFAULT_LIST = ROOT / "configs" / "excluded_segments.csv"


def empty_list(out: Path) -> Path:
    """A list of excluded segments with no row (the withdrawn segments are loaded back)."""
    out.mkdir(parents=True, exist_ok=True)
    with DEFAULT_LIST.open(encoding="utf-8", newline="") as h:
        header = h.readline()
    (out / "excluded_segments_none.csv").write_text(header, encoding="utf-8")
    return out / "excluded_segments_none.csv"


def fault_sets(affected: Path, nonstandard: Path) -> dict[str, set]:
    """{"a": keys of fault (a), "b": keys of fault (b)}; (b) every listed segment, by its video."""
    a = {r["video_key"] for r in csv.DictReader(affected.open(encoding="utf-8"))}
    b = {r["video_key"] for r in csv.DictReader(nonstandard.open(encoding="utf-8"))}
    return {"a": a, "b": b}


def expand_by_video(keys: set, counted: set) -> set:
    """Every counted segment of a video that has a segment in keys."""
    videos = {exclusions.video_of(k)[0] for k in keys}
    return {k for k in counted if exclusions.video_of(k)[0] in videos}


def variant_rules(final: Path, left: dict[str, str], out: Path) -> Path:
    """A rules file: the final rules, with the segments of left ({video_key: reason}) left out and their corrected
    labels not used."""
    rules = json.loads(final.read_text(encoding="utf-8"))
    paths = exclusions.read_rules(final)
    out.mkdir(parents=True, exist_ok=True)
    with paths["corrected_labels"].open(encoding="utf-8") as h:
        reader = csv.DictReader(h)
        kept = [r for r in reader if r["video_key"] not in left]
        fields = reader.fieldnames
    with (out / "corrected_labels.csv").open("w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=fields)
        w.writeheader()
        w.writerows(kept)
    rows = list(csv.DictReader(paths["left_out_timing"].open(encoding="utf-8")))
    have = {r["video_key"] for r in rows}
    rows += [{"video_key": k, "reason": left[k], "date": ""} for k in sorted(left) if k not in have]
    with (out / "left_out_timing.csv").open("w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=["video_key", "reason", "date"])
        w.writeheader()
        w.writerows({k: r[k] for k in ("video_key", "reason", "date")} for r in rows)
    rules.update({"in_force": True, "corrected_labels": str(out / "corrected_labels.csv"),
                  "left_out_timing": str(out / "left_out_timing.csv"),
                  "_about": "made by scripts/crowd/timing_robustness.py from " + str(final)})
    for k, v in rules.items():  # absolute paths, so that the file works from any folder
        if isinstance(v, str) and not k.startswith("_") and k not in ("corrected_labels", "left_out_timing"):
            rules[k] = str(paths[k])
    path = out / "rules.json"
    path.write_text(json.dumps(rules, indent=1) + "\n", encoding="utf-8")
    return path


def composition(final: Path, sets: dict[str, set], left: dict[str, str]) -> dict:
    """Segments and hours of the two sets among the analysed segments of the final data."""
    os.environ[exclusions.ENV] = str(final)
    exclusions._STATE = None
    segs = exclusions.state()["segments"]
    hours = {k: float(s["hours"]) for k, s in segs.items()}
    total = sum(hours.values())
    a, b = sets["a"] & set(hours), sets["b"] & set(hours)
    out = {"analysed segments (final)": len(hours), "analysed hours (final)": round(total, 2)}
    for name, keys in (("a", a), ("b", b), ("a and b", a & b), ("a or b", a | b)):
        h = sum(hours[k] for k in keys)
        out[name] = {"segments": len(keys), "hours": round(h, 2), "share of hours %": round(100 * h / total, 2)}
    out["listed but not analysed"] = {"a": len(sets["a"] - set(hours)), "b": len(sets["b"] - set(hours))}
    paths = exclusions.read_rules(final)
    rows = list(csv.DictReader(paths["corrected_labels"].open(encoding="utf-8")))
    rest = [r for r in rows if r["video_key"] not in left]
    out["corrected-label rows"] = {"all": len(rows), "segments": len({r["video_key"] for r in rows}),
                                   "remaining in the variant": len(rest),
                                   "remaining segments": sorted({r["video_key"] for r in rest})}
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--rules", type=Path, help="the final rules (default: the file in force, else the config)")
    p.add_argument("--affected", type=Path, default=ROOT / "configs/timing_affected_segments.csv")
    p.add_argument("--nonstandard", type=Path, default=ROOT / "work/frame_timing/class_c_segments.csv",
                   help="segments (video_key) of videos whose stored frame rate is not a standard one")
    p.add_argument("--segment-fps", type=Path, default=ROOT / "work/countries/segment_fps.csv")
    p.add_argument("--parts", nargs="+", default=["composition", "run", "table"],
                   choices=["composition", "run", "table"])
    args = p.parse_args()
    out = args.output_dir.resolve()
    final = (args.rules or exclusions.rules_file() or exclusions.RULES).resolve()
    sets = fault_sets(args.affected, args.nonstandard)
    counted = set()
    for path in sorted(Path(exclusions.read_rules(final)["summaries"]).glob("summary_*.json")):
        counted |= {s["video_key"] for s in exclusions._raw_summary(path)["segments"]}
    sets["b"] = expand_by_video(sets["b"], counted) | (sets["b"] & counted)
    left = {k: FAULT_B for k in sets["b"]}
    left.update({k: FAULT_A for k in sets["a"]})
    envs = {"as counted": "off",
            "timing faults left out": str(variant_rules(final, left, out / "without_timing_faults")),
            "final": str(final), "with the 52 withdrawn segments": "off"}
    lists = {c: "" for c in COLUMNS}
    lists["with the 52 withdrawn segments"] = str(empty_list(out / "with_withdrawn"))
    if "composition" in args.parts:
        comp = composition(final, sets, left)
        (out / "composition.json").write_text(json.dumps(comp, indent=1) + "\n", encoding="utf-8")
        print(json.dumps({k: v for k, v in comp.items() if k != "corrected-label rows"}, indent=1), flush=True)
        print("corrected-label rows:", {k: v for k, v in comp["corrected-label rows"].items()}, flush=True)
    folders = {c: out / c.replace(" ", "_") for c in COLUMNS}
    if "run" in args.parts:
        for c in COLUMNS:
            env = dict(os.environ, **{exclusions.ENV: envs[c], EXCLUDED_ENV: lists[c]})
            cmd = [sys.executable, str(HERE / "final_data.py"), "--output-dir", str(folders[c]), "--parts",
                   "estimates", "--segment-fps", str(args.segment_fps)]
            print(c, ":", " ".join(cmd), flush=True)
            subprocess.run(cmd, env=env, check=True)
    if "table" in args.parts:
        from retime_estimates import cell, estimates
        cols = {}
        for c in COLUMNS:
            os.environ[exclusions.ENV] = envs[c]
            exclusions.LIST = Path(lists[c]) if lists[c] else DEFAULT_LIST
            exclusions._STATE, exclusions._KEYS = None, None
            cols[c] = estimates(folders[c] / "estimates")
        with (out / "timing_robustness.csv").open("w", newline="", encoding="utf-8") as h:
            w = csv.writer(h)
            w.writerow(["estimate", *COLUMNS])
            for i, r in enumerate(cols["final"]):
                w.writerow([r["estimate"], *(cell(cols[c][i]) for c in COLUMNS)])
        print((out / "timing_robustness.csv").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
