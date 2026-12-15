"""What-if: the headline numbers without the analysed segments whose CROWD box file was deleted on lin4080.

The segments are those of `box_file_changes.py`'s `deleted_segments.csv` (exact matches of a deleted box file to a
counted segment). Reduced inputs are made by removing exactly those records from the `segments` lists of the run
summaries (every other field of the summaries is copied unchanged), and, in variant `minus_segments_and_windows`,
also the street-audit windows drawn on those segments. The existing scripts are then run unchanged on the full and
on the reduced inputs, into separate folders, so old and new are computed by the same code:

    channelling.py --parts A        country and city tables (counts, s, u, psi) for both audit models
    locality table                  as locality_multilevel.build (count columns only; no MCMC)
    osm_provision_models.py         slopes on the map measure (planned, added and sensitivity specifications)
    primary_analysis.py preference  pooled preference odds ratio (countries and localities)

Run (repo root; deterministic, no resampling in the parts used):

    uv run --no-project -p 3.12 --with 'pandas>=3' --with statsmodels --with scipy --with plotly --with kaleido \
        --with numpyro --with jax --with matplotlib \
        python scripts/crowd/box_file_whatif.py --output-dir work/bbox_change/whatif
"""

import argparse
import csv
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from channelling import load_segments, load_windows  # noqa: E402
from locality_multilevel import build  # noqa: E402

RES = Path("work")
AUDITS = ("qwen", "gemma")
VARIANTS = ("full", "minus_segments", "minus_segments_and_windows")


def run(cmd):
    print(" ".join(map(str, cmd)), flush=True)
    subprocess.run([sys.executable, *map(str, cmd)], check=True)


def make_inputs(out: Path, drop: set, windows: Path, stats: Path) -> dict:
    inputs = {}
    for variant in VARIANTS:
        folder = out / variant / "inputs"
        (folder / "summaries").mkdir(parents=True, exist_ok=True)
        removed = 0
        for path in sorted(stats.glob("summary_*.json")):
            payload = json.loads(path.read_text(encoding="utf-8"))
            if variant != "full":
                before = len(payload["segments"])
                payload["segments"] = [s for s in payload["segments"] if s["video_key"] not in drop]
                removed += before - len(payload["segments"])
            (folder / "summaries" / path.name).write_text(json.dumps(payload), encoding="utf-8")
        w = pd.read_csv(windows)
        if variant == "minus_segments_and_windows":
            w = w[~w.video_key.isin(drop)]
        w.to_csv(folder / "audit_windows.csv", index=False)
        inputs[variant] = {"summaries": sorted((folder / "summaries").glob("summary_*.json")),
                           "windows": folder / "audit_windows.csv", "summary_records_removed": removed,
                           "windows_kept": len(w)}
    return inputs


def locality_tables(inp: dict, folder: Path) -> None:
    segments = load_segments(inp["summaries"])
    for audit in AUDITS:
        d = build(segments, load_windows(inp["windows"], audit), "none")
        d["loc"].to_csv(folder / f"J_localities_counts_{audit}.csv", index=False)


def headline(folder: Path) -> list:
    rows = []
    segs = load_segments(sorted((folder / "inputs" / "summaries").glob("summary_*.json")))
    u, m = int(segs.jaywalking.sum()), int(segs.compliant.sum())
    rows += [{"quantity": "counted segments", "estimate": len(segs)},
             {"quantity": "hours", "estimate": round(float(segs.hours.sum()), 2)},
             {"quantity": "unmarked crossings", "estimate": u}, {"quantity": "at a marking", "estimate": m},
             {"quantity": "uncertain", "estimate": int(segs.uncertain.sum())},
             {"quantity": "pooled unmarked share U/(U+M)", "estimate": round(u / (u + m), 5)},
             {"quantity": "countries", "estimate": int(segs.country.nunique())},
             {"quantity": "localities with footage", "estimate": int(segs.groupby(["country", "locality"]).ngroups)}]
    for audit in AUDITS:
        w = pd.read_csv(folder / "1A" / f"A1_countries_{audit}.csv")
        rows.append({"quantity": f"audit windows answered ({audit})", "estimate": int(w.windows.sum())})
    d = pd.read_csv(folder / "4B" / "D_models.csv")
    for r in d.itertuples():
        rows.append({"quantity": f"map slope | {r.kind} | {r.outcome} | {r.audit} | {r.unit} | {r.spec}",
                     "n": r.n, "countries": r.countries, "estimate": r.slope, "low": r.low, "high": r.high, "p": r.p})
    p = pd.read_csv(folder / "4A" / "primary_models.csv") if (folder / "4A" / "primary_models.csv").is_file() else None
    if p is None:
        j = json.loads((folder / "4A" / "parts" / "preference.json").read_text())
        p = pd.DataFrame(j["rows"])
    for r in p.itertuples():
        rows.append({"quantity": f"preference psi | {r.audit_model} | {r.unit} | {r.specification}", "n": r.n,
                     "estimate": r.estimate, "low": r.low, "high": r.high, "p": r.p})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--deleted", type=Path, default=RES / "bbox_change/deleted_segments.csv")
    parser.add_argument("--stats", type=Path, default=Path("paper_data/stats"))
    parser.add_argument("--windows", type=Path, default=Path("results/audit_windows.csv"))
    args = parser.parse_args()
    out = args.output_dir
    with args.deleted.open(encoding="utf-8", newline="") as handle:
        drop = {r["video_key"] for r in csv.DictReader(handle)}
    inputs = make_inputs(out, drop, args.windows, args.stats)
    here = Path(__file__).resolve().parent
    for variant, inp in inputs.items():
        v = out / variant
        (v / "1A").mkdir(parents=True, exist_ok=True)
        shutil.copy(RES / "countries/segment_fps.csv", v / "1A/segment_fps.csv")  # fps cache, not the pickle
        run([here / "channelling.py", "--parts", "A", "--windows", inp["windows"], "--output-dir", v / "1A",
             "--summaries", *inp["summaries"]])
        (v / "2C").mkdir(parents=True, exist_ok=True)
        locality_tables(inp, v / "2C")
        (v / "4B").mkdir(parents=True, exist_ok=True)
        run([here / "osm_provision_models.py", "--output-dir", v / "4B",
             "--osm", RES / "map/D_osm_locality_measures.csv",
             "--countries", str(v / "1A/A1_countries_{audit}.csv"),
             "--localities", str(v / "2C/J_localities_counts_{audit}.csv")])
        run([here / "primary_analysis.py", "--parts", "preference", "--output-dir", v / "4A",
             "--countries", str(v / "1A/A1_countries_{audit}.csv"), "--cities", str(v / "1A/A5_cities_{audit}.csv"),
             "--localities", str(v / "2C/J_localities_counts_{audit}.csv")])
    tables = {variant: headline(out / variant) for variant in VARIANTS}
    rows = []
    for i, base in enumerate(tables["full"]):
        r = {"quantity": base["quantity"]}
        for variant in VARIANTS:
            t = tables[variant][i]
            assert t["quantity"] == base["quantity"], (t["quantity"], base["quantity"])
            for k in ("n", "countries", "estimate", "low", "high", "p"):
                if k in t:
                    r[f"{variant}_{k}"] = t[k]
        rows.append(r)
    pd.DataFrame(rows).to_csv(out / "whatif_headline.csv", index=False)
    meta = {"dropped_segments": len(drop),
            "inputs": {k: {"summary_records_removed": v["summary_records_removed"], "windows_kept": v["windows_kept"]}
                       for k, v in inputs.items()},
            "written": time.strftime("%Y-%m-%d %H:%M:%S %Z")}
    (out / "whatif_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
