"""Every result of the paper made again from the counted run, in order, into one output root (nothing replaced).

The final run is: copy the data set's speed-scan files and turn them into the stretches file of the rules, set the
flag "in_force" of configs/final_rules.json (or pass --rules), run this driver. The rules of the final data are
applied on load by scripts/crowd/exclusions.py in every script started here (the driver sets CROWD_FINAL_RULES for
them); the counted run as written (run summaries, audit windows, per-person table) is never changed.

Steps (each a script of scripts/crowd with its own command; a failed step is recorded and the driver goes on):
  rules         final_data.py build and coverage: step table, changes, the loaders' check, where frame, stage 3
  docs          country tables, audit analysis, audit agreement, audit within segments, streets or culture,
                pedestrian deaths, movement bounds, and their figures (the README's tables and figures)
  release       the data package (make_release.py), from the docs tables made above
  countries     country and city tables of the audit models (channelling A and G0), street robustness,
                measurement checks
  localities    locality models (locality_multilevel), sampling coverage, secondary tests
  facility      facility types
  map           map models (osm_provision_models)
  primary       primary analysis (all parts) and its follow-up; the paper's figures 1 to 5
  spacing       crossing spacing, city map slopes, map label error
  where         where unmarked crossings happen (sample analysis, correction, supplement figures), under the rules'
                sample
  robustness    the main estimators as counted, with the timing-affected segments left out, and final
Not made here (listed in not_made.csv): the institutions models (fixed input paths), the per-country crossing bar
charts of the README, README numbers, the second audit model's audit models.

--inputs is a JSON file with the inputs that are not counted data (audit answers, OpenStreetMap measures, country
measures, the where sample and its answers, JAAD label errors, trust, WHO deaths, country controls).

    uv run --no-project -p 3.12 --with 'pandas>=3' --with statsmodels --with scipy --with plotly --with kaleido \\
        --with numpyro --with jax --with matplotlib \\
        python scripts/crowd/redo_all.py --output-root OUT --inputs INPUTS.json [--rules RULES] [--steps ...]
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STEPS = ("rules", "docs", "release", "countries", "localities", "facility", "map", "primary", "spacing", "where",
         "robustness")


def plan(o: Path, i: dict, rules: Path) -> list[tuple[str, str, list]]:
    """[(step, name, argv)] in order; o the output root, i the inputs."""
    S = [str(p) for p in sorted(Path(i["summaries"]).glob("summary_*.json"))]
    W, P, Q, G = i["windows"], i["pickle"], i["qwen"], i["gemma"]
    d, rel, c, loc = o / "docs", o / "release", o / "countries", o / "localities"
    m, pr, sp, wh = o / "map", o / "primary", o / "spacing", o / "where"
    cty, lq = str(c / "A1_countries_{audit}.csv"), str(loc / "J_localities_primary_{audit}.csv")
    img = d / "images"
    # unrounded values of the tables the manuscript reads (full_precision/ is not copied into docs/)
    fd, fw = o / "full_precision" / "docs", o / "full_precision" / "where" / "analysis_all"
    return [
        ("rules", "final_data", ["final_data.py", "--output-dir", o / "final_data", "--rules", rules,
                                 "--parts", "build", "coverage",
                                 *(["--where-frame", i["where_frame"]] if "where_frame" in i else []),
                                 "--where-sample", i["where_sample"]]),
        ("docs", "country_tables", ["country_tables.py", *S, "--output-dir", d, "--full-precision-dir", fd]),
        ("docs", "audit_analysis", ["audit_analysis.py", W, Q, *S, "--controls", i["controls"], "--output-dir", d]),
        ("docs", "audit_agreement", ["audit_agreement.py", W, Q, G, "--output-dir", d, "--full-precision-dir", fd]),
        ("docs", "audit_within", ["audit_within.py", W, Q, P, "--output", d / "audit_within.json"]),
        ("docs", "streets_or_culture", ["streets_or_culture.py", "--countries", d / "audit_by_country.csv",
                                        "--trust", i["trust"], "--summaries", *S, "--output",
                                        d / "streets_or_culture.json", "--residuals",
                                        d / "streets_or_culture_countries.csv"]),
        ("docs", "pedestrian_deaths", ["pedestrian_deaths.py", "--countries", d / "audit_by_country.csv",
                                       "--who", i["who"], "--summaries", *S,
                                       "--output", d / "pedestrian_deaths.json", "--full-precision-dir", fd]),
        ("docs", "movement_bounds", ["movement_bounds.py", *S, "--output", d / "movement_bounds.csv",
                                     "--full-precision-dir", fd]),
        ("docs", "plot_audit", ["plot_audit.py", d, "--output-dir", img]),
        ("docs", "plot_country_analysis", ["plot_country_analysis.py", d / "jaywalking_rates.csv",
                                           d / "crossing_movement.csv", "--output-dir", img, "--html"]),
        ("docs", "plot_crossing_scatter", ["plot_crossing_scatter.py", "--table", d / "crossings_by_country.csv",
                                           "--output", img / "crossings_scatter.png", "--html"]),
        ("docs", "plot_crossing_scatter_per_hour", ["plot_crossing_scatter.py", "--table",
                                                    d / "crossings_by_country.csv", "--per-hour", "--output",
                                                    img / "crossings_scatter_per_hour.png", "--html"]),
        ("docs", "plot_infrastructure_scatter", ["plot_infrastructure_scatter.py", d / "infrastructure_by_country.csv",
                                                 "--output", img / "infrastructure_scatter.png", "--html"]),
        ("docs", "plot_infrastructure_scatter_zoom", ["plot_infrastructure_scatter.py",
                                                      d / "infrastructure_by_country.csv", "--exclude", "Bangladesh",
                                                      "--output", img / "infrastructure_scatter_zoom.png", "--html"]),
        ("docs", "plot_infrastructure_trust", ["plot_infrastructure_trust.py", d / "infrastructure_by_country.csv",
                                               i["trust"], "--exclude", "Gambia", "Syria", "Bangladesh",
                                               "--output-dir", img]),
        ("docs", "plot_streets_culture", ["plot_streets_culture.py", "--report", d / "streets_or_culture.json",
                                          "--countries", d / "streets_or_culture_countries.csv", "--output-dir", img]),
        ("release", "make_release", ["make_release.py", P, *S, "--output", rel, "--windows", W, "--qwen", Q,
                                     "--gemma", G, "--docs", d]),
        ("countries", "channelling", ["channelling.py", "--parts", "A", "G0", "--windows", W, "--summaries", *S,
                                      "--pickle", P, "--release", rel, "--output-dir", c]),
        ("countries", "street_robustness", ["street_robustness.py", "--windows", W, "--summaries", *S,
                                            "--output-dir", c]),
        ("countries", "measurement_checks", ["measurement_checks.py", "--windows", W, "--summaries", *S,
                                             "--pickle", P, "--release", rel, "--output-dir", c,
                                             "--full-precision-dir", o / "full_precision" / "countries"]),
        ("localities", "locality_multilevel", ["locality_multilevel.py", "--windows", W, "--summaries", *S,
                                               "--output-dir", loc]),
        ("localities", "sampling_coverage", ["sampling_coverage.py", "--windows", W, "--summaries", *S,
                                             "--output-dir", loc]),
        ("localities", "secondary_tests", ["secondary_tests.py", "--windows", W, "--summaries", *S, "--release", rel,
                                           "--fps", c / "segment_fps.csv", "--output-dir", loc]),
        ("facility", "facility_types", ["facility_types.py", "--windows", W, "--summaries", *S, "--pickle", P,
                                        "--release", rel, "--fps-cache", c / "segment_fps.csv",
                                        "--output-dir", o / "facility_types"]),
        ("map", "osm_provision_models", ["osm_provision_models.py", "--output-dir", m, "--osm", i["osm"],
                                         "--countries", cty, "--localities", lq]),
        ("primary", "primary_analysis", ["primary_analysis.py", "--parts", "preference", "countries", "localities",
                                         "label_error", "latent", "norms", "robustness", "table",
                                         "--output-dir", pr, "--countries", cty,
                                         "--cities", str(c / "A5_cities_{audit}.csv"), "--localities", lq,
                                         "--measures", i["measures"], "--windows", W, "--summaries", *S]),
        ("primary", "primary_followup", ["primary_followup.py", "--output-dir", pr / "followup", "--countries", cty,
                                         "--localities", lq, "--measures", i["measures"], "--windows", W,
                                         "--summaries", *S]),
        ("primary", "primary_figures", ["primary_figures.py", "--output-dir", pr, "--countries", cty,
                                        "--localities", lq]),
        ("primary", "primary_followup_figures", ["primary_followup_figures.py", "--output-dir", pr,
                                                 "--countries", cty, "--jaad", i["jaad"]]),
        ("spacing", "crossing_spacing", ["crossing_spacing.py", "--output-dir", sp, "--osm", i["osm"],
                                         "--localities", loc / "J_localities_primary_qwen.csv",
                                         "--country-table", str(m / "D_countries_{audit}.csv"),
                                         "--measures", i["measures"]]),
        ("spacing", "city_map_slopes", ["city_map_slopes.py", "--output-dir", o / "city_map", "--osm", i["osm"],
                                        "--localities", loc / "J_localities_primary_qwen.csv",
                                        "--country-table", str(m / "D_countries_{audit}.csv"),
                                        "--measures", i["measures"]]),
        ("spacing", "map_label_error", ["map_label_error.py", "--output-dir", o / "city_map", "--osm", i["osm"],
                                        "--localities", loc / "J_localities_primary_qwen.csv",
                                        "--country-table", str(m / "D_countries_{audit}.csv")]),
        ("where", "where_analysis", ["where_analysis.py", "--answers", i["where_answers"], "--items",
                                     i["where_items"], "--sample", i["where_sample"], "--countries",
                                     c / "A1_countries_qwen.csv", "--countries-second", c / "A1_countries_gemma.csv",
                                     "--jaad", i["where_jaad"], "--output-dir", wh / "analysis_all",
                                     "--full-precision-dir", fw]),
        ("where", "where_second_coder_shares", ["where_second_coder_shares.py", "--answers", i["where_answers"],
                                                "--items", i["where_items"], "--sample", i["where_sample"],
                                                "--countries", c / "A1_countries_qwen.csv",
                                                "--output-dir", wh / "analysis_all", "--full-precision-dir", fw]),
        ("where", "where_frame_bound", ["where_frame_bound.py", "--answers", i["where_answers"], "--items",
                                        i["where_items"], "--sample", i["where_sample"], "--frame",
                                        o / "final_data" / "where_frame_by_country.csv",
                                        "--output-dir", wh / "analysis_all", "--full-precision-dir", fw]),
        ("where", "where_correction", ["where_correction.py", "--answers", i["where_answers"], "--items",
                                       i["where_items"], "--sample", i["where_sample"], "--countries", cty,
                                       "--output-dir", wh / "correction"]),
        ("where", "where_supplement_figures", ["where_supplement_figures.py", "--output-dir", wh / "figures",
                                               "--where", wh, "--osm", i["osm"], "--localities",
                                               loc / "J_localities_primary_qwen.csv", "--measures", i["measures"],
                                               "--spacing", sp]),
        ("robustness", "timing_robustness", ["timing_robustness.py", "--output-dir", o / "timing_robustness",
                                             "--rules", rules, "--segment-fps", c / "segment_fps.csv"]),
    ]


NOT_MADE = [
    ("institutions models", "reads docs/jaywalking_rates.csv and docs/streets_or_culture_countries.csv from fixed "
     "paths"),
    ("plot_country_crossings (per-country bar charts of the README)", "one command per country group, from run "
     "folders"),
    ("README numbers", "by hand from the regenerated docs tables"),
    ("docs/audit_models_gemma.json", "audit_analysis.py on docs/audit_windows_both.csv with the second model's "
     "answers, into its own folder; its audit_models.json is the file"),
]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--rules", type=Path, help="rules file to put in force (default: the flag of the config)")
    p.add_argument("--steps", nargs="+", default=list(STEPS), choices=STEPS)
    p.add_argument("--first", type=int, default=0, help="stop after this many commands (0: all)")
    p.add_argument("--only", nargs="+", help="run only these commands (by name), keeping their numbers")
    args = p.parse_args()
    o = args.output_root.resolve()
    (o / "logs").mkdir(parents=True, exist_ok=True)
    i = {}
    for k, v in json.loads(args.inputs.read_text(encoding="utf-8")).items():
        if not k.startswith("_"):
            path = Path(v).expanduser()
            i[k] = str(path if path.is_absolute() else ROOT / path)
    env = dict(os.environ)
    rules = args.rules.resolve() if args.rules else (ROOT / "configs" / "final_rules.json")
    if args.rules:
        env["CROWD_FINAL_RULES"] = str(rules)
    env.setdefault("CROWD_FINAL_RULES_CACHE", str(o / "cache"))
    tag = f"_{time.strftime('%Y%m%d_%H%M')}" if args.only else ""  # a rerun keeps the first run's status and logs
    status_path = o / f"driver_status{tag}.csv"
    (o / f"logs{tag}").mkdir(parents=True, exist_ok=True)
    rows = []
    for n, (step, name, argv) in enumerate([s for s in plan(o, i, rules) if s[0] in args.steps], 1):
        if args.first and n > args.first:
            break
        if args.only and name not in args.only:
            continue
        cmd = [sys.executable, str(HERE / argv[0]), *map(str, argv[1:])]
        for flag, value in zip(argv, argv[1:]):  # the scripts do not all make their output folder
            if flag == "--output-dir":
                Path(value).mkdir(parents=True, exist_ok=True)
            elif flag == "--output":
                Path(value).parent.mkdir(parents=True, exist_ok=True)
        log = o / f"logs{tag}" / f"{n:02d}_{name}.log"
        t0 = time.time()
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        with log.open("w", encoding="utf-8") as h:
            h.write(" ".join(cmd) + "\n\n")
            h.flush()
            code = subprocess.run(cmd, cwd=ROOT, env=env, stdout=h, stderr=subprocess.STDOUT).returncode
        rows.append({"n": n, "step": step, "name": name, "started": stamp, "exit": code,
                     "seconds": round(time.time() - t0, 1), "log": str(log.relative_to(o))})
        print(f"{stamp} {n:02d} {step}/{name}: exit {code}, {rows[-1]['seconds']} s", flush=True)
        with status_path.open("w", newline="", encoding="utf-8") as h:
            w = csv.DictWriter(h, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    with (o / "not_made.csv").open("w", newline="", encoding="utf-8") as h:
        w = csv.writer(h)
        w.writerow(["result", "why not made here"])
        w.writerows(NOT_MADE)
    failed = [r["name"] for r in rows if r["exit"]]
    print(f"done: {len(rows)} commands, {len(failed)} failed: {failed}", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
