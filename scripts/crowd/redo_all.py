"""Every figure, table and value made from the counted run, in order, into one folder.

Nothing is replaced. Run it without arguments from a checkout that has the inputs of configs/analysis_inputs.json.

The output folder gets the results, one log per command (logs/) and run.log: the commands, then every figure, table
and value under a descriptive name (also in reported_values.txt and .csv). A value that a
normal run cannot make again is marked there with the stored result it was read from.

The final run is: copy the data set's speed-scan files and turn them into the stretches file of the rules, set the
flag "in_force" of configs/final_rules.json (or pass --rules), run this driver. The rules of the final data are
applied on load by scripts/crowd/exclusions.py in every script started here (the driver sets CROWD_FINAL_RULES for
them); the counted run as written (run summaries, audit windows, per-person table) is never changed.

Steps (each a script of scripts/crowd with its own command; a failed step is recorded and the driver goes on):
  rules         final_data.py build and coverage: step table, changes, the loaders' check, where frame, stage 3
  docs          country tables, audit analysis, audit agreement, audit within segments, streets or culture,
                pedestrian deaths, movement bounds, counts of the run, the infrastructure and trust statistics, the
                audit models of the second audit model (and of the first on the same windows), the outcomes of the
                timing correction, and their figures (the README's tables and figures)
  release       the data package (make_release.py), from the docs tables made above
  countries     country and city tables of the audit models (channelling A and G0), street robustness,
                measurement checks
  localities    locality models (locality_multilevel), sampling coverage, secondary tests
  facility      facility types
  map           map models (osm_provision_models)
  primary       primary analysis (all parts) and its follow-up; the correction for unequal recall of unmarked
                and marked crossings; log psi against crossing spacing and norm measures; their figures
  spacing       crossing spacing, where along the spacing the unmarked share rises most steeply, the map slope with
                urbanity and completeness controls, city map slopes, the map against the street audit on the filmed
                localities (and the city map slope where they agree),
                map label error, label-error forms E and F (primary and map-based estimates)
  where         where unmarked crossings happen (sample analysis, correction, figures), under the rules'
                sample, and that sample against the data it was drawn from
  hand_check    the hand check of the review form scored against the labels and both audit models, for the reviewers
                and reference rule of the inputs (scripts/review/hand_check.py; majority or adjudicated), and the
                label-error forms at the error rates it measured
                (with the locality multilevel model under the audit's misclassification, per audit model)
  robustness    the main estimators as counted, with the timing-affected segments left out, and final; the main
                estimates with crossings and windows filmed while the camera car stood still left out or weighted
                down (states from the stored camera-state tables), and with one shared facility definition in u and s
  values        prints every figure, table and value (reported_values.py)
Not made here (listed in not_made.csv): the institutions models (fixed input paths; not among the reported results).

--inputs is a JSON file with the inputs that are not counted data (audit answers, OpenStreetMap measures, country
measures, the where sample and its answers, JAAD label errors, trust, WHO deaths, country controls) and the stored
results; what it leaves out is taken from configs/analysis_inputs.json.

    uv run --no-project -p 3.12 --with 'pandas>=3' --with statsmodels --with scipy --with plotly --with kaleido \\
        --with numpyro --with jax --with matplotlib \\
        python scripts/crowd/redo_all.py [--output-root OUT] [--inputs INPUTS.json] [--rules RULES] [--steps ...]
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STEPS = ("rules", "docs", "release", "countries", "localities", "facility", "map", "primary", "spacing", "where",
         "hand_check", "robustness", "values")
INPUTS = ROOT / "configs" / "analysis_inputs.json"
# the countries of each bar chart of the README
BAR_CHARTS = {
    "six_countries": ["China", "Japan", "Bangladesh", "France", "Sweden", "Denmark"],
    "korea_vietnam": ["South Korea", "Vietnam"],
    "india": ["India"],
    "seven_countries": ["Brazil", "Indonesia", "Poland", "South Africa", "Thailand", "Türkiye", "United States"],
    "new_countries_1": ["Algeria", "Argentina", "Australia", "Austria", "Azerbaijan", "Belarus", "Belgium",
                        "Bosnia and Herzegovina", "Bulgaria"],
    "new_countries_2": ["Cambodia", "Canada", "Chile", "Croatia", "Cyprus", "Czechia", "Egypt", "Estonia", "Finland"],
    "new_countries_3": ["Gambia", "Germany", "Greece", "Hong Kong", "Hungary", "Iran", "Ireland", "Italy", "Jordan"],
    "new_countries_4": ["Malaysia", "Mexico", "Mongolia", "Myanmar", "Netherlands", "New Zealand", "Nigeria",
                        "Norway"],
    "new_countries_5": ["Pakistan", "Philippines", "Portugal", "Romania", "Russia", "Singapore", "Spain",
                        "Switzerland"],
    "new_countries_6": ["Syria", "Taiwan", "Uganda", "Ukraine", "United Arab Emirates", "United Kingdom",
                        "Uzbekistan", "Venezuela"],
}
TRUST_EXCLUDED = ["Gambia", "Syria", "Bangladesh"]


def plan(o: Path, i: dict, rules: Path) -> list[tuple[str, str, list]]:
    """[(step, name, argv)] in order; o the output root, i the inputs."""
    S = [str(p) for p in sorted(Path(i["summaries"]).glob("summary_*.json"))]
    W, P, Q, G = i["windows"], i["pickle"], i["qwen"], i["gemma"]
    d, rel, c, loc = o / "docs", o / "release", o / "countries", o / "localities"
    m, pr, sp, wh = o / "map", o / "primary", o / "spacing", o / "where"
    cty, lq = str(c / "A1_countries_{audit}.csv"), str(loc / "J_localities_primary_{audit}.csv")
    img, rc, same = d / "images", o / "run_counts", o / "docs_same_windows"
    # the same tables unrounded (full_precision/ is not copied into docs/)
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
                                               i["trust"], "--exclude", *TRUST_EXCLUDED,
                                               "--output-dir", img]),
        ("docs", "plot_streets_culture", ["plot_streets_culture.py", "--report", d / "streets_or_culture.json",
                                          "--countries", d / "streets_or_culture_countries.csv", "--output-dir", img]),
        *[("docs", f"plot_country_crossings_{group}", [
            "plot_country_crossings.py", "--table", d / "crossings_by_country.csv", "--countries", *names, "--output",
            img / f"{group}_crossings.png", "--html"]) for group, names in BAR_CHARTS.items()],
        ("docs", "plot_jaad_evaluation", ["plot_jaad_evaluation.py", "--stage1",
                                          Path(i["stored"]["jaad_stage1"]) / "crowd_city_stage1" / "summary.json",
                                          "--audits", *[Path(i["stored"]["jaad_audits"]) / "wsl5090"
                                                        / "jaad_crowd_city_vlm_v3_noveto"
                                                        / f"jaad_person_audit_{split}" / "summary.json"
                                                        for split in ("test", "train", "val")],
                                          "--output-dir", img]),
        ("docs", "run_counts", ["run_counts.py", "--summaries", *S, "--windows", W, "--errors", i["errors"],
                                "--gemma", G, "--output-dir", rc]),
        ("docs", "infrastructure_statistics", ["infrastructure_statistics.py", d / "infrastructure_by_country.csv",
                                               i["trust"], "--exclude", *TRUST_EXCLUDED, "--planned",
                                               rc / "planned_by_country.csv", "--output",
                                               d / "infrastructure_statistics.json"]),
        ("docs", "trust_residuals", ["trust_residuals.py", d / "infrastructure_by_country.csv", i["trust"],
                                     "--exclude", *TRUST_EXCLUDED, "--output", d / "trust_residuals.json"]),
        *[("docs", f"audit_analysis_same_windows_{name}", [
            "audit_analysis.py", d / "audit_windows_both.csv", answers, *S, "--controls", i["controls"],
            "--output-dir", same / name]) for name, answers in (("qwen", Q), ("gemma", G))],
        ("docs", "box_timing_outcomes", ["box_timing_outcomes.py", "--measured", i["timing_measured"],
                                         "--output-dir", o / "box_timing"]),
        ("release", "make_release", ["make_release.py", P, *S, "--output", rel, "--windows", W, "--qwen", Q,
                                     "--gemma", G, "--docs", d]),
        ("release", "upload_years", ["upload_years.py", "--segments", rel / "segments.csv", "--output-dir",
                                     o / "upload_years"]),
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
        ("primary", "recall_correction", ["recall_correction.py", "--output-dir", o / "recall_correction",
                                          "--countries", cty, "--localities", lq, "--jaad-summary",
                                          Path(i["stored"]["jaad_stage1"]) / "crowd_city_stage1" / "summary.json"]),
        ("primary", "psi_drivers", ["psi_drivers.py", "--output-dir", o / "psi_drivers", "--countries", cty,
                                    "--map-countries", str(m / "D_countries_{audit}.csv"), "--localities", lq,
                                    "--measures", i["measures"], "--osm", i["osm"]]),
        ("primary", "primary_figures", ["primary_figures.py", "--output-dir", pr, "--countries", cty,
                                        "--localities", lq]),
        ("primary", "plot_world_map", ["plot_world_map.py", "--output-dir", pr, "--countries", cty]),
        ("primary", "primary_followup_figures", ["primary_followup_figures.py", "--output-dir", pr,
                                                 "--countries", cty, "--jaad", i["jaad"]]),
        ("spacing", "crossing_spacing", ["crossing_spacing.py", "--output-dir", sp, "--osm", i["osm"],
                                         "--localities", loc / "J_localities_primary_qwen.csv",
                                         "--country-table", str(m / "D_countries_{audit}.csv"),
                                         "--measures", i["measures"]]),
        ("spacing", "spacing_threshold", ["spacing_threshold.py", "--output-dir", o / "spacing_threshold",
                                          "--osm", i["osm"], "--localities", loc / "J_localities_primary_qwen.csv",
                                          "--country-table", str(m / "D_countries_{audit}.csv")]),
        ("spacing", "city_map_controls", ["city_map_controls.py", "--output-dir", o / "city_map_controls",
                                          "--osm", i["osm"], "--localities", loc / "J_localities_primary_qwen.csv"]),
        ("spacing", "city_map_slopes", ["city_map_slopes.py", "--output-dir", o / "city_map", "--osm", i["osm"],
                                        "--localities", loc / "J_localities_primary_qwen.csv",
                                        "--country-table", str(m / "D_countries_{audit}.csv"),
                                        "--measures", i["measures"]]),
        ("spacing", "map_audit_agreement", ["map_audit_agreement.py", "--osm", i["osm"], "--localities", lq,
                                            "--country-table", str(m / "D_countries_{audit}.csv"),
                                            "--output-dir", o / "map_audit_agreement"]),
        ("spacing", "map_label_error", ["map_label_error.py", "--output-dir", o / "city_map", "--osm", i["osm"],
                                        "--localities", loc / "J_localities_primary_qwen.csv",
                                        "--country-table", str(m / "D_countries_{audit}.csv")]),
        ("spacing", "label_error_extra_forms_map", ["label_error_extra_forms.py", "--part", "map", "--output-dir",
                                                    o / "label_forms_e_f", "--osm", i["osm"],
                                                    "--localities", loc / "J_localities_primary_qwen.csv",
                                                    "--country-table", str(m / "D_countries_{audit}.csv")]),
        ("spacing", "label_error_extra_forms", ["label_error_extra_forms.py", "--part", "primary", "--output-dir",
                                                o / "label_forms_e_f", "--countries", cty, "--localities", lq]),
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
        ("where", "plot_where_and_spacing", ["plot_where_and_spacing.py", "--output-dir", wh / "figures",
                                             "--where", wh, "--osm", i["osm"], "--localities",
                                             loc / "J_localities_primary_qwen.csv", "--measures", i["measures"],
                                             "--spacing", sp]),
        ("where", "where_sample_frame", ["where_sample_frame.py", "--sample", i["where_sample"], "--items",
                                         i["where_items"], "--answers", i["where_answers"], "--pickle", P,
                                         "--summaries", *S, "--output-dir", wh / "sample",
                                         *(["--frame", i["where_frame"]] if "where_frame" in i else [])]),
        *hand_check(o, i, W, S, cty, lq, rel, c, m, loc),
        ("robustness", "timing_robustness", ["timing_robustness.py", "--output-dir", o / "timing_robustness",
                                             "--rules", rules, "--segment-fps", c / "segment_fps.csv"]),
        ("robustness", "camera_robustness", ["camera_robustness.py", "--release", rel, "--states",
                                             i["stored"]["camera_states"], "--countries", cty, "--localities", lq,
                                             "--output-dir", o / "camera_robustness"]),
        ("robustness", "definition_alignment", ["definition_alignment.py", "--release", rel, "--segment-fps",
                                                c / "segment_fps.csv", "--countries", cty, "--localities", lq,
                                                "--output-dir", o / "definition_alignment"]),
        ("values", "reported_values", ["reported_values.py", "--output-root", o, "--inputs", o / "inputs_used.json"]),
    ]


def hand_check(o: Path, i: dict, W: str, S: list[str], cty: str, lq: str, rel: Path, c: Path, m: Path,
               loc: Path) -> list[tuple[str, str, list]]:
    """The commands of the hand check (scripts/review/hand_check.py), if its answers are among the inputs."""
    if "hand_check_answers" not in i:
        return []
    h, review = o / "hand_check", "../review/hand_check.py"
    records = sorted(str(p) for p in Path(i["hand_check_records"]).glob("install_*.csv"))
    kept = [f"{r}={p}" for r, p in i.get("hand_check_kept_answers", {}).items()]
    rule = ["--reference-rule", i.get("hand_check_reference_rule", "majority")]
    if "hand_check_adjudicator" in i:
        rule += ["--adjudicator", i["hand_check_adjudicator"]]
    return [
        ("hand_check", "hand_check_scores", [
            review, "--part", "scores", "--answers", i["hand_check_answers"], "--reviewers",
            *i["hand_check_reviewers"], *rule, *(["--kept-answers", *kept] if kept else []), "--records", *records,
            "--track-kind", Path(i["hand_check_records"]) / "claims_track_kind.csv", "--release", rel,
            "--countries", cty, "--where-claims", i["where_claims"], "--measures", i["measures"],
            "--output-dir", h]),
        ("hand_check", "hand_check_label_forms", [
            review, "--part", "label_forms", "--answers", i["hand_check_answers"], "--countries", cty,
            "--localities", lq, "--osm", i["osm"], "--map-localities", loc / "J_localities_primary_qwen.csv",
            "--country-table", str(m / "D_countries_{audit}.csv"), "--output-dir", h]),
        *[("hand_check", f"hand_check_form_f_model_{audit}", [
            review, "--part", "form_f_model", "--audit-model", audit, "--windows", W, "--summaries", *S,
            "--reference", loc / "J_multilevel.json", "--output-dir", h]) for audit in ("qwen", "gemma")],
    ]


NOT_MADE = [
    ("institutions models", "reads docs/jaywalking_rates.csv and docs/streets_or_culture_countries.csv from fixed "
     "paths; not among the reported results"),
]


def absolute(value: str) -> str:
    path = Path(value).expanduser()
    return str(path if path.is_absolute() else ROOT / path)


NOT_PATHS = ("hand_check_reference_rule", "hand_check_adjudicator")  # inputs that are names, not files


def read_inputs(path: Path) -> dict:
    """The inputs with absolute paths; keys that the file leaves out come from configs/analysis_inputs.json. A list
    (the reviewers of the hand check) and the names in NOT_PATHS are kept as they are."""
    given = {**json.loads(INPUTS.read_text(encoding="utf-8")), **json.loads(path.read_text(encoding="utf-8"))}
    return {k: {n: absolute(f) for n, f in v.items()} if isinstance(v, dict) else
            [str(x) for x in v] if isinstance(v, list) else str(v) if k in NOT_PATHS else absolute(v)
            for k, v in given.items() if not k.startswith("_")}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output-root", type=Path, default=ROOT / "work" / f"results_{time.strftime('%Y-%m-%d')}",
                   help="output folder (default: work/results_<date>)")
    p.add_argument("--inputs", type=Path, default=INPUTS)
    p.add_argument("--rules", type=Path, help="rules file to put in force (default: the flag of the config)")
    p.add_argument("--steps", nargs="+", default=list(STEPS), choices=STEPS)
    p.add_argument("--first", type=int, default=0, help="stop after this many commands (0: all)")
    p.add_argument("--only", nargs="+", help="run only these commands (by name), keeping their numbers")
    args = p.parse_args()
    o = args.output_root.resolve()
    (o / "logs").mkdir(parents=True, exist_ok=True)
    i = read_inputs(args.inputs)
    (o / "inputs_used.json").write_text(json.dumps(i, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    def say(text: str) -> None:
        print(text, flush=True)
        with (o / "run.log").open("a", encoding="utf-8") as h:
            h.write(text + "\n")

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
        cmd = [sys.executable, str((HERE / argv[0]).resolve()), *map(str, argv[1:])]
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
        say(f"{stamp} {n:02d} {step}/{name}: exit {code}, {rows[-1]['seconds']} s")
        if name == "audit_analysis_same_windows_gemma" and not code:  # the name under which the README links it
            shutil.copy2(o / "docs_same_windows" / "gemma" / "audit_models.json",
                         o / "docs" / "audit_models_gemma.json")
        if step == "values":  # every figure, table and value goes to the main log
            say(log.read_text(encoding="utf-8").split("\n\n", 1)[1])
        with status_path.open("w", newline="", encoding="utf-8") as h:
            w = csv.DictWriter(h, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    with (o / "not_made.csv").open("w", newline="", encoding="utf-8") as h:
        w = csv.writer(h)
        w.writerow(["result", "why not made here"])
        w.writerows(NOT_MADE)
    failed = [r["name"] for r in rows if r["exit"]]
    say(f"done: {len(rows)} commands, {len(failed)} failed: {failed}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
