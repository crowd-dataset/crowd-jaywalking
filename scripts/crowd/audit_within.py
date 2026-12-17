"""Why the street audit shows no effect between segments of one country, and what it shows at the window level.

Each audited segment has only three 10-second windows (scripts/crowd/sample_audit_windows.py), so its share of
windows without a crossing facility is a noisy measure. This reports how much the windows of one segment agree
beyond their country (intraclass correlation, ICC) and the resulting reliability of a three-window share
(Spearman-Brown), which bounds how strongly any segment-level effect can show.

Then it goes to the window itself: the unmarked (and marked) crossings of stage 2 that start within --margin seconds
of each audited window, against whether the audit codes that window without a facility. Negative binomial
(alpha 1) with the window's length plus margins as exposure, errors clustered by segment, (a) with country fixed
effects and (b) also with the segment's own share of windows without a facility (a within-segment comparison).
Stage 2 calls a crossing at a marked crossing compliant, so the marked count falls where the audit sees no facility
by construction; the unmarked count is the test.

The crossings are those of the run each summary counted (scripts/crowd/counted_runs.py, with the rebuilt rows of
per_person_missing_rows.csv next to the pickle when it is there): a segment run more than once contributes one run.
Windows of a segment whose counted run is not available are left out of the crossing models and counted in the
output; they are never taken as windows without crossings.

    uv run --no-project -p 3.12 --with 'pandas>=3' --with statsmodels python scripts/crowd/audit_within.py \
        results/audit_windows.csv <answers folder> ~/crowd-jaywalking-results/results_all.pkl \
        --summaries run_summaries/summary_*.json --output docs/audit_within.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

from counted_runs import MISSING_ROWS, counted_people, counted_runs, load_summaries, with_missing_rows
from exclusions import drop_excluded, load_results


def icc(values: pd.Series, groups: pd.Series) -> float:
    """One-way ICC(1) of equal-sized groups."""
    grouped = values.groupby(groups)
    k = grouped.size().iloc[0]
    between, within = k * grouped.mean().var(), grouped.var().mean()
    return float((between - within) / (between + (k - 1) * within))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("windows", type=Path)
    parser.add_argument("answers", type=Path)
    parser.add_argument("results", type=Path, help="results_all.pkl (per_person and details of every run)")
    parser.add_argument("--summaries", type=Path, nargs="+",
                        default=sorted(Path("run_summaries").glob("summary_*.json")))
    parser.add_argument("--missing-rows", type=Path, default=MISSING_ROWS,
                        help="rebuilt per-person rows of counted runs missing from the table ('' for none)")
    parser.add_argument("--margins", type=int, nargs="+", default=[0, 5, 15, 30])
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()

    windows = drop_excluded(pd.read_csv(arguments.windows))
    coded = {}
    for clip_id in windows.clip_id:
        path = arguments.answers / f"{clip_id}.json"
        answer = json.loads(path.read_text(encoding="utf-8")).get("answer") if path.is_file() else None
        if answer:
            coded[clip_id] = int(answer["crossing"]["crossing_facility"] == "none")
    windows = windows[windows.clip_id.isin(coded)].assign(none=lambda x: x.clip_id.map(coded))
    windows["segment_share"] = windows.groupby("video_key").none.transform("mean")

    # Agreement of a segment's windows beyond the country's level, and the reliability of their mean.
    full = windows[windows.groupby("video_key").none.transform("size") == 3]
    per_window = icc(full.none, full.video_key)
    within = icc(full.none - full.groupby("country").none.transform("mean"), full.video_key)
    report = {"windows": len(windows), "segments": int(windows.video_key.nunique()),
              "icc": per_window, "icc_within_country": within,
              "reliability_of_3_windows_within_country": 3 * within / (1 + 2 * within)}

    # Crossings of stage 2 in the audited segments, with their start time in the video.
    results = load_results(arguments.results)
    fps = {key[2]: detail["fps"] for key, detail in results["details"].items()}
    segments, runs_of = load_summaries(arguments.summaries)
    table = with_missing_rows(results["per_person"], arguments.missing_rows if str(arguments.missing_rows) else None)
    audited = {k: segments[k] for k in windows.video_key.unique() if k in segments}
    status = counted_runs(table, audited, runs_of)
    people = counted_people(table, audited, status)
    available = {k for k, c in status.items() if c.status in ("in_table", "zero")}
    left_out = windows[~windows.video_key.isin(available)]
    report["crossings_from"] = ("the run each summary counted (scripts/crowd/counted_runs.py"
                                + (f", with {Path(arguments.missing_rows).name}" if str(arguments.missing_rows)
                                   and Path(arguments.missing_rows).is_file() else "") + ")")
    report["segments_by_status"] = {s: sum(c.status == s for c in status.values())
                                    for s in ("in_table", "zero", "missing")}
    report["segments_left_out"] = int(left_out.video_key.nunique())
    report["windows_left_out"] = len(left_out)
    judged = people.jaywalking_label.isin(["JAYWALKING", "COMPLIANT"])
    report["judged_crossings_in_audited_segments"] = int((judged & people.video_key.isin(available)).sum())
    report["judged_crossings_in_their_summaries"] = sum(int(audited[k]["jaywalking"]) + int(audited[k]["compliant"])
                                                        for k in available)
    windows = windows[windows.video_key.isin(available)]
    people = people.assign(second=people.start_second
                           + people.transition_start_frame / people.video_key.map(fps).fillna(30.0))
    times = {label: people[people.jaywalking_label == label].groupby("video_key").second.apply(np.array).to_dict()
             for label in ("JAYWALKING", "COMPLIANT")}

    report["models"] = {}
    for margin in arguments.margins:
        for label, name in (("JAYWALKING", "unmarked"), ("COMPLIANT", "marked")):
            counts = []
            for row in windows.itertuples():
                seconds = times[label].get(row.video_key, np.array([]))
                counts.append(int(((seconds >= row.start_second - margin)
                                   & (seconds < row.start_second + row.seconds + margin)).sum()))
            data = windows.assign(y=counts, exposure=windows.seconds + 2 * margin)
            for kind, formula in (("within_country", "y ~ none + C(country)"),
                                  ("within_segment", "y ~ none + segment_share + C(country)")):
                clusters = {"groups": pd.factorize(data.video_key)[0]}
                fit = smf.glm(formula, data, family=sm.families.NegativeBinomial(alpha=1.0),
                              exposure=data.exposure).fit(cov_type="cluster", cov_kwds=clusters)
                low, high = np.exp(fit.conf_int().loc["none"])
                report["models"][f"{name}_margin_{margin}s_{kind}"] = {
                    "crossings": int(data.y.sum()), "ratio_without_facility": float(np.exp(fit.params["none"])),
                    "ci95": [float(low), float(high)], "p": float(fit.pvalues["none"])}
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
