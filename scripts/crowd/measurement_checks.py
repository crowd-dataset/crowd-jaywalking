"""Measurement validity without the hand check, from existing outputs only.

  E1 stage-1 recall on JAAD by crossing type, from the saved stage-1 evaluation
     (<jaad results>/crowd_city_stage1/summary.json): crossers JAAD marks with no pedestrian crossing and no traffic
     light on their crossing frames ("eligible", i.e. unmarked) against the other crossers (at a designated or
     signalised crossing). Wilson intervals; ratio of recalls with a Katz log interval. JAAD's per-pedestrian
     attributes (designated, signalised, vehicle action) are not on this machine, so finer splits are not made.
  E2 stage 2's marking label (at a marking / unmarked) against the audit's facility label of the nearest audit
     window, for crossings that start within 0, 5, 15 s of a window; Cohen's kappa with a bootstrap over segments.
     Both are model judgements: agreement is consistency, not validity.
  E3 video frame rate (25-30 against 50-60 fps; resolution is not recorded) against people tracked per hour, the
     audited share without a facility and the disagreement of the two audit models, between and within countries.

    uv run --no-project -p 3.12 --with 'pandas>=3' --with statsmodels --with scipy python \
        scripts/crowd/measurement_checks.py --output-dir work/countries
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))

from full_precision import keep, keep_sig, write_json  # noqa: E402
from channelling import (HOME, MODELS, SEED, load_crossings, load_segments, load_windows,  # noqa: E402
                         segment_fps, unit_table)


def wilson(k: int, n: int) -> list:
    if n == 0:
        return [np.nan, np.nan]
    z = 1.959964
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [keep(centre - half, 4), keep(centre + half, 4)]


def e1(summary: Path) -> dict:
    d = json.loads(summary.read_text(encoding="utf-8"))
    out = {"source": str(summary), "videos": d["videos"]}
    for rule in ("road_crossing", "detector"):
        r = d[rule]
        k_un, n_un = r["eligible_found"], r["jaad_eligible"]
        k_m, n_m = r["crossers_found"] - k_un, r["jaad_crossers"] - n_un
        p_un, p_m = k_un / n_un, k_m / n_m
        ratio = p_m / p_un
        se = math.sqrt(1 / k_m - 1 / n_m + 1 / k_un - 1 / n_un)
        table = [[k_m, n_m - k_m], [k_un, n_un - k_un]]
        out[rule] = {"unmarked_crossers": n_un, "unmarked_found": k_un, "recall_unmarked": keep(p_un, 4),
                     "recall_unmarked_ci95": wilson(k_un, n_un),
                     "at_facility_crossers": n_m, "at_facility_found": k_m, "recall_at_facility": keep(p_m, 4),
                     "recall_at_facility_ci95": wilson(k_m, n_m),
                     "ratio_facility_over_unmarked": keep(ratio, 3),
                     "ratio_ci95": [keep(ratio * math.exp(-1.96 * se), 3), keep(ratio * math.exp(1.96 * se), 3)],
                     "fisher_p": float(f"{stats.fisher_exact(table)[1]:.4g}"),
                     "precision": keep(r["precision"], 4)}
    out["note"] = ("crossers are JAAD pedestrians with a crossing label; unmarked = no ped_crossing and no traffic "
                   "light annotated on their crossing frames. Vehicle state and the designated/signalised split "
                   "need JAAD's annotation files, which are not on this machine.")
    return out


def kappa(a: np.ndarray, b: np.ndarray) -> float:
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float((po - pe) / (1 - pe)) if pe < 1 else np.nan


def e2(crossings: pd.DataFrame, windows: pd.DataFrame, boot: int = 2000) -> dict:
    x = crossings[crossings.jaywalking_label.isin(["COMPLIANT", "JAYWALKING"])]
    x = x[x.video_key.isin(windows.video_key)]
    wmap = {k: g[["start_second", "seconds", "no_facility"]].to_numpy(float) for k, g in windows.groupby("video_key")}
    out = {}
    for margin in (0, 5, 15):
        rows = []
        for row in x.itertuples():
            w = wmap[row.video_key]
            dist = np.maximum(0, np.maximum(w[:, 0] - row.second, row.second - (w[:, 0] + w[:, 1])))
            i = int(np.argmin(dist))
            if dist[i] <= margin:
                rows.append((row.video_key, int(row.jaywalking_label == "JAYWALKING"), int(w[i, 2])))
        d = pd.DataFrame(rows, columns=["video_key", "stage2_unmarked", "audit_none"])
        k = kappa(d.stage2_unmarked.values, d.audit_none.values)
        rng = np.random.default_rng(SEED)
        keys = d.video_key.unique()
        groups = {g: v for g, v in d.groupby("video_key")}
        reps = []
        for _ in range(boot):
            b = pd.concat([groups[g] for g in rng.choice(keys, len(keys))])
            reps.append(kappa(b.stage2_unmarked.values, b.audit_none.values))
        tab = pd.crosstab(d.stage2_unmarked, d.audit_none)
        out[f"margin_{margin}s"] = {
            "crossings": len(d), "segments": len(keys), "kappa": keep(k, 3),
            "kappa_ci95": [keep(float(v), 3) for v in np.nanpercentile(reps, [2.5, 97.5])],
            "agreement": keep(float((d.stage2_unmarked == d.audit_none).mean()), 3),
            "table_stage2_rows_audit_cols": {f"stage2_{'unmarked' if r else 'marked'}":
                                             {f"audit_{'none' if c else 'facility'}": int(tab.loc[r, c])
                                              for c in tab.columns} for r in tab.index},
            "share_audit_none_given_stage2_marked": keep(float(d[d.stage2_unmarked == 0].audit_none.mean()), 3),
            "share_audit_facility_given_stage2_unmarked": keep(
                float(1 - d[d.stage2_unmarked == 1].audit_none.mean()), 3)}
    return out


def e3(segments: pd.DataFrame, fps: pd.Series, models: dict) -> dict:
    seg = segments.assign(fps=segments.video_key.map(fps))
    seg["high_fps"] = (seg.fps >= 48).astype(int)
    out = {"segments_with_fps": int(seg.fps.notna().sum()), "segments": len(seg),
           "fps_counts": {str(int(round(k))): int(v) for k, v in seg.fps.round().value_counts().head(8).items()},
           "share_hours_high_fps": keep(float((seg.hours * seg.high_fps).sum() / seg.hours.sum()), 4),
           "resolution": "not recorded in the run outputs on this machine"}
    by = seg.groupby("country").apply(lambda g: pd.Series({
        "high_fps_share": (g.hours * g.high_fps).sum() / g.hours.sum(),
        "people_per_hour": g.tracked.sum() / g.hours.sum(),
        "proposals_per_hour": g.detected.sum() / g.hours.sum()})).reset_index()
    q, g = models["qwen"], models["gemma"]
    both = q[["clip_id", "video_key", "country", "no_facility"]].merge(
        g[["clip_id", "no_facility"]], on="clip_id", suffixes=("_q", "_g"))
    both["disagree"] = (both.no_facility_q != both.no_facility_g).astype(int)
    by = by.merge(both.groupby("country").agg(disagreement=("disagree", "mean"), s_qwen=("no_facility_q", "mean"),
                                              s_gemma=("no_facility_g", "mean")).reset_index(), on="country")
    out["countries_with_any_high_fps"] = int((by.high_fps_share > 0).sum())
    out["between_countries_spearman"] = {}
    for col in ("people_per_hour", "proposals_per_hour", "s_qwen", "s_gemma", "disagreement"):
        rho, p = stats.spearmanr(by.high_fps_share, by[col])
        out["between_countries_spearman"][col] = {"rho": keep(float(rho), 3), "p": keep_sig(p, 4), "n": len(by)}
    # within country: segment-level and window-level models with country fixed effects
    seg2 = seg.dropna(subset=["fps"])
    seg2 = seg2[seg2.country.isin(seg2[seg2.high_fps == 1].country.unique())]
    f = smf.glm("tracked ~ high_fps + C(country)", seg2, family=sm.families.NegativeBinomial(alpha=1.0),
                exposure=seg2.hours).fit(cov_type="HC1")
    lo, hi = f.conf_int().loc["high_fps"]
    within = {"countries_with_both_frame_rates": int(seg2.country.nunique()),
              "people_per_hour_ratio_high_fps": {"estimate": keep(math.exp(f.params["high_fps"]), 3),
                                                 "ci95": [keep(math.exp(lo), 3), keep(math.exp(hi), 3)],
                                                 "p": float(f"{f.pvalues['high_fps']:.4g}"), "segments": len(seg2)}}
    w = both.merge(seg[["video_key", "high_fps"]], on="video_key")
    w = w[w.country.isin(seg2.country.unique())]
    for name, y in (("s_qwen", "no_facility_q"), ("s_gemma", "no_facility_g"), ("disagreement", "disagree")):
        f = smf.glm(f"{y} ~ high_fps + C(country)", w, family=sm.families.Binomial()).fit(
            cov_type="cluster", cov_kwds={"groups": pd.factorize(w.video_key)[0]})
        lo, hi = f.conf_int().loc["high_fps"]
        within[f"{name}_odds_ratio_high_fps"] = {"estimate": keep(math.exp(f.params["high_fps"]), 3),
                                                 "ci95": [keep(math.exp(lo), 3), keep(math.exp(hi), 3)],
                                                 "p": float(f"{f.pvalues['high_fps']:.4g}"), "windows": len(w)}
    out["within_country"] = within
    return out, by


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--windows", type=Path, default=Path("results/audit_windows.csv"))
    parser.add_argument("--summaries", nargs="+", type=Path,
                        default=sorted(Path("paper_data/stats").glob("summary_*.json")))
    parser.add_argument("--pickle", type=Path, default=HOME / "results_all.pkl")
    parser.add_argument("--release", type=Path, default=HOME / "release_4tu")
    parser.add_argument("--jaad", type=Path,
                        default=HOME / "wsl5090/jaad_crowd_city_vlm_v3/crowd_city_stage1/summary.json")
    parser.add_argument("--output-dir", type=Path, default=Path("work/countries"))
    parser.add_argument("--full-precision-dir", type=Path,
                        help="also write measurement_checks.json unrounded into this folder (the results root's "
                             "full_precision/)")
    arguments = parser.parse_args()
    out_dir = arguments.output_dir
    segments = load_segments(arguments.summaries)
    fps = segment_fps(arguments.pickle, out_dir / "segment_fps.csv")
    crossings = load_crossings(arguments.release, fps)
    models = {m: load_windows(arguments.windows, m) for m in MODELS}
    report = {"E1": e1(arguments.jaad)}
    report["E2"] = {m: e2(crossings, w) for m, w in models.items()}
    report["E3"], by = e3(segments, fps, models)
    by.round(4).to_csv(out_dir / "E3_countries.csv", index=False)
    t = unit_table(segments, models["qwen"], ["country"])
    report["E3"]["countries_table_rows"] = len(t)
    (out_dir / "measurement_checks.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    write_json(arguments.full_precision_dir, "measurement_checks.json", report, indent=1, default=str)
    print(json.dumps(report, indent=1, default=str))


if __name__ == "__main__":
    main()
