"""Which crossing facilities channel crossings: signals or paint?

Crossing types come from stage 2 (zebra_light_v5, scene scope within 10 s): a crossing at a marking (COMPLIANT) is
"signal" when its decision reason names a traffic light (any signal head within about 20 m, own or seen for another
crossing within 10 s) and "marked" when it names a marked crosswalk only; unmarked crossings are JAYWALKING. The
crossing sign is not a permission cue in the counted runs, so it only describes marked-only crossings. Rows come from
the counted run per segment (release_4tu/crossings.csv). Audit windows are classed by `crossing_facility`: signal
(signalised, signalised_with_refuge), marked (marked, marked_with_refuge, raised), grade (grade_separated), other
(refuge_only) and none.

  I1 psi of a facility type = [(crossings of that type + 0.5) / (unmarked + 0.5)] /
     [(windows of that class + 0.5) / (windows without a facility + 0.5)], per country with 4,000 bootstrap
     resamples of segments (seed 0), and pooled per World Bank income group x tercile of s (countries resampled,
     then each country's own segment replicate).
  I2 judged crossings starting within 0, 5, 15, 30 s of a window, signalised and marked-only windows against
     none, negative binomial (alpha 1) with country fixed effects, errors clustered by segment; by income group;
     interaction with standardised log GDP.
  I3 weighted regression of log psi (signal, marked) on log GDP, with and without s; nested bootstrap.
  I4 grade-separated windows per country; A1 and A2 again with them counted as none and left out.
  I5 people tracked per hour, stage-1 proposals per person, crossing-check rejections and judged crossings per
     proposal, each against s (negative binomial, exposure = the denominator, per 10 points of s).
  I6 A2's null slopes and the decomposition with each country's unmarked count multiplied by 1.5 (JAAD recall
     ratio of stage 1, E1 of measurement_checks.py).
  risk: which per-crossing box information is local (pickle details), and stage 1's box-size filter.

    uv run --no-project -p 3.12 --with 'pandas>=3' --with statsmodels --with scipy --with matplotlib --with plotly \
        python scripts/crowd/facility_types.py --output-dir work/facility_types
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))

from exclusions import drop_excluded, load_results  # noqa: E402
from channelling import (BOOT, HOME, MODELS, SEED, a1_summary, a2_decomposition, a2_nulls,  # noqa: E402
                         bootstrap_units, ci, country_info, load_segments, load_windows, nb_term, per_unit,
                         segment_fps, window_counts)
from figure_files import save_matplotlib  # noqa: E402

CLASSES = {"signalised": "signal", "signalised_with_refuge": "signal", "marked": "marked",
           "marked_with_refuge": "marked", "raised": "marked", "grade_separated": "grade", "refuge_only": "other",
           "none": "none"}
TYPES = ("signal", "marked")
WB = Path("work/country_measures/raw/worldbank/wb_countries.json")
INCOME_ORDER = ["Low income", "Lower middle income", "Upper middle income", "High income"]


# ---------------------------------------------------------------- data

def load_typed_crossings(release: Path, fps: pd.Series) -> pd.DataFrame:
    columns = ["video_key", "country", "person_id", "start_second", "transition_start_frame", "jaywalking_label",
               "decision_reason", "marked_crosswalk", "authorised_crossing_sign"]
    x = drop_excluded(pd.read_csv(release / "crossings.csv", usecols=columns))
    x["fps"] = x.video_key.map(fps).fillna(30.0)
    x["second"] = x.start_second + x.transition_start_frame / x.fps
    reason = x.decision_reason.fillna("")
    x["ctype"] = np.select([x.jaywalking_label == "JAYWALKING",
                            (x.jaywalking_label == "COMPLIANT") & reason.str.contains("traffic light"),
                            (x.jaywalking_label == "COMPLIANT") & reason.str.contains("marked crosswalk")],
                           ["unmarked", "signal", "marked"], default="other")
    x["own_cue"] = reason.str.startswith("Visible permission")
    return x


def income_groups(info: pd.DataFrame) -> pd.Series:
    level = {c["id"]: c["incomeLevel"]["value"] for c in json.loads(WB.read_text(encoding="utf-8"))[1]}
    return info.set_index("country").iso3.map(level)


def segment_type_arrays(segments: pd.DataFrame, windows: pd.DataFrame, crossings: pd.DataFrame) -> dict:
    """{country: segments x 8: signal, marked, unmarked crossings; signal, marked, none, grade, all windows}."""
    c = pd.crosstab(crossings.video_key, crossings.ctype)
    c = c.reindex(columns=["signal", "marked", "unmarked"], fill_value=0)
    w = pd.crosstab(windows.video_key, windows.wclass)
    w = w.reindex(columns=["signal", "marked", "none", "grade"], fill_value=0)
    w["all"] = windows.groupby("video_key").size()
    w.columns = ["w_" + k for k in w.columns]
    s = segments[["video_key", "country"]].set_index("video_key").join(c).join(w).fillna(0)
    cols = ["signal", "marked", "unmarked", "w_signal", "w_marked", "w_none", "w_grade", "w_all"]
    return {k: g[cols].to_numpy(float) for k, g in s.groupby("country")}


def psi_type(totals: np.ndarray, kind: str) -> np.ndarray:
    t = np.atleast_2d(totals)
    c = t[:, 0] if kind == "signal" else t[:, 1]
    w = t[:, 3] if kind == "signal" else t[:, 4]
    return ((c + 0.5) / (t[:, 2] + 0.5)) / ((w + 0.5) / (t[:, 5] + 0.5))


# ---------------------------------------------------------------- I1, I3

def i1_countries(arrays: dict, totals: dict, info: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for country, x in arrays.items():
        tot = x.sum(0)
        row = {"country": country, "segments": len(x), "signal_crossings": tot[0], "marked_crossings": tot[1],
               "unmarked": tot[2], "judged": tot[:3].sum(), "signal_windows": tot[3], "marked_windows": tot[4],
               "none_windows": tot[5], "grade_windows": tot[6], "windows": tot[7]}
        for kind in TYPES:
            reps = psi_type(totals[country], kind)
            row[f"psi_{kind}"] = float(psi_type(tot, kind)[0])
            row[f"psi_{kind}_low"], row[f"psi_{kind}_high"] = ci(reps)
            row[f"log_psi_{kind}_var"] = float(np.var(np.log(reps)))
        rows.append(row)
    t = pd.DataFrame(rows).merge(info[["country", "log_gdp", "income", "iso3"]], on="country", how="left")
    t["s"] = t.none_windows / t.windows
    t["signal_share_of_facility_windows"] = t.signal_windows / (t.signal_windows + t.marked_windows).replace(0, np.nan)
    t["signal_share_of_facility_crossings"] = t.signal_crossings / (t.signal_crossings + t.marked_crossings)
    return t


def i1_summary(t: pd.DataFrame) -> dict:
    out = {}
    for kind in TYPES:
        eligible = t[(t[f"{kind}_windows"] >= 5) & (t.judged >= 30)]
        out[kind] = {"countries_with_5_windows_and_30_judged": len(eligible),
                     "interval_above_1": int((eligible[f"psi_{kind}_low"] > 1).sum()),
                     "share_interval_above_1": round(float((eligible[f"psi_{kind}_low"] > 1).mean()), 3),
                     "failing": eligible.loc[eligible[f"psi_{kind}_low"] <= 1, "country"].tolist(),
                     "psi_median_eligible": round(float(eligible[f"psi_{kind}"].median()), 2),
                     "psi_median_all": round(float(t[f"psi_{kind}"].median()), 2),
                     "point_above_1_all": int((t[f"psi_{kind}"] > 1).sum()),
                     "countries_with_0_windows_of_class": int((t[f"{kind}_windows"] == 0).sum())}
    both = t[(t.signal_windows >= 5) & (t.marked_windows >= 5) & (t.judged >= 30)]
    ratio = np.log(both.psi_signal / both.psi_marked)
    out["signal_vs_marked_in_countries_with_5_of_each"] = {
        "n": len(both), "psi_signal_gt_psi_marked": int((ratio > 0).sum()),
        "median_ratio": round(float(np.exp(ratio.median())), 2),
        "wilcoxon_p": float(f"{stats.wilcoxon(ratio)[1]:.4g}") if len(both) > 5 else None}
    out["criterion_signal_90pct"] = bool(out["signal"]["share_interval_above_1"] >= 0.9)
    return out


def pooled_cells(t: pd.DataFrame, totals: dict, by: list[str], boot: int = BOOT) -> pd.DataFrame:
    """psi per cell from summed counts; countries resampled, each with its own segment replicate."""
    rng = np.random.default_rng(SEED + 7)
    rows = []
    for key, g in t.dropna(subset=by).groupby(by, observed=True):
        units = list(g.country)
        stack = np.stack([totals[u] for u in units])  # units x boot x 8
        reps = {k: [] for k in TYPES}
        for b in range(boot):
            idx = rng.integers(0, len(units), len(units))
            tot = stack[idx, b, :].sum(0)
            for k in TYPES:
                reps[k].append(psi_type(tot, k)[0])
        tot = g[["signal_crossings", "marked_crossings", "unmarked", "signal_windows", "marked_windows",
                 "none_windows", "grade_windows", "windows"]].sum().to_numpy(float)
        row = dict(zip(by, key if isinstance(key, tuple) else (key,)))
        row.update({"countries": len(g), "signal_crossings": int(tot[0]), "marked_crossings": int(tot[1]),
                    "unmarked": int(tot[2]), "signal_windows": int(tot[3]), "marked_windows": int(tot[4]),
                    "none_windows": int(tot[5])})
        for k in TYPES:
            row[f"psi_{k}"] = round(float(psi_type(tot, k)[0]), 3)
            lo, hi = ci(np.array(reps[k]))
            row[f"psi_{k}_low"], row[f"psi_{k}_high"] = round(lo, 3), round(hi, 3)
        rows.append(row)
    return pd.DataFrame(rows)


def i3_gdp(t: pd.DataFrame, totals: dict, boot: int = BOOT) -> dict:
    d = t.dropna(subset=["log_gdp"]).reset_index(drop=True)
    out = {}
    for kind in TYPES:
        res = {}
        for sample, dd in (("all", d), ("5_windows_of_class", d[d[f"{kind}_windows"] >= 5])):
            dd = dd.reset_index(drop=True).assign(log_psi=lambda x: np.log(x[f"psi_{kind}"]),
                                                  w=lambda x: 1 / x[f"log_psi_{kind}_var"])
            entry = {"n": len(dd)}
            for name, formula in (("log_gdp", "log_psi ~ log_gdp"), ("log_gdp_and_s", "log_psi ~ log_gdp + s")):
                f = smf.wls(formula, dd, weights=dd.w).fit(cov_type="HC3")
                lo, hi = f.conf_int().loc["log_gdp"]
                entry[name] = {"slope_per_log_gdp": round(f.params["log_gdp"], 3), "ci95_hc3": [round(lo, 3),
                                                                                                round(hi, 3)],
                               "p": float(f"{f.pvalues['log_gdp']:.4g}"),
                               "psi_ratio_per_sd_log_gdp": round(math.exp(f.params["log_gdp"] * dd.log_gdp.std()), 3)}
            ols = smf.ols("log_psi ~ log_gdp", dd).fit(cov_type="HC3")
            entry["unweighted_ols"] = {"slope": round(ols.params["log_gdp"], 3),
                                       "ci95_hc3": [round(v, 3) for v in ols.conf_int().loc["log_gdp"]],
                                       "p": float(f"{ols.pvalues['log_gdp']:.4g}")}
            rho, p = stats.spearmanr(dd.log_psi, dd.log_gdp)
            entry["spearman"] = {"rho": round(float(rho), 3), "p": float(f"{p:.4g}")}
            # nested bootstrap: countries resampled, each country's psi from its own segment replicate
            rng = np.random.default_rng(SEED + 3)
            reps_psi = np.column_stack([psi_type(totals[c], kind) for c in dd.country])
            wts = dd.w.to_numpy()
            x = dd.log_gdp.to_numpy()
            slopes = []
            for b in range(boot):
                idx = rng.integers(0, len(dd), len(dd))
                y = np.log(reps_psi[b, idx])
                X = np.column_stack([np.ones(len(idx)), x[idx]])
                W = wts[idx]
                beta = np.linalg.lstsq(X * np.sqrt(W)[:, None], y * np.sqrt(W), rcond=None)[0]
                slopes.append(beta[1])
            entry["log_gdp"]["ci95_nested_bootstrap"] = [round(v, 3) for v in ci(np.array(slopes))]
            res[sample] = entry
        out[kind] = res
    out["marked_minus_signal"] = difference_slope(d, totals, boot)
    return out


def difference_slope(d: pd.DataFrame, totals: dict, boot: int = BOOT) -> dict:
    """Slope of log(psi_marked / psi_signal) on log GDP: does paint gain more with income than signals?"""
    out = {}
    for sample, dd in (("all", d), ("5_windows_of_each", d[(d.signal_windows >= 5) & (d.marked_windows >= 5)])):
        dd = dd.reset_index(drop=True)
        y = np.log(dd.psi_marked / dd.psi_signal)
        f = smf.ols("y ~ log_gdp", dd.assign(y=y)).fit(cov_type="HC3")
        rng = np.random.default_rng(SEED + 5)
        reps = np.column_stack([np.log(psi_type(totals[c], "marked") / psi_type(totals[c], "signal"))
                                for c in dd.country])
        x = dd.log_gdp.to_numpy()
        slopes = []
        for b in range(boot):
            idx = rng.integers(0, len(dd), len(dd))
            slopes.append(np.polyfit(x[idx], reps[b, idx], 1)[0])
        out[sample] = {"n": len(dd), "slope": round(f.params["log_gdp"], 3),
                       "ci95_hc3": [round(v, 3) for v in f.conf_int().loc["log_gdp"]],
                       "p": float(f"{f.pvalues['log_gdp']:.4g}"),
                       "ci95_nested_bootstrap": [round(v, 3) for v in ci(np.array(slopes))]}
    return out


# ---------------------------------------------------------------- I2

def nb_two(data: pd.DataFrame, formula: str, terms: tuple) -> dict:
    fit = smf.glm(formula, data, family=sm.families.NegativeBinomial(alpha=1.0), exposure=data.exposure).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(data.video_key)[0]})
    out = {term: nb_term(fit, term) for term in terms}
    out["crossings"], out["windows"] = int(data.y.sum()), len(data)
    return out


def i2_windows(windows: pd.DataFrame, crossings: pd.DataFrame, gdp_z: pd.Series) -> dict:
    w = windows[windows.wclass.isin(["signal", "marked", "none"])].copy()
    w["sig"] = (w.wclass == "signal").astype(int)
    w["mark"] = (w.wclass == "marked").astype(int)
    w["z_gdp"] = w.country.map(gdp_z)
    labels = {"judged": ("COMPLIANT", "JAYWALKING")}
    out = {}
    for margin in (0, 5, 15, 30):
        r = {}
        for name, labs in labels.items():
            d = window_counts(w, crossings, labs, margin)
            r[name] = {"country_fe": nb_two(d, "y ~ sig + mark + C(country)", ("sig", "mark"))}
            if margin in (5, 15):
                dg = d.dropna(subset=["z_gdp"])
                r[name]["gdp_interaction"] = nb_two(
                    dg, "y ~ sig + mark + sig:z_gdp + mark:z_gdp + C(country)",
                    ("sig", "mark", "sig:z_gdp", "mark:z_gdp"))
                desc = d.groupby(["income", "wclass"]).agg(windows=("y", "size"), crossings=("y", "sum"),
                                                           seconds=("exposure", "sum"))
                desc["per_1000_s"] = (1000 * desc.crossings / desc.seconds).round(2)
                r[name]["descriptive_by_income_and_class"] = {
                    f"{a}|{b}": v for (a, b), v in desc.drop(columns="seconds").to_dict(orient="index").items()}
                lower = ("Low income", "Lower middle income")
                for level in INCOME_ORDER + ["low_and_lower_middle"]:
                    dd = d[d.income.isin(lower)] if level == "low_and_lower_middle" else d[d.income == level]
                    key = level.lower().replace(" ", "_")
                    try:
                        r[name][key] = {"countries": int(dd.country.nunique()),
                                        **nb_two(dd, "y ~ sig + mark + C(country)", ("sig", "mark"))}
                    except Exception as error:  # noqa: BLE001
                        r[name][key] = {"error": str(error)}
        # typed outcomes: does a crossing of each stage-2 type sit near a window of the matching class?
        if margin in (0, 15):
            for kind, ctype in (("signal_crossings", "signal"), ("marked_crossings", "marked"),
                                ("unmarked_crossings", "unmarked")):
                c = crossings[crossings.ctype == ctype].assign(jaywalking_label="X")
                d = window_counts(w, c, ("X",), margin)
                r[kind] = {"country_fe": nb_two(d, "y ~ sig + mark + C(country)", ("sig", "mark"))}
        out[f"margin_{margin}s"] = r
    return out


def type_agreement(windows: pd.DataFrame, crossings: pd.DataFrame, margin: float = 0) -> pd.DataFrame:
    """Cross-tab of stage 2's type against the audit class of a window that contains the crossing start."""
    x = crossings[crossings.ctype.isin(["signal", "marked", "unmarked"])]
    by_seg = {k: g for k, g in windows.groupby("video_key")}
    rows = []
    for key, g in x.groupby("video_key"):
        w = by_seg.get(key)
        if w is None:
            continue
        lo = w.start_second.to_numpy() - margin
        hi = (w.start_second + w.seconds).to_numpy() + margin
        for sec, ctype in zip(g.second, g.ctype):
            hit = np.flatnonzero((sec >= lo) & (sec < hi))
            if len(hit):
                rows.append({"ctype": ctype, "wclass": w.wclass.iloc[hit[0]], "income": w.income.iloc[0]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- I4, I5, I6

def i4_grade(segments, windows, base_t) -> tuple[dict, pd.DataFrame]:
    share = windows.groupby("country").apply(lambda g: (g.wclass == "grade").mean(), include_groups=False)
    out = {"grade_windows": int((windows.wclass == "grade").sum()), "windows": len(windows),
           "share_median": round(float(share.median()), 4), "share_max": round(float(share.max()), 4),
           "countries_with_any": int((share > 0).sum()),
           "top": share.sort_values(ascending=False).head(8).round(4).to_dict()}
    variants = {}
    as_none = windows.wclass.isin(["none", "grade"]).astype(int)
    for name, w in (("grade_as_none", windows.assign(no_facility=as_none)),
                    ("grade_left_out", windows[windows.wclass != "grade"])):
        t, _ = per_unit(segments, w, ["country"])
        variants[name] = {"A1": a1_summary(t), "A2": a2_nulls(t)}
    variants["base"] = {"A1": a1_summary(base_t), "A2": a2_nulls(base_t)}
    out["variants"] = variants
    return out, share.rename("grade_share").reset_index()


def i5_components(t: pd.DataFrame) -> dict:
    d = t.copy()
    d["proposals"] = d.detected
    comps = {"tracked_per_hour": ("tracked", "hours"), "proposals_per_tracked": ("proposals", "tracked"),
             "rejected_per_proposal": ("rejected", "proposals"), "judged_per_proposal": ("judged", "proposals"),
             "judged_per_hour": ("judged", "hours"), "proposals_per_hour": ("proposals", "hours"),
             "judged_per_tracked": ("judged", "tracked")}
    out = {}
    for name, (y, e) in comps.items():
        res = {}
        for label, formula in (("plain", f"{y} ~ s"), ("with_log_gdp", f"{y} ~ s + log_gdp")):
            dd = d.dropna(subset=["log_gdp"]) if "gdp" in formula else d
            f = smf.negativebinomial(formula, dd, exposure=dd[e]).fit(disp=0, maxiter=2000)
            res[label] = nb_term(f, "s", 0.1)
        out[name] = res
    for name, (y, e) in (("rejected_share", ("rejected", "proposals")), ("judged_share", ("judged", "proposals"))):
        g = smf.glm(f"I({y} / {e}) ~ s", d, family=sm.families.Binomial(), var_weights=d[e]).fit(scale="X2")
        lo, hi = g.conf_int().loc["s"]
        out[name + "_quasibinomial_odds_per_10_points"] = {"estimate": round(math.exp(0.1 * g.params["s"]), 4),
                                                           "ci95": [round(math.exp(0.1 * lo), 4),
                                                                    round(math.exp(0.1 * hi), 4)],
                                                           "p": float(f"{g.pvalues['s']:.4g}")}
    return out


def i5_types(t: pd.DataFrame) -> dict:
    out = {}
    for y in ("signal_crossings", "marked_crossings", "unmarked"):
        f = smf.negativebinomial(f"{y} ~ s", t, exposure=t.hours).fit(disp=0, maxiter=2000)
        out[f"{y}_per_hour"] = nb_term(f, "s", 0.1)
    return out


def i6_recall(t: pd.DataFrame, factor: float = 1.5) -> dict:
    d = t.copy()
    d["unmarked"] = d.unmarked * factor
    d["judged"] = d.marked + d.unmarked
    d["u"] = d.unmarked / d.judged
    d["rate"] = d.unmarked / d.hours
    d["psi"] = ((d.marked + 0.5) / (d.unmarked + 0.5)) / ((d.windows - d.none + 0.5) / (d.none + 0.5))
    big = d[d.judged >= 30]
    failing = big.loc[big.psi_low / factor <= 1, "country"].tolist()
    return {"factor": factor, "failing_approx": failing, "psi_median": round(float(d.psi.median()), 2),
            "psi_range": [round(float(d.psi.min()), 2), round(float(d.psi.max()), 2)],
            "u_below_s": int((d.u < d.s).sum()),
            "psi_interval_above_1_approx": int((big.psi_low / factor > 1).sum()),
            "note": "interval approximated by the base bootstrap interval divided by the factor",
            "A2": a2_nulls(d), "decomposition": a2_decomposition(d)}


# ---------------------------------------------------------------- risk inventory

def risk_inventory(pickle_path: Path) -> dict:
    results = load_results(pickle_path)
    keys, sources, n_dec = Counter(), Counter(), 0
    context_keys = Counter()
    for key, detail in results["details"].items():
        if drop_excluded([{"video_key": key[2]}]) == []:
            continue
        sources[detail.get("tracks_source")] += 1
        for p in detail["result"].get("person_decisions") or []:
            n_dec += 1
            keys.update((p.get("event") or {}).get("features", {}).keys())
            context_keys.update((p.get("context") or {}).keys())
    pp = drop_excluded(results["per_person"])
    return {"details": len(results["details"]), "tracks_source": dict(sources), "person_decisions": n_dec,
            "event_feature_keys": dict(keys), "context_keys": dict(context_keys),
            "per_person_columns": list(pp.columns),
            "per_person_track_duration_non_null": int(pp.track_duration_seconds.notna().sum())}


# ---------------------------------------------------------------- figure

def _matplotlib(t: dict, out_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, model in zip(axes, ("qwen", "gemma")):
        d = t[model].dropna(subset=["log_gdp"])
        for kind, color in (("signal", "#1f77b4"), ("marked", "#d62728")):
            dd = d[d[f"{kind}_windows"] >= 5]
            ax.errorbar(np.exp(dd.log_gdp), dd[f"psi_{kind}"],
                        yerr=[dd[f"psi_{kind}"] - dd[f"psi_{kind}_low"], dd[f"psi_{kind}_high"] - dd[f"psi_{kind}"]],
                        fmt="o", color=color, ms=4, lw=0.6, label=kind)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.axhline(1, color="grey", ls=":")
        ax.set_title(f"{model} audit")
        ax.set_xlabel("GDP per capita, PPP (2025)")
    axes[0].set_ylabel("psi (95% interval)")
    axes[0].legend()
    fig.tight_layout()
    save_matplotlib(fig, out_dir / "I3_psi_type_by_gdp.png", dpi=150)


# ---------------------------------------------------------------- main

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--windows", type=Path, default=Path("results/audit_windows.csv"))
    parser.add_argument("--summaries", nargs="+", type=Path,
                        default=sorted(Path("paper_data/stats").glob("summary_*.json")))
    parser.add_argument("--pickle", type=Path, default=HOME / "results_all.pkl")
    parser.add_argument("--release", type=Path, default=HOME / "release_4tu")
    parser.add_argument("--fps-cache", type=Path, default=Path("work/countries/segment_fps.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("work/facility_types"))
    parser.add_argument("--skip-risk", action="store_true")
    arguments = parser.parse_args()
    out_dir = arguments.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    segments = load_segments(arguments.summaries)
    info = country_info()
    info["income"] = info.country.map(income_groups(info))
    info["gdp_tercile"] = pd.qcut(info.log_gdp, 3, labels=["low", "mid", "high"]).astype(str).replace("nan", np.nan)
    gdp_z = info.set_index("country").log_gdp
    gdp_z = (gdp_z - gdp_z.mean()) / gdp_z.std()
    crossings = load_typed_crossings(arguments.release, segment_fps(arguments.pickle, arguments.fps_cache))
    judged = crossings[crossings.ctype != "other"]
    report = {"crossing_types": crossings.ctype.value_counts().to_dict(),
              "crossing_types_own_cue": crossings[crossings.own_cue].ctype.value_counts().to_dict(),
              "marked_only_with_crossing_sign": int(((judged.ctype == "marked")
                                                     & (judged.authorised_crossing_sign == "YES")).sum()),
              "signal_with_zebra": int(((judged.ctype == "signal") & (judged.marked_crosswalk == "YES")).sum()),
              "income_groups": info.income.value_counts(dropna=False).to_dict(),
              "countries_without_income_group": info.loc[info.income.isna(), "country"].tolist()}
    tables = {}
    for model in MODELS:
        windows = load_windows(arguments.windows, model)
        windows["wclass"] = windows.facility.map(CLASSES)
        windows["income"] = windows.country.map(info.set_index("country").income)
        r = {"windows": len(windows), "window_classes": windows.wclass.value_counts().to_dict()}
        arrays = segment_type_arrays(segments, windows, judged)
        totals = bootstrap_units(arrays, BOOT, SEED)
        t = i1_countries(arrays, totals, info)
        base_t, _ = per_unit(segments, windows, ["country"])
        t = t.merge(base_t[["country", "hours", "tracked", "detected", "rejected", "marked", "psi", "psi_low"]]
                    .rename(columns={"marked": "marked_all", "psi": "psi_all", "psi_low": "psi_all_low"}),
                    on="country", how="left")
        t["s_tercile"] = pd.qcut(t.s, 3, labels=["low_s", "mid_s", "high_s"]).astype(str)
        t = t.merge(info[["country", "gdp_tercile"]], on="country", how="left")
        t.round(5).to_csv(out_dir / f"I1_countries_{model}.csv", index=False)
        tables[model] = t
        r["I1"] = i1_summary(t)
        cells = pooled_cells(t, totals, ["income", "s_tercile"])
        cells.to_csv(out_dir / f"I1_cells_income_x_s_{model}.csv", index=False)
        r["I1_by_income"] = pooled_cells(t, totals, ["income"]).to_dict(orient="records")
        lower = t.assign(income2=np.where(t.income.isin(["Low income", "Lower middle income"]), "low_and_lower_middle",
                                          t.income))
        lower.loc[t.income.isna(), "income2"] = np.nan
        r["I1_by_income2"] = pooled_cells(lower, totals, ["income2"]).to_dict(orient="records")
        r["I1_cells_income2_x_s"] = pooled_cells(lower, totals, ["income2", "s_tercile"]).to_dict(orient="records")
        r["I1_by_s_tercile"] = pooled_cells(t, totals, ["s_tercile"]).to_dict(orient="records")
        r["I1_by_gdp_tercile"] = pooled_cells(t, totals, ["gdp_tercile"]).to_dict(orient="records")
        r["I3"] = i3_gdp(t, totals)
        r["I2"] = i2_windows(windows, crossings, gdp_z)
        agree = type_agreement(windows, judged)
        r["type_agreement_margin_0"] = {
            "overall": pd.crosstab(agree.ctype, agree.wclass).to_dict(),
            "by_income": {lvl: pd.crosstab(g.ctype, g.wclass).to_dict() for lvl, g in agree.groupby("income")}}
        r["I4"], grade = i4_grade(segments, windows, base_t)
        grade.to_csv(out_dir / f"I4_grade_share_{model}.csv", index=False)
        bt = base_t.merge(info[["country", "log_gdp"]], on="country", how="left")
        r["I5"] = i5_components(bt)
        r["I5"]["by_type_per_hour"] = i5_types(t)
        r["I6"] = i6_recall(base_t)
        report[model] = r
        print(model, json.dumps({"I1": r["I1"], "I3": {k: r["I3"][k]["all"]["log_gdp"] for k in TYPES}},
                                indent=1, default=str), flush=True)
    q, g = (load_windows(arguments.windows, m)[["clip_id", "facility"]] for m in MODELS)
    both = q.merge(g, on="clip_id", suffixes=("_qwen", "_gemma"))
    both = both.assign(qwen=both.facility_qwen.map(CLASSES), gemma=both.facility_gemma.map(CLASSES))
    report["audit_models_class_crosstab"] = {"windows": len(both),
                                             "table_rows_qwen": pd.crosstab(both.qwen, both.gemma).to_dict("index")}
    if not arguments.skip_risk:
        report["risk_inventory"] = risk_inventory(arguments.pickle)
    (out_dir / "facility_types.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    _matplotlib(tables, out_dir)
    plot_html(tables, out_dir)


def plot_html(tables: dict, out_dir: Path) -> None:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    fig = make_subplots(rows=1, cols=2, subplot_titles=["Qwen3.8-27B audit", "Gemma 4 31B audit"], shared_yaxes=True)
    colors = {"signal": "#1f77b4", "marked": "#d62728"}
    for col, model in enumerate(("qwen", "gemma"), start=1):
        d = tables[model].dropna(subset=["log_gdp"])
        for kind in TYPES:
            dd = d[d[f"{kind}_windows"] >= 5]
            fig.add_trace(go.Scatter(
                x=np.exp(dd.log_gdp), y=dd[f"psi_{kind}"], mode="markers", name=f"{kind} (>= 5 windows)",
                marker={"color": colors[kind], "size": 7}, text=dd.country, showlegend=col == 1,
                error_y={"type": "data", "symmetric": False, "array": dd[f"psi_{kind}_high"] - dd[f"psi_{kind}"],
                         "arrayminus": dd[f"psi_{kind}"] - dd[f"psi_{kind}_low"], "thickness": 0.6,
                         "color": colors[kind]}), row=1, col=col)
        fig.update_xaxes(type="log", title_text="GDP per capita, PPP (2025)", row=1, col=col)
    fig.update_yaxes(type="log", title_text="psi (95% interval)", row=1, col=1)
    fig.add_hline(y=1, line_dash="dot", line_color="grey")
    fig.update_layout(width=1200, height=520, template="simple_white",
                      title="Channelling to signalised and marked-only crossings by income")
    fig.write_html(out_dir / "I3_psi_type_by_gdp.html", include_plotlyjs=True)


if __name__ == "__main__":
    main()
