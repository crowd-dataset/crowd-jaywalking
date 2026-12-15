"""Robustness of the street effect between countries and cities.

The street effect is the negative binomial ratio of unmarked crossings per 10 percentage points more audited windows
without a crossing facility (s), exposure hours of footage, as in scripts/crowd/audit_analysis.py. Every model is run
with both audit models (Qwen3.8-27B, Gemma 4 31B).

  B1 continent and income-group (GDP tertile) fixed effects; percentile bootstrap over countries (2,000); permutation
     P (s shuffled across countries, and within continents; 2,000).
  B2 demand-based predictors: share of windows with demand and no facility; share without a facility among windows
     with demand.
  B3 errors in variables: regression calibration with each unit's sampling variance of s (bootstrap over its
     segments) and SIMEX, for countries, cities and cities within country; segments by Spearman-Brown reliability.
  B4 negative controls: crossings at a marking, rejected claims, all stage-1 proposals and people tracked per hour.
  B5 design: without the six capital-first countries; without countries under 50 h; frame rate as a control.
  B6 unmeasured confounding: robustness value (Cinelli and Hazlett 2020) of the OLS log-rate model; E-values.
  B7 specification curve: exposure x controls x audit model x sample x predictor (country level).
  B8 counterfactual: unmarked crossings if every country had at most the share without a facility of the best
     quartile (an association, not a causal estimate).

    uv run --no-project -p 3.12 --with 'pandas>=3' --with statsmodels --with scipy --with matplotlib --with plotly \
        python scripts/crowd/street_robustness.py --output-dir work/countries
"""

from __future__ import annotations

import argparse
import itertools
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

from channelling import (CAPITALS_FIRST, MODELS, SEED, bootstrap_units, boot_measures, country_info,  # noqa: E402
                         load_segments, load_windows, nb_term, segment_arrays, unit_table)
from figure_files import save_matplotlib  # noqa: E402

CONTROLS = "log_gdp + urban_pct + traffic_mortality"
CITY_CONTROLS = "log_population + log_people_per_hour + wide_road + motorway + transit + urban"


def nb(formula: str, d: pd.DataFrame, exposure: str = "hours", term: str = "s"):
    fit = smf.negativebinomial(formula, d, exposure=d[exposure]).fit(disp=0, maxiter=3000)
    return fit, nb_term(fit, term, 0.1)


def gee(formula: str, d: pd.DataFrame, term: str = "s") -> dict:
    fit = smf.gee(formula, "country", d, family=sm.families.NegativeBinomial(alpha=1.0),
                  cov_struct=sm.cov_struct.Exchangeable(), exposure=d.hours).fit()
    return nb_term(fit, term, 0.1)


def sampling_variance(segments, windows, keys, boot=2000) -> pd.Series:
    totals = bootstrap_units(segment_arrays(segments, windows, keys), boot)
    return pd.Series({k: float(np.nanvar(boot_measures(v)["s"])) for k, v in totals.items()})


# ---------------------------------------------------------------- B1

def b1(t: pd.DataFrame, boot: int = 2000) -> dict:
    out = {}
    specs = {"plain": "unmarked ~ s", "controls": f"unmarked ~ s + {CONTROLS}",
             "continent_fe": "unmarked ~ s + C(continent)",
             "continent_fe_controls": f"unmarked ~ s + {CONTROLS} + C(continent)",
             "income_group_fe": "unmarked ~ s + C(income3)",
             "income_group_and_continent_fe": "unmarked ~ s + C(income3) + C(continent)"}
    d = t.dropna(subset=["log_gdp", "urban_pct", "traffic_mortality"])
    for name, formula in specs.items():
        out[name] = nb(formula, d)[1]
    rng = np.random.default_rng(SEED)
    for name in ("plain", "controls", "continent_fe_controls"):
        values = []
        for _ in range(boot):
            b = d.iloc[rng.integers(0, len(d), len(d))]
            try:
                values.append(math.exp(0.1 * nb(specs[name], b)[0].params["s"]))
            except Exception:  # noqa: BLE001
                continue
        out[name]["bootstrap_ci95"] = [round(float(x), 4) for x in np.percentile(values, [2.5, 97.5])]
        out[name]["bootstrap_ok"] = len(values)
    for name, within in (("plain", False), ("controls", False), ("continent_fe", True),
                         ("continent_fe_controls", True)):
        observed = abs(nb(specs[name], d)[0].params["s"])
        hits, done = 0, 0
        for _ in range(boot):
            p = d.copy()
            if within:
                p["s"] = p.groupby("continent").s.transform(lambda v: rng.permutation(v.values))
            else:
                p["s"] = rng.permutation(p.s.values)
            try:
                hits += abs(nb(specs[name], p)[0].params["s"]) >= observed
                done += 1
            except Exception:  # noqa: BLE001
                continue
        out[name]["permutation_p"] = round((hits + 1) / (done + 1), 4)
        out[name]["permutation"] = "within continent" if within else "across countries"
    return out


def b1_cities(c: pd.DataFrame) -> dict:
    return {"plain_gee": gee("unmarked ~ s", c), "continent_fe_gee": gee("unmarked ~ s + C(continent)", c),
            "continent_fe_controls_gee": gee(f"unmarked ~ s + {CONTROLS} + C(continent)",
                                             c.dropna(subset=["log_gdp", "urban_pct", "traffic_mortality"]))}


# ---------------------------------------------------------------- B2

def b2(t: pd.DataFrame, c: pd.DataFrame) -> dict:
    d = t.dropna(subset=["log_gdp", "urban_pct", "traffic_mortality"])
    out = {}
    for pred in ("s", "needs_share", "s_demand"):
        out[pred] = {"country": nb(f"unmarked ~ {pred}", t, term=pred)[1],
                     "country_controls": nb(f"unmarked ~ {pred} + {CONTROLS}", d, term=pred)[1],
                     "country_continent_fe_controls": nb(f"unmarked ~ {pred} + {CONTROLS} + C(continent)", d,
                                                         term=pred)[1],
                     "city_gee": gee(f"unmarked ~ {pred}", c.dropna(subset=[pred]), term=pred)}
        multi = c[c.groupby("country").locality.transform("size") > 1].dropna(subset=[pred])
        out[pred]["city_within_country"] = nb(f"unmarked ~ {pred} + C(country)", multi, term=pred)[1]
    return out


# ---------------------------------------------------------------- B3

def calibrate(s: pd.Series, var: pd.Series, centre: pd.Series) -> tuple[pd.Series, float, float]:
    """Regression calibration: shrink s towards centre by tau2 / (tau2 + var)."""
    dev = s - centre
    tau2 = max(float(dev.var() - var.mean()), 1e-6)
    lam = tau2 / (tau2 + var)
    return centre + lam * dev, tau2, float(tau2 / (tau2 + var.mean()))


def simex(fit_fn, d: pd.DataFrame, var: pd.Series, sims: int = 20, zetas=(0.5, 1.0, 1.5, 2.0), seed: int = SEED):
    rng = np.random.default_rng(seed)
    xs, ys = [0.0], [fit_fn(d)]
    for z in zetas:
        vals = []
        for _ in range(sims):
            noisy = d.assign(s=d.s + rng.normal(0, np.sqrt(z * var.values)))
            try:
                vals.append(fit_fn(noisy))
            except Exception:  # noqa: BLE001
                continue
        xs.append(z)
        ys.append(float(np.mean(vals)))
    coef = np.polyfit(xs, ys, 2)
    return float(np.polyval(coef, -1.0)), dict(zip(xs, ys))


def b3(t, c, segments, windows, boot: int = 500, simex_boot: int = 100) -> dict:
    out = {}
    rng = np.random.default_rng(SEED)
    # countries
    t = t.copy()
    t["var_s"] = t.country.map(sampling_variance(segments, windows, ["country"]))
    d = t.dropna(subset=["log_gdp", "urban_pct", "traffic_mortality"]).copy()

    def country_rc(dd, controls: bool):
        centre = (smf.ols(f"s ~ {CONTROLS}", dd).fit().fittedvalues if controls
                  else pd.Series(dd.s.mean(), index=dd.index))
        s_star, tau2, rel = calibrate(dd.s, dd.var_s, centre)
        f = smf.negativebinomial("unmarked ~ s" + (f" + {CONTROLS}" if controls else ""), dd.assign(s=s_star),
                                 exposure=dd.hours).fit(disp=0, maxiter=3000)
        return math.exp(0.1 * f.params["s"]), rel

    for controls in (False, True):
        name = "country_controls" if controls else "country"
        naive = nb("unmarked ~ s" + (f" + {CONTROLS}" if controls else ""), d)[1]
        point, rel = country_rc(d, controls)
        reps = []
        for _ in range(boot):
            try:
                reps.append(country_rc(d.iloc[rng.integers(0, len(d), len(d))], controls)[0])
            except Exception:  # noqa: BLE001
                continue

        def fit_fn(dd, controls=controls):
            f = smf.negativebinomial("unmarked ~ s" + (f" + {CONTROLS}" if controls else ""), dd,
                                     exposure=dd.hours).fit(disp=0, maxiter=3000)
            return float(f.params["s"])
        sx, path = simex(fit_fn, d, d.var_s)
        sreps = []
        for _ in range(simex_boot):
            b = d.iloc[rng.integers(0, len(d), len(d))]
            try:
                sreps.append(math.exp(0.1 * simex(fit_fn, b, b.var_s, sims=5)[0]))
            except Exception:  # noqa: BLE001
                continue
        out[name] = {"naive": naive, "reliability": round(rel, 3),
                     "regression_calibration": {"estimate": round(point, 4),
                                                "ci95_bootstrap": [round(float(x), 4)
                                                                   for x in np.percentile(reps, [2.5, 97.5])]},
                     "simex": {"estimate": round(math.exp(0.1 * sx), 4),
                               "ci95_bootstrap": [round(float(x), 4) for x in np.percentile(sreps, [2.5, 97.5])],
                               "bootstrap_ok": len(sreps)}}
    # cities
    keys = ["country", "locality"]
    var_city = sampling_variance(segments, windows, keys)
    c = c.copy()
    c["var_s"] = [var_city[(a, b)] for a, b in zip(c.country, c.locality)]
    naive = gee("unmarked ~ s", c)
    s_star, tau2, rel = calibrate(c.s, c.var_s, pd.Series(c.s.mean(), index=c.index))
    out["city_gee"] = {"naive": naive, "reliability": round(rel, 3),
                       "regression_calibration": gee("unmarked ~ s", c.assign(s=s_star))}
    # cities within country (the manuscript's within-country model)
    multi = c[c.groupby("country").locality.transform("size") > 1].copy()

    def within_fit(dd):
        f = smf.negativebinomial("unmarked ~ s + C(country)", dd, exposure=dd.hours).fit(disp=0, maxiter=3000)
        return float(f.params["s"])

    def within_rc(dd):
        centre = dd.groupby("country").s.transform("mean")
        k = dd.groupby("country").s.transform("size")
        dev = dd.s - centre
        tau2 = max(float((dev ** 2).sum() / (k - 1).groupby(dd.country).first().sum()
                         - (dd.var_s * (k - 1) / k).sum() / (k - 1).groupby(dd.country).first().sum()), 1e-6)
        lam = tau2 / (tau2 + dd.var_s)
        rel = float(tau2 / (tau2 + dd.var_s.mean()))
        return math.exp(0.1 * within_fit(dd.assign(s=centre + lam * dev))), rel

    naive_fit, naive = nb("unmarked ~ s + C(country)", multi)
    point, rel = within_rc(multi)
    countries = multi.country.unique()
    reps, sreps = [], []
    for i in range(boot):
        pick = rng.choice(countries, len(countries))
        b = pd.concat([multi[multi.country == k].assign(country=f"{k}_{j}") for j, k in enumerate(pick)])
        try:
            reps.append(within_rc(b)[0])
        except Exception:  # noqa: BLE001
            continue
        if i < simex_boot:
            try:
                sreps.append(math.exp(0.1 * simex(within_fit, b, b.var_s, sims=5)[0]))
            except Exception:  # noqa: BLE001
                pass
    sx, path = simex(within_fit, multi, multi.var_s)
    out["city_within_country"] = {
        "naive": naive, "cities": len(multi), "countries": int(multi.country.nunique()),
        "reliability_within": round(rel, 3),
        "regression_calibration": {"estimate": round(point, 4),
                                   "ci95_cluster_bootstrap": [round(float(x), 4)
                                                              for x in np.percentile(reps, [2.5, 97.5])],
                                   "p_bootstrap_le_1": round(float(np.mean(np.array(reps) <= 1)) * 2, 4)},
        "simex": {"estimate": round(math.exp(0.1 * sx), 4),
                  "ci95_cluster_bootstrap": [round(float(x), 4) for x in np.percentile(sreps, [2.5, 97.5])],
                  "bootstrap_ok": len(sreps),
                  "path": {str(k): round(math.exp(0.1 * v), 4) for k, v in path.items()}},
        "naive_cluster_bootstrap_ci95": None}
    out["criterion_within_country_excludes_1"] = bool(
        out["city_within_country"]["regression_calibration"]["ci95_cluster_bootstrap"][0] > 1)
    return out


def b3_segments(segments, windows) -> dict:
    seg = windows.groupby(["video_key", "country"]).agg(s=("no_facility", "mean"), n=("clip_id", "size")).reset_index()
    seg = seg.merge(segments[["video_key", "hours", "jaywalking"]], on="video_key")
    seg = seg[seg.n == 3]
    f = smf.negativebinomial("jaywalking ~ s + C(country)", seg, exposure=seg.hours).fit(disp=0, maxiter=3000)
    dev = seg.no_facility if False else seg.s - seg.groupby("country").s.transform("mean")
    w = windows[windows.video_key.isin(seg.video_key)]
    within = w.no_facility - w.groupby("country").no_facility.transform("mean")
    g = within.groupby(w.video_key)
    between, inside = 3 * g.mean().var(), g.var().mean()
    icc = (between - inside) / (between + 2 * inside)
    rel = 3 * icc / (1 + 2 * icc)
    naive = nb_term(f, "s", 0.1)
    lo, hi = f.conf_int().loc["s"]
    return {"segments": len(seg), "naive": naive, "icc_within_country": round(float(icc), 3),
            "reliability": round(float(rel), 3), "sd_within": round(float(dev.std()), 3),
            "corrected_ratio_per_10_points": round(math.exp(0.1 * f.params["s"] / rel), 4),
            "corrected_ci95": [round(math.exp(0.1 * lo / rel), 4), round(math.exp(0.1 * hi / rel), 4)],
            "note": "simple attenuation correction b / reliability; the P value does not change"}


# ---------------------------------------------------------------- B4, B5

def b4(t: pd.DataFrame) -> dict:
    d = t.dropna(subset=["log_gdp", "urban_pct", "traffic_mortality"])
    out = {}
    for y in ("unmarked", "marked", "judged", "rejected", "detected", "tracked"):
        out[y] = {"plain": nb(f"{y} ~ s", t)[1], "controls": nb(f"{y} ~ s + {CONTROLS}", d)[1]}
    return out


def b5(t: pd.DataFrame) -> dict:
    d = t.dropna(subset=["log_gdp", "urban_pct", "traffic_mortality"])
    out = {}
    for name, sub in (("without_capital_first", d[~d.country.isin(CAPITALS_FIRST)]),
                      ("without_under_50h", d[d.hours >= 50]),
                      ("without_both", d[(~d.country.isin(CAPITALS_FIRST)) & (d.hours >= 50)])):
        out[name] = {"n": len(sub), "plain": nb("unmarked ~ s", sub)[1],
                     "controls": nb(f"unmarked ~ s + {CONTROLS}", sub)[1]}
    out["with_high_fps_share"] = {"plain": nb("unmarked ~ s + high_fps", d)[1],
                                  "controls": nb(f"unmarked ~ s + high_fps + {CONTROLS}", d)[1],
                                  "high_fps_term_controls": nb(f"unmarked ~ s + high_fps + {CONTROLS}", d,
                                                               term="high_fps")[1]}
    out["with_high_fps_share"]["high_fps_term_controls"]["note"] = "ratio per 10 points of hours at >= 48 fps"
    return out


# ---------------------------------------------------------------- B6

def b6(t: pd.DataFrame) -> dict:
    d = t.dropna(subset=["log_gdp", "urban_pct", "traffic_mortality"]).copy()
    d["log_rate"] = np.log((d.unmarked + 0.5) / d.hours)
    out = {}
    for name, formula in (("plain", "log_rate ~ s"), ("controls", f"log_rate ~ s + {CONTROLS}")):
        f = smf.ols(formula, d).fit()
        tval, df = float(f.tvalues["s"]), float(f.df_resid)
        fq = abs(tval) / math.sqrt(df)
        rv = 0.5 * (math.sqrt(fq ** 4 + 4 * fq ** 2) - fq ** 2)
        tcrit = stats.t.ppf(0.975, df - 1)
        fa = fq - tcrit / math.sqrt(df - 1)
        rv_a = 0.5 * (math.sqrt(fa ** 4 + 4 * fa ** 2) - fa ** 2) if fa > 0 else 0.0
        entry = {"n": int(f.nobs), "t": round(tval, 3), "partial_r2_s": round(tval ** 2 / (tval ** 2 + df), 3),
                 "robustness_value_q1": round(rv, 3), "robustness_value_q1_alpha05": round(rv_a, 3),
                 "ratio_per_10_points": round(math.exp(0.1 * f.params["s"]), 3)}
        if name == "controls":
            tg = float(f.tvalues["log_gdp"])
            entry["benchmark_partial_r2_log_gdp_with_outcome"] = round(tg ** 2 / (tg ** 2 + df), 3)
            fx = smf.ols(f"s ~ {CONTROLS}", d).fit()
            tx = float(fx.tvalues["log_gdp"])
            entry["benchmark_partial_r2_log_gdp_with_s"] = round(tx ** 2 / (tx ** 2 + fx.df_resid), 3)
        out[f"ols_{name}"] = entry
    for name, formula in (("plain", "unmarked ~ s"), ("controls", f"unmarked ~ s + {CONTROLS}")):
        fit, term = nb(formula, d)
        iqr = float(d.s.quantile(0.75) - d.s.quantile(0.25))
        rr = math.exp(fit.params["s"] * iqr)
        rr_lo = math.exp(fit.conf_int().loc["s"][0] * iqr)
        e = lambda r: r + math.sqrt(r * (r - 1)) if r > 1 else 1.0  # noqa: E731
        out[f"evalue_{name}"] = {"rr_per_10_points": term["estimate"],
                                 "evalue_per_10_points": round(e(term["estimate"]), 3),
                                 "evalue_ci_bound_per_10_points": round(e(term["ci95"][0]), 3),
                                 "iqr_of_s": round(iqr, 3), "rr_per_iqr": round(rr, 3),
                                 "evalue_per_iqr": round(e(rr), 3), "evalue_ci_bound_per_iqr": round(e(rr_lo), 3),
                                 "note": "E-value, rate ratio treated as a risk ratio (VanderWeele and Ding 2017)"}
    return out


# ---------------------------------------------------------------- B7

def b7(tables: dict) -> pd.DataFrame:
    rows = []
    controls = {"none": "", "gdp": " + log_gdp", "gdp_urban_deaths": f" + {CONTROLS}",
                "gdp_urban_deaths_continent": f" + {CONTROLS} + C(continent)"}
    for model, t in tables.items():
        t = t.dropna(subset=["log_gdp", "urban_pct", "traffic_mortality"])
        top3 = list(t.sort_values("rate", ascending=False).country[:3])
        samples = {"all": t, "no_capital_first": t[~t.country.isin(CAPITALS_FIRST)], "at_least_50h": t[t.hours >= 50],
                   "no_top3_rate": t[~t.country.isin(top3)]}
        for (exp_name, (ctrl, cform), (sname, sub), pred) in itertools.product(
                ("hours", "tracked", "detected"), controls.items(), samples.items(), ("s", "needs_share", "s_demand")):
            sub = sub[sub[exp_name] > 0].dropna(subset=[pred])
            try:
                _, term = nb(f"unmarked ~ {pred}{cform}", sub, exposure=exp_name, term=pred)
            except Exception as error:  # noqa: BLE001
                term = {"estimate": np.nan, "ci95": [np.nan, np.nan], "p": np.nan, "n": len(sub), "error": str(error)}
            rows.append({"audit_model": model, "exposure": exp_name, "controls": ctrl, "sample": sname,
                         "predictor": pred, "ratio_per_10_points": term["estimate"], "low": term["ci95"][0],
                         "high": term["ci95"][1], "p": term["p"], "n": term["n"]})
    return pd.DataFrame(rows)


def plot_curve(curve: pd.DataFrame, out_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import plotly.graph_objects as go
    c = curve.dropna(subset=["ratio_per_10_points"]).sort_values("ratio_per_10_points").reset_index(drop=True)
    colours = {"qwen": "#2a6fdb", "gemma": "#d9822b"}
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for model, g in c.groupby("audit_model"):
        yerr = [g.ratio_per_10_points - g.low, g.high - g.ratio_per_10_points]
        ax.errorbar(g.index, g.ratio_per_10_points, yerr=yerr,
                    fmt="o", ms=2.5, lw=0.6, color=colours[model], label=f"{model} audit")
    ax.axhline(1, color="black", lw=0.8)
    ax.set_yscale("log")
    ax.set_xlabel(f"specification (sorted; {len(c)} in all)")
    ax.set_ylabel("ratio per 10 points (95% CI)")
    ax.legend(frameon=False)
    fig.tight_layout()
    save_matplotlib(fig, out_dir / "B7_specification_curve.png", dpi=160)
    figure = go.Figure()
    for model, g in c.groupby("audit_model"):
        text = g.apply(lambda r: f"{r.exposure} | {r.controls} | {r['sample']} | {r.predictor} | n={r.n}", axis=1)
        figure.add_trace(go.Scatter(x=g.index, y=g.ratio_per_10_points, mode="markers", name=f"{model} audit",
                                    marker={"color": colours[model], "size": 5}, text=text,
                                    error_y={"type": "data", "symmetric": False,
                                             "array": g.high - g.ratio_per_10_points,
                                             "arrayminus": g.ratio_per_10_points - g.low, "thickness": 0.6}))
    figure.add_hline(y=1)
    figure.update_yaxes(type="log", title="ratio per 10 points (95% CI)")
    figure.update_xaxes(title="specification (sorted)")
    figure.write_html(out_dir / "B7_specification_curve.html", include_plotlyjs=True)


# ---------------------------------------------------------------- B8

def b8(t: pd.DataFrame, boot: int = 1000) -> dict:
    d = t.dropna(subset=["log_gdp", "urban_pct", "traffic_mortality"])
    out = {}
    rng = np.random.default_rng(SEED)
    for name, formula in (("plain", "unmarked ~ s"), ("controls", f"unmarked ~ s + {CONTROLS}")):
        def effect(dd):
            fit = smf.negativebinomial(formula, dd, exposure=dd.hours).fit(disp=0, maxiter=3000)
            q = dd.s.quantile(0.25)
            base = fit.predict(dd, exposure=dd.hours)
            cf = fit.predict(dd.assign(s=np.minimum(dd.s, q)), exposure=dd.hours)
            return float(cf.sum() / base.sum()), float(q), float(base.sum() - cf.sum())
        ratio, q, fewer = effect(d)
        reps = []
        for _ in range(boot):
            try:
                reps.append(effect(d.iloc[rng.integers(0, len(d), len(d))])[0])
            except Exception:  # noqa: BLE001
                continue
        out[name] = {"n": len(d), "best_quartile_s": round(q, 3), "predicted_share_remaining": round(ratio, 3),
                     "ci95_bootstrap": [round(float(x), 3) for x in np.percentile(reps, [2.5, 97.5])],
                     "predicted_fewer_unmarked_in_sample": round(fewer, 0),
                     "note": "association: predicted unmarked crossings with s capped at the best quartile"}
    return out


# ---------------------------------------------------------------- main

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--windows", type=Path, default=Path("results/audit_windows.csv"))
    parser.add_argument("--summaries", nargs="+", type=Path,
                        default=sorted(Path("paper_data/stats").glob("summary_*.json")))
    parser.add_argument("--mapping", type=Path, default=Path("mapping.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("work/countries"))
    parser.add_argument("--parts", nargs="+", default=["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8"])
    arguments = parser.parse_args()
    out_dir = arguments.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    segments = load_segments(arguments.summaries)
    info = country_info()
    info["income3"] = pd.qcut(info.log_gdp, 3, labels=["low", "mid", "high"]).astype(str)
    fps = pd.read_csv(out_dir / "segment_fps.csv").set_index("video_key").fps
    segments["high_fps_hours"] = segments.hours * (segments.video_key.map(fps).fillna(30) >= 48)
    high = segments.groupby("country").high_fps_hours.sum() / segments.groupby("country").hours.sum()
    mapping = pd.read_csv(arguments.mapping, usecols=["country", "locality", "population_locality"])
    mapping = mapping.groupby(["country", "locality"]).first().reset_index()
    out_path = out_dir / "street_robustness.json"
    report = json.loads(out_path.read_text()) if out_path.is_file() else {}
    tables = {}
    for model in MODELS:
        windows = load_windows(arguments.windows, model)
        t = unit_table(segments, windows, ["country"]).merge(info, on="country", how="left")
        t["high_fps"] = t.country.map(high)
        c = unit_table(segments, windows, ["country", "locality"]).merge(info, on="country", how="left")
        c = c[c.windows >= 9].merge(mapping, on=["country", "locality"], how="left")
        tables[model] = t
        r = report.get(model, {})
        r["base"] = {"country": nb("unmarked ~ s", t)[1], "city_gee": gee("unmarked ~ s", c)}
        steps = {"B1": lambda: {"country": b1(t), "city": b1_cities(c)}, "B2": lambda: b2(t, c),
                 "B3": lambda: {**b3(t, c, segments, windows), "segments": b3_segments(segments, windows)},
                 "B4": lambda: b4(t), "B5": lambda: b5(t), "B6": lambda: b6(t), "B8": lambda: b8(t)}
        for part, fn in steps.items():
            if part in arguments.parts:
                r[part] = fn()
                print(model, part, "done", flush=True)
        report[model] = r
        out_path.write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    if "B7" in arguments.parts:
        curve = b7(tables)
        curve.to_csv(out_dir / "B7_specification_curve.csv", index=False)
        ok = curve.dropna(subset=["low"])
        report["B7"] = {"specifications": len(curve), "fitted": len(ok),
                        "share_ci_above_1": round(float((ok.low > 1).mean()), 3),
                        "share_point_above_1": round(float((ok.ratio_per_10_points > 1).mean()), 3),
                        "median_ratio": round(float(ok.ratio_per_10_points.median()), 3),
                        "range": [round(float(ok.ratio_per_10_points.min()), 3),
                                  round(float(ok.ratio_per_10_points.max()), 3)],
                        "by_model_share_ci_above_1": ok.groupby("audit_model").apply(
                            lambda g: round(float((g.low > 1).mean()), 3)).to_dict(),
                        "by_predictor_share_ci_above_1": ok.groupby("predictor").apply(
                            lambda g: round(float((g.low > 1).mean()), 3)).to_dict(),
                        "by_controls_share_ci_above_1": ok.groupby("controls").apply(
                            lambda g: round(float((g.low > 1).mean()), 3)).to_dict(),
                        "by_exposure_share_ci_above_1": ok.groupby("exposure").apply(
                            lambda g: round(float((g.low > 1).mean()), 3)).to_dict(),
                        "failing": ok[ok.low <= 1].drop(columns=["p"]).to_dict("records")}
        plot_curve(curve, out_dir)
        out_path.write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.get("B7", {}).items() if k != "failing"}, indent=1))


if __name__ == "__main__":
    main()
