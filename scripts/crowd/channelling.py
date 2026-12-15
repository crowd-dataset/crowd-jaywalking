"""Channelling: do pedestrians use crossing facilities more than their availability predicts?

The unmarked share of crossings u is compared with the audited share of random windows without a crossing facility
s. If people crossed at random moments of the footage, u would equal s; channelling to facilities makes u < s.
psi = odds(crossing at a facility) / odds(facility in view) = [(1 - u) / u] / [(1 - s) / s], Haldane-corrected
(0.5 added to the four counts: crossings at a marking c, unmarked crossings j, audit windows with a facility,
windows without). Counts c and j are stage 2's labels per counted segment (paper_data/stats/summary_*.json); the
audit is the 10-s windows of results/audit_windows.csv, answered by each audit model.

  A1 per country (and per city, A5) u, s, psi with 4,000 bootstrap resamples of segments (seed 0), and the same
     with availability from windows where the audit sees crossing demand only.
  A2 null benchmarks: u = s per country; negative binomial of j on log s (exposure hours; and exposure c + j,
     where random crossing means slope 1 and intercept 0); quasi-binomial logit u on logit s; OLS log-log.
  A3 what goes with psi: Spearman with the audited share, log GDP, trust, legal status, enforcement (bootstrap
     over countries and segments); weighted regression of log psi; a split-half check (s and psi from disjoint
     halves of the windows, so shared audit noise cannot make the correlation).
  A4 misclassification: false "at a marking" rate f, audit misses m (a facility coded none), and a lower recall of
     unmarked crossings r; the values that bring psi to 1; countries that fail at f = 10%; a probabilistic bias
     analysis.
  A5 the same per city, and the psi-s relation within countries.
  A6 all judged crossings (at a marking and unmarked) that start within 0, 5, 15, 30 s of an audit window, window
     with a facility against without, country fixed effects, errors clustered by segment (audit label only).
  G0 for each unmarked crossing: a crossing at a marking within 10, 20, 30, 60 s in the same segment, and the audit
     label of windows within 30 s, against 20 random moments per crossing in the same segment.

    uv run --no-project -p 3.12 --with 'pandas>=3' --with statsmodels --with scipy --with matplotlib --with plotly \
        python scripts/crowd/channelling.py --output-dir work/countries   (--parts plot: figure only)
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

from audit_analysis import read_answers, segments_table  # noqa: E402
from exclusions import drop_excluded, load_results, read_windows  # noqa: E402
from figure_files import save_matplotlib  # noqa: E402

HOME = Path.home() / "crowd-jaywalking-results"
MODELS = {"qwen": HOME / "audit/qwen/answers/qwen3.8-27b", "gemma": HOME / "audit/gemma/gemma4-31b"}
CAPITALS_FIRST = ["Bangladesh", "China", "Denmark", "France", "Japan", "Sweden"]
SEED, BOOT = 0, 4000


# ---------------------------------------------------------------- data

def load_segments(summaries: list[Path]) -> pd.DataFrame:
    return segments_table(summaries)


def load_windows(windows_csv: Path, model: str) -> pd.DataFrame:
    w = read_answers(read_windows(windows_csv), MODELS[model])
    w["no_facility"] = w.no_facility.astype(int)
    w["demand"] = w.demand.astype(int)
    w["needs_crossing"] = w.needs_crossing.astype(int)
    return w


def country_info(mapping: Path = Path("mapping.csv"), controls: Path = Path("docs/country_controls.csv"),
                 trust: Path = Path("docs/trust_by_country.csv"),
                 rules: Path = Path("configs/jaywalking_rules.json")) -> pd.DataFrame:
    info = pd.read_csv(controls)
    info["log_gdp"] = np.log(info.gdp_pc_ppp)
    info = info.merge(pd.read_csv(trust)[["country", "trust_pct"]], on="country", how="left")
    m = pd.read_csv(mapping, usecols=["country", "continent", "iso3"])
    info["continent"] = info.country.map(m.groupby("country").continent.agg(lambda x: x.value_counts().index[0]))
    info["iso3"] = info.country.map(m.drop_duplicates("country").set_index("country").iso3)
    r = json.loads(rules.read_text(encoding="utf-8"))["countries"]
    info["illegal"] = info.iso3.map(lambda c: float(r[c]["legal_status"] == "ILLEGAL") if c in r else np.nan)
    info["enforced"] = info.iso3.map(
        lambda c: float(r[c]["enforcement"] in ("Strict", "Moderate")) if c in r else np.nan)
    return info


def unit_table(segments: pd.DataFrame, windows: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Counts per country or city: crossings from all counted segments, audit windows from the audited ones."""
    a = windows.groupby(keys).agg(windows=("clip_id", "size"), none=("no_facility", "sum"),
                                  demand_windows=("demand", "sum"), needs=("needs_crossing", "sum"),
                                  wide_road=("wide_road", "mean"), urban=("urban", "mean"),
                                  transit=("transit", "mean"), motorway=("motorway", "mean")).reset_index()
    c = segments.groupby(keys).agg(segments=("video_key", "size"), hours=("hours", "sum"),
                                   unmarked=("jaywalking", "sum"), marked=("compliant", "sum"),
                                   rejected=("rejected", "sum"), detected=("detected", "sum"),
                                   tracked=("tracked", "sum")).reset_index()
    t = a.merge(c, on=keys)
    t["judged"] = t.unmarked + t.marked
    t["s"] = t.none / t.windows
    t["s_demand"] = t.needs / t.demand_windows.replace(0, np.nan)
    t["needs_share"] = t.needs / t.windows
    t["u"] = t.unmarked / t.judged.replace(0, np.nan)
    t["rate"] = t.unmarked / t.hours
    t["psi"] = psi(t.marked, t.unmarked, t.windows - t.none, t.none)
    t["psi_demand"] = psi(t.marked, t.unmarked, t.demand_windows - t.needs, t.needs)
    return t


def psi(marked, unmarked, with_facility, without):
    """Haldane-corrected selection odds ratio."""
    return ((marked + 0.5) / (unmarked + 0.5)) / ((with_facility + 0.5) / (without + 0.5))


def segment_arrays(segments: pd.DataFrame, windows: pd.DataFrame, unit_keys: list[str]) -> dict:
    """{unit: array (segments x 6) of marked, unmarked, windows, none, demand windows, needs}."""
    w = windows.groupby("video_key").agg(n=("clip_id", "size"), none=("no_facility", "sum"),
                                         dem=("demand", "sum"), needs=("needs_crossing", "sum"))
    s = segments.set_index("video_key").join(w).fillna({"n": 0, "none": 0, "dem": 0, "needs": 0})
    cols = ["compliant", "jaywalking", "n", "none", "dem", "needs"]
    return {k if len(unit_keys) > 1 else k[0]: g[cols].to_numpy(float)
            for k, g in s.reset_index().groupby(unit_keys)}


def bootstrap_units(arrays: dict, boot: int = BOOT, seed: int = SEED) -> dict:
    """{unit: array (boot x 6) of resampled totals}, resampling the unit's segments."""
    rng = np.random.default_rng(seed)
    out = {}
    for unit in sorted(arrays):
        x = arrays[unit]
        weights = rng.multinomial(len(x), np.full(len(x), 1 / len(x)), size=boot)
        out[unit] = weights @ x
    return out


def boot_measures(totals: np.ndarray) -> dict:
    c, j, n, none, dem, needs = totals.T
    with np.errstate(divide="ignore", invalid="ignore"):
        return {"u": j / (c + j), "s": none / n, "psi": psi(c, j, n - none, none),
                "psi_demand": psi(c, j, dem - needs, needs), "s_demand": needs / dem}


def ci(values: np.ndarray) -> list:
    v = values[np.isfinite(values)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else [np.nan, np.nan]


def boot_p_above_one(values: np.ndarray) -> float:
    """Two-sided bootstrap P for psi = 1."""
    v = values[np.isfinite(values)]
    return float(min(1.0, 2 * min((v <= 1).mean(), (v >= 1).mean()) + 1 / len(v)))


def nb_term(fit, term: str, scale: float = 1.0) -> dict:
    low, high = fit.conf_int().loc[term]
    return {"estimate": round(math.exp(fit.params[term] * scale), 4),
            "ci95": [round(math.exp(low * scale), 4), round(math.exp(high * scale), 4)],
            "p": float(f"{fit.pvalues[term]:.4g}"), "n": int(fit.nobs)}


def segment_fps(pickle_path: Path, cache: Path) -> pd.Series:
    """fps per segment from the run details (cached as csv)."""
    if cache.is_file():
        return pd.read_csv(cache).set_index("video_key").fps
    results = load_results(pickle_path)
    fps = pd.Series({key[2]: detail["fps"] for key, detail in results["details"].items()}, name="fps")
    fps.index.name = "video_key"
    cache.parent.mkdir(parents=True, exist_ok=True)
    fps.reset_index().to_csv(cache, index=False)
    return fps


def load_crossings(release: Path, fps: pd.Series) -> pd.DataFrame:
    """Per-crossing rows of the counted runs (release crossings.csv) with their start second in the video."""
    columns = ["video_key", "country", "person_id", "start_second", "end_second", "transition_start_frame",
               "jaywalking_label", "track_start_frame", "track_end_frame"]
    x = drop_excluded(pd.read_csv(release / "crossings.csv", usecols=columns))
    x["fps"] = x.video_key.map(fps).fillna(30.0)
    x["second"] = x.start_second + x.transition_start_frame / x.fps
    return x


# ---------------------------------------------------------------- A1, A5

def per_unit(segments, windows, keys, boot=BOOT) -> pd.DataFrame:
    table = unit_table(segments, windows, keys)
    totals = bootstrap_units(segment_arrays(segments, windows, keys), boot)
    rows = []
    for row in table.itertuples():
        unit = tuple(getattr(row, k) for k in keys) if len(keys) > 1 else getattr(row, keys[0])
        m = boot_measures(totals[unit])
        entry = {"u_ci": ci(m["u"]), "s_ci": ci(m["s"]), "psi_ci": ci(m["psi"]), "psi_p": boot_p_above_one(m["psi"]),
                 "psi_demand_ci": ci(m["psi_demand"]), "s_minus_u_ci": ci(m["s"] - m["u"]),
                 "log_psi_var": float(np.nanvar(np.log(m["psi"])))}
        rows.append({**{k: getattr(row, k) for k in keys}, **entry})
    extra = pd.DataFrame(rows)
    for name in ("u_ci", "s_ci", "psi_ci", "psi_demand_ci", "s_minus_u_ci"):
        extra[name.replace("_ci", "_low")] = extra[name].map(lambda v: v[0])
        extra[name.replace("_ci", "_high")] = extra[name].map(lambda v: v[1])
    extra = extra.drop(columns=["u_ci", "s_ci", "psi_ci", "psi_demand_ci", "s_minus_u_ci"])
    return table.merge(extra, on=keys), totals


def a1_summary(t: pd.DataFrame, min_judged: int = 30) -> dict:
    big = t[t.judged >= min_judged]
    return {"countries": len(t), "countries_with_30_judged": len(big),
            "u_below_s": int((t.u < t.s).sum()),
            "u_below_s_interval_excludes_0": int((t.s_minus_u_low > 0).sum()),
            "psi_median": round(float(t.psi.median()), 2),
            "psi_range": [round(float(t.psi.min()), 2), round(float(t.psi.max()), 2)],
            "psi_min_country": t.loc[t.psi.idxmin(), "country"], "psi_max_country": t.loc[t.psi.idxmax(), "country"],
            "psi_above_1_with_interval_30_judged": int((big.psi_low > 1).sum()),
            "share_psi_interval_above_1_30_judged": round(float((big.psi_low > 1).mean()), 3),
            "failing_30_judged": big.loc[big.psi_low <= 1, "country"].tolist(),
            "demand_psi_median": round(float(t.psi_demand.median()), 2),
            "demand_psi_interval_above_1_30_judged": int((big.psi_demand_low > 1).sum()),
            "criterion_90pct_met": bool((big.psi_low > 1).mean() >= 0.9)}


# ---------------------------------------------------------------- A2

def a2_nulls(t: pd.DataFrame, boot: int = BOOT) -> dict:
    d = t[(t.s > 0) & (t.s < 1)].copy()
    d["log_s"] = np.log(d.s)
    d["logit_s"] = np.log(d.s / (1 - d.s))
    d["log_rate"] = np.log((d.unmarked + 0.5) / d.hours)
    out = {"n": len(d)}
    f = smf.negativebinomial("unmarked ~ log_s", d, exposure=d.hours).fit(disp=0, maxiter=2000)
    lo, hi = f.conf_int().loc["log_s"]
    z1 = (f.params["log_s"] - 1) / f.bse["log_s"]
    out["nb_exposure_hours_slope_log_s"] = {"slope": round(f.params["log_s"], 3), "ci95": [round(lo, 3), round(hi, 3)],
                                            "p_slope_eq_1": float(stats.norm.sf(abs(z1)) * 2)}
    dj = d[d.judged > 0]
    f = smf.negativebinomial("unmarked ~ log_s", dj, exposure=dj.judged).fit(disp=0, maxiter=2000)
    lo, hi = f.conf_int().loc["log_s"]
    ilo, ihi = f.conf_int().loc["Intercept"]
    out["nb_exposure_judged"] = {
        "slope": round(f.params["log_s"], 3), "ci95": [round(lo, 3), round(hi, 3)],
        "intercept": round(f.params["Intercept"], 3), "intercept_ci95": [round(ilo, 3), round(ihi, 3)],
        "p_slope_eq_1": float(stats.norm.sf(abs((f.params["log_s"] - 1) / f.bse["log_s"])) * 2),
        "ratio_at_s_eq_1": round(math.exp(f.params["Intercept"]), 4), "n": len(dj)}
    g = smf.glm("u ~ logit_s", dj, family=sm.families.Binomial(), var_weights=dj.judged).fit(scale="X2")
    lo, hi = g.conf_int().loc["logit_s"]
    ilo, ihi = g.conf_int().loc["Intercept"]
    out["quasi_binomial_logit_u_on_logit_s"] = {
        "slope": round(g.params["logit_s"], 3), "ci95": [round(lo, 3), round(hi, 3)],
        "intercept": round(g.params["Intercept"], 3), "intercept_ci95": [round(ilo, 3), round(ihi, 3)],
        "p_slope_eq_1": float(stats.norm.sf(abs((g.params["logit_s"] - 1) / g.bse["logit_s"])) * 2),
        "psi_at_s_half": round(math.exp(-g.params["Intercept"]), 2), "n": len(dj)}
    ols = smf.ols("log_rate ~ log_s", d).fit(cov_type="HC3")
    z1 = (ols.params["log_s"] - 1) / ols.bse["log_s"]
    lo, hi = ols.conf_int().loc["log_s"]
    rng = np.random.default_rng(SEED)
    slopes = []
    for _ in range(boot):
        b = d.iloc[rng.integers(0, len(d), len(d))]
        slopes.append(np.polyfit(b.log_s, b.log_rate, 1)[0])
    out["ols_log_rate_on_log_s"] = {"slope": round(ols.params["log_s"], 3), "ci95_hc3": [round(lo, 3), round(hi, 3)],
                                    "ci95_country_bootstrap": [round(x, 3) for x in ci(np.array(slopes))],
                                    "p_slope_eq_1": float(stats.norm.sf(abs(z1)) * 2)}
    return out


def a2_decomposition(t: pd.DataFrame, boot: int = 1000) -> dict:
    """How much of the country ratio per 10 points of s is arithmetic.

    log(unmarked / hours) = log(judged / hours) + log(u). The observed negative binomial ratio per 10 points (exposure
    hours) is compared with the same model fitted to pseudo-counts that keep each country's judged crossings and
    replace u by (a) s itself (random crossing, psi = 1) and (b) the u implied by the median psi held constant
    (channelling of the same strength everywhere). Both are pure arithmetic given the audit; the rest is behaviour
    (psi changing with s) and the judged crossing rate changing with s.
    """
    def fit_ratio(d, y):
        f = smf.negativebinomial(f"{y} ~ s", d, exposure=d.hours).fit(disp=0, maxiter=2000)
        return math.exp(0.1 * f.params["s"])

    def all_ratios(d):
        med = float(np.median(d.psi))
        d = d.assign(random=d.judged * d.s, constant=d.judged * d.s / (d.s + med * (1 - d.s)))
        return {"observed": fit_ratio(d, "unmarked"), "judged_rate": fit_ratio(d, "judged"),
                "random_crossing": fit_ratio(d, "random"), "constant_psi": fit_ratio(d, "constant")}

    point = all_ratios(t)
    rng = np.random.default_rng(SEED)
    reps = []
    for _ in range(boot):
        try:
            reps.append(all_ratios(t.iloc[rng.integers(0, len(t), len(t))]))
        except Exception:  # noqa: BLE001
            continue
    reps = pd.DataFrame(reps)
    out = {"n": len(t), "median_psi": round(float(t.psi.median()), 2)}
    for k, v in point.items():
        out[f"ratio_per_10_points_{k}"] = {"estimate": round(v, 3), "ci95": [round(x, 3) for x in ci(reps[k].values)]}
    for k in ("random_crossing", "constant_psi"):
        share = np.log(reps[k]) / np.log(reps.observed)
        out[f"share_of_log_ratio_{k}"] = {"estimate": round(math.log(point[k]) / math.log(point["observed"]), 3),
                                          "ci95": [round(x, 3) for x in ci(share.values)]}
    out["bootstrap_replicates"] = len(reps)
    return out


# ---------------------------------------------------------------- A3

def nested_spearman(t: pd.DataFrame, totals: dict, column: str, measure: str = "psi", boot: int = BOOT) -> dict:
    """Spearman of the unit's psi with a column; interval from resampling countries and each one's segments."""
    d = t.dropna(subset=[column]).reset_index(drop=True)
    rho, p = stats.spearmanr(d[measure], d[column])
    units = list(d.country)
    reps = np.column_stack([boot_measures(totals[u])[measure] for u in units])  # boot x units
    x = d[column].to_numpy(float)
    if column == "s":
        x_reps = np.column_stack([boot_measures(totals[u])["s"] for u in units])
    rng = np.random.default_rng(SEED + 1)
    values = []
    for b in range(boot):
        idx = rng.integers(0, len(d), len(d))
        xx = x_reps[b, idx] if column == "s" else x[idx]
        values.append(stats.spearmanr(reps[b, idx], xx)[0])
    return {"n": len(d), "rho": round(float(rho), 3), "p": float(f"{p:.4g}"),
            "ci95": [round(v, 3) for v in ci(np.array(values))]}


def split_half(segments: pd.DataFrame, windows: pd.DataFrame, keys: list[str], seeds: int = 50) -> dict:
    """psi from one random half of the windows, s from the other half; Spearman, averaged over random splits."""
    rhos = []
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        half = rng.random(len(windows)) < 0.5
        ta = unit_table(segments, windows[half], keys)
        tb = unit_table(segments, windows[~half], keys)
        m = ta[keys + ["s"]].merge(tb[keys + ["psi"]], on=keys)
        m2 = tb[keys + ["s"]].merge(ta[keys + ["psi"]], on=keys)
        rhos.append((stats.spearmanr(m.psi, m.s)[0] + stats.spearmanr(m2.psi, m2.s)[0]) / 2)
    return {"splits": seeds, "rho_mean": round(float(np.mean(rhos)), 3),
            "rho_range": [round(float(np.min(rhos)), 3), round(float(np.max(rhos)), 3)]}


def a3_predictors(t: pd.DataFrame, totals: dict) -> dict:
    columns = ("s", "log_gdp", "trust_pct", "illegal", "enforced")
    out = {"spearman": {c: nested_spearman(t, totals, c) for c in columns}}
    d = t.dropna(subset=["log_gdp"]).copy()
    d["log_psi"] = np.log(d.psi)
    d["w"] = 1 / d.log_psi_var
    z = lambda v: (v - v.mean()) / v.std()  # noqa: E731
    for col in ("s", "log_gdp", "trust_pct", "urban_pct", "traffic_mortality"):
        d[f"z_{col}"] = z(d[col])
    reg = {}
    for name, formula in (("s", "log_psi ~ z_s"), ("log_gdp", "log_psi ~ z_log_gdp"),
                          ("s_and_log_gdp", "log_psi ~ z_s + z_log_gdp"),
                          ("s_gdp_trust", "log_psi ~ z_s + z_log_gdp + z_trust_pct"),
                          ("s_gdp_illegal_enforced", "log_psi ~ z_s + z_log_gdp + illegal + enforced")):
        dd = d.dropna(subset=[v for v in ("trust_pct", "illegal", "enforced") if v in formula])
        f = smf.wls(formula, dd, weights=dd.w).fit(cov_type="HC3")
        reg[name] = {"n": int(f.nobs), **{v: {"psi_ratio": round(math.exp(f.params[v]), 3),
                                              "ci95": [round(math.exp(x), 3) for x in f.conf_int().loc[v]],
                                              "p": float(f"{f.pvalues[v]:.4g}")}
                                          for v in f.params.index if v != "Intercept"}}
    out["weighted_regression_log_psi_per_sd"] = reg
    return out


# ---------------------------------------------------------------- A4

def a4_misclassification(t: pd.DataFrame, totals: dict, boot: int = BOOT) -> dict:
    d = t.copy()
    d["f_star"] = (d.s * d.judged - d.unmarked) / d.marked
    d["m_star"] = 1 - d.u / d.s
    d["r_star"] = d.psi

    def corrected(tot, f, m, r):
        c, j, n, none = tot[..., 0], tot[..., 1], tot[..., 2], tot[..., 3]
        j2 = (j + f * c) * r
        c2 = (1 - f) * c
        none2 = none * (1 - m)
        return psi(c2, j2, n - none2, none2)

    scen = {}
    for name, (f, m, r) in {"f10": (0.1, 0, 1), "f20": (0.2, 0, 1), "m10": (0, 0.1, 1), "f10_m10": (0.1, 0.1, 1),
                            "f10_m10_r1.5": (0.1, 0.1, 1.5), "f20_m20_r1.5": (0.2, 0.2, 1.5)}.items():
        lows, points = {}, {}
        for row in d.itertuples():
            lows[row.country] = ci(corrected(totals[row.country], f, m, r))[0]
            points[row.country] = float(corrected(np.array([row.marked, row.unmarked, row.windows, row.none]),
                                                  f, m, r))
        big = d[d.judged >= 30].country
        scen[name] = {"f": f, "m": m, "recall_ratio": r,
                      "psi_point_le_1": sorted(c for c in d.country if points[c] <= 1),
                      "interval_includes_1_30_judged": sorted(c for c in big if lows[c] <= 1),
                      "survive_30_judged": int(sum(lows[c] > 1 for c in big)), "of": len(big),
                      "median_psi": round(float(np.median(list(points.values()))), 2)}
    rng = np.random.default_rng(SEED + 2)
    pba = {}
    for kind in ("systematic", "per_country"):
        lows, meds = [], []
        n_units = len(d)
        if kind == "systematic":
            f = np.repeat(rng.uniform(0, 0.2, boot)[:, None], n_units, 1)
            m = np.repeat(rng.uniform(0, 0.2, boot)[:, None], n_units, 1)
            r = np.repeat(rng.uniform(1, 1.5, boot)[:, None], n_units, 1)
        else:
            f, m, r = rng.uniform(0, 0.2, (boot, n_units)), rng.uniform(0, 0.2, (boot, n_units)), \
                rng.uniform(1, 1.5, (boot, n_units))
        survive = 0
        big = 0
        for i, row in enumerate(d.itertuples()):
            v = corrected(totals[row.country], f[:, i], m[:, i], r[:, i])
            lo = ci(v)[0]
            lows.append(lo)
            meds.append(float(np.nanmedian(v)))
            if row.judged >= 30:
                big += 1
                survive += lo > 1
        pba[kind] = {"f": "U(0, 0.2)", "m": "U(0, 0.2)", "recall_ratio": "U(1, 1.5)",
                     "survive_30_judged": int(survive), "of": big,
                     "median_of_country_medians": round(float(np.median(meds)), 2),
                     "fail": sorted(c for c, lo, j in zip(d.country, lows, d.judged) if lo <= 1 and j >= 30)}
    return {"thresholds": d[["country", "judged", "psi", "f_star", "m_star", "r_star"]].round(4)
            .sort_values("f_star").to_dict("records"),
            "f_star_below_0.10": d.loc[d.f_star < 0.10, "country"].tolist(),
            "m_star_below_0.10": d.loc[d.m_star < 0.10, "country"].tolist(),
            "f_star_median": round(float(d.f_star.median()), 3), "m_star_median": round(float(d.m_star.median()), 3),
            "scenarios": scen, "probabilistic_bias_analysis": pba}


# ---------------------------------------------------------------- A5

def a5_cities(segments, windows, min_windows: int = 9, min_judged: int = 20) -> tuple[dict, pd.DataFrame]:
    t, totals = per_unit(segments, windows, ["country", "locality"], boot=2000)
    c = t[(t.windows >= min_windows)].copy()
    out = {"cities_with_9_windows": len(c), "countries": int(c.country.nunique())}
    big = c[c.judged >= min_judged].copy()
    out["cities_with_20_judged"] = len(big)
    out["psi_median"] = round(float(big.psi.median()), 2)
    out["u_below_s"] = int((big.u < big.s).sum())
    out["psi_interval_above_1"] = int((big.psi_low > 1).sum())
    out["share_psi_interval_above_1"] = round(float((big.psi_low > 1).mean()), 3)
    big["log_psi"] = np.log(big.psi)
    big["logit_s"] = np.log((big.none + 0.5) / (big.windows - big.none + 0.5))
    multi = big[big.groupby("country").locality.transform("size") > 1].copy()
    out["within_country"] = {"cities": len(multi), "countries": int(multi.country.nunique())}
    multi["d_log_psi"] = multi.log_psi - multi.groupby("country").log_psi.transform("mean")
    multi["d_s"] = multi.s - multi.groupby("country").s.transform("mean")
    rho, p = stats.spearmanr(multi.d_log_psi, multi.d_s)
    out["within_country"]["spearman_demeaned"] = {"rho": round(float(rho), 3), "p": float(f"{p:.4g}")}
    f = smf.wls("log_psi ~ s + C(country)", multi, weights=1 / multi.log_psi_var).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(multi.country)[0]})
    lo, hi = f.conf_int().loc["s"]
    out["within_country"]["wls_log_psi_per_10_points_s"] = {
        "psi_ratio": round(math.exp(0.1 * f.params["s"]), 3),
        "ci95": [round(math.exp(0.1 * lo), 3), round(math.exp(0.1 * hi), 3)],
        "p": float(f"{f.pvalues['s']:.4g}")}
    rho, p = stats.spearmanr(big.psi, big.s)
    out["between_cities_spearman"] = {"rho": round(float(rho), 3), "p": float(f"{p:.4g}"), "n": len(big)}
    # split half within country: s and psi from disjoint halves of each city's windows
    rhos = []
    keys = ["country", "locality"]
    for seed in range(50):
        rng = np.random.default_rng(seed)
        half = rng.random(len(windows)) < 0.5
        ta, tb = unit_table(segments, windows[half], keys), unit_table(segments, windows[~half], keys)
        for x, y in ((ta, tb), (tb, ta)):
            m = x[keys + ["s"]].merge(y[keys + ["psi", "judged", "windows"]], on=keys)
            m = m.merge(multi[keys], on=keys)
            m["d_log_psi"] = np.log(m.psi) - m.groupby("country").psi.transform(lambda v: np.log(v).mean())
            m["d_s"] = m.s - m.groupby("country").s.transform("mean")
            rhos.append(stats.spearmanr(m.d_log_psi, m.d_s)[0])
    out["within_country"]["split_half_spearman_demeaned"] = {"rho_mean": round(float(np.mean(rhos)), 3),
                                                             "rho_range": [round(float(np.min(rhos)), 3),
                                                                           round(float(np.max(rhos)), 3)]}
    out["criterion_weaker_where_rare_within_country"] = bool(
        out["within_country"]["wls_log_psi_per_10_points_s"]["ci95"][1] < 1)
    return out, t


# ---------------------------------------------------------------- A6

def window_counts(windows: pd.DataFrame, crossings: pd.DataFrame, labels: tuple, margin: float) -> pd.DataFrame:
    x = crossings[crossings.jaywalking_label.isin(labels)]
    times = x.groupby("video_key").second.apply(np.array).to_dict()
    seg = windows.video_key.str.extract(r"_s(\d+)_e(\d+)$").astype(float)
    lo = np.maximum(windows.start_second - margin, seg[0])
    hi = np.minimum(windows.start_second + windows.seconds + margin, seg[1])
    counts = [int(((t >= a) & (t < b)).sum()) if (t := times.get(k)) is not None else 0
              for k, a, b in zip(windows.video_key, lo, hi)]
    return windows.assign(y=counts, exposure=(hi - lo).clip(lower=1.0))


def nb_window(data: pd.DataFrame, formula: str, term: str = "facility") -> dict:
    fit = smf.glm(formula, data, family=sm.families.NegativeBinomial(alpha=1.0), exposure=data.exposure).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(data.video_key)[0]})
    return {**nb_term(fit, term), "crossings": int(data.y.sum()), "windows": len(data)}


def a6_windows(windows: pd.DataFrame, crossings: pd.DataFrame, info: pd.DataFrame, t: pd.DataFrame) -> dict:
    w = windows.assign(facility=1 - windows.no_facility)
    tert = pd.qcut(t.set_index("country").s, 3, labels=["low_s", "mid_s", "high_s"])
    w["s_tercile"] = w.country.map(tert)
    inc = pd.qcut(info.set_index("country").log_gdp, 3, labels=["low_income", "mid_income", "high_income"])
    w["income"] = w.country.map(inc)
    out = {}
    for margin in (0, 5, 15, 30):
        res = {}
        for name, labels in (("judged", ("COMPLIANT", "JAYWALKING")), ("marked", ("COMPLIANT",)),
                             ("unmarked", ("JAYWALKING",)),
                             ("all_stage1", ("COMPLIANT", "JAYWALKING", "NOT_EVALUATED", "UNCERTAIN"))):
            d = window_counts(w, crossings, labels, margin)
            r = {"country_fe": nb_window(d, "y ~ facility + C(country)")}
            if name in ("judged", "all_stage1"):
                r["with_demand"] = nb_window(d, "y ~ facility + demand + C(country)")
                r["demand_windows_only"] = nb_window(d[d.demand == 1], "y ~ facility + C(country)")
                for col in ("s_tercile", "income"):
                    for level in d[col].dropna().unique():
                        dd = d[d[col] == level]
                        try:
                            r[f"{col}_{level}"] = nb_window(dd, "y ~ facility + C(country)")
                        except Exception as error:  # noqa: BLE001
                            r[f"{col}_{level}"] = {"error": str(error)}
            res[name] = r
        out[f"margin_{margin}s"] = res
    j = out["margin_15s"]["judged"]
    out["criterion_window_ratio_above_1_overall_and_each_tercile"] = bool(
        j["country_fe"]["ci95"][0] > 1 and all(j[f"s_tercile_{k}"]["ci95"][0] > 1
                                               for k in ("low_s", "mid_s", "high_s")))
    return out


# ---------------------------------------------------------------- G0

def window_label(wv: np.ndarray, moment: float, reach: float = 30) -> float:
    """Share of the segment's audit windows within reach seconds of a moment coded without a facility."""
    close = wv[(wv[:, 0] - reach <= moment) & (wv[:, 0] + wv[:, 1] + reach >= moment)]
    return np.nan if len(close) == 0 else float(close[:, 2].mean())


def g0_necessity(crossings: pd.DataFrame, windows: pd.DataFrame, n_random: int = 20) -> dict:
    rng = np.random.default_rng(SEED)
    seg = crossings.drop_duplicates("video_key").set_index("video_key")[["start_second", "end_second", "country"]]
    marked = crossings[crossings.jaywalking_label == "COMPLIANT"].groupby("video_key").second.apply(np.sort).to_dict()
    unm = crossings[crossings.jaywalking_label == "JAYWALKING"]
    wins = windows
    wmap = {k: g[["start_second", "seconds", "no_facility"]].to_numpy(float) for k, g in wins.groupby("video_key")}
    rows = []
    for row in unm.itertuples():
        a, b = seg.loc[row.video_key, ["start_second", "end_second"]]
        moments = np.concatenate([[row.second], rng.uniform(a, b, n_random)])
        mk = marked.get(row.video_key, np.array([]))
        entry = {"video_key": row.video_key, "country": row.country}
        for lag in (10, 20, 30, 60):
            near = np.array([((mk >= m - lag) & (mk <= m + lag)).any() for m in moments])
            entry[f"marked_{lag}s"] = float(near[0])
            entry[f"marked_{lag}s_random"] = float(near[1:].mean())
        wv = wmap.get(row.video_key)
        if wv is not None:
            labs = [window_label(wv, m) for m in moments]
            entry["window_none_30s"] = labs[0]
            rnd = [v for v in labs[1:] if not np.isnan(v)]
            entry["window_none_30s_random"] = float(np.mean(rnd)) if rnd else np.nan
        rows.append(entry)
    g = pd.DataFrame(rows)
    out = {"unmarked_crossings": len(g), "segments": int(g.video_key.nunique()),
           "random_moments_per_crossing": n_random}
    for lag in (10, 20, 30, 60):
        obs, rnd = g[f"marked_{lag}s"], g[f"marked_{lag}s_random"]
        diff = obs - rnd
        cl = cluster_boot(g, diff)
        out[f"marked_crossing_within_{lag}s"] = {
            "share_at_unmarked": round(float(obs.mean()), 4), "share_at_random": round(float(rnd.mean()), 4),
            "difference": round(float(diff.mean()), 4), "ci95_cluster_segment": cl}
    h = g.dropna(subset=["window_none_30s"])
    out["audit_window_within_30s"] = {"n_unmarked_with_window": len(h),
                                      "share_none_at_unmarked": round(float(h.window_none_30s.mean()), 4)}
    hh = h.dropna(subset=["window_none_30s_random"])
    if len(hh):
        diff = hh.window_none_30s - hh.window_none_30s_random
        out["audit_window_within_30s"].update({
            "n_with_random": len(hh), "share_none_random_same_segment": round(float(hh.window_none_30s_random.mean()),
                                                                              4),
            "difference": round(float(diff.mean()), 4), "ci95_cluster_segment": cluster_boot(hh, diff)})
    by = g.groupby("country").agg(n=("marked_30s", "size"), marked_30s=("marked_30s", "mean"),
                                  marked_30s_random=("marked_30s_random", "mean")).reset_index()
    out["countries_with_20_unmarked"] = int((by.n >= 20).sum())
    out["countries_marked_30s_above_random"] = int(((by.marked_30s > by.marked_30s_random) & (by.n >= 20)).sum())
    return out, by


def cluster_boot(g: pd.DataFrame, values: pd.Series, boot: int = 2000) -> list:
    rng = np.random.default_rng(SEED)
    keys = pd.factorize(g.video_key)[0]
    sums = np.bincount(keys, weights=values.to_numpy(float))
    ns = np.bincount(keys)
    k = len(sums)
    idx = rng.integers(0, k, (boot, k))
    est = sums[idx].sum(1) / ns[idx].sum(1)
    return [round(float(x), 4) for x in np.percentile(est, [2.5, 97.5])]


def plot_a1(out_dir: Path) -> None:
    """u against s per country with the random-crossing line u = s (png and html with Plotly embedded)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    tables = {m: pd.read_csv(out_dir / f"A1_countries_{m}.csv") for m in MODELS}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
    figure = make_subplots(rows=1, cols=2, subplot_titles=[f"{m} audit" for m in MODELS], shared_yaxes=True)
    grid = np.linspace(0.01, 0.99, 99)
    for i, (model, t) in enumerate(tables.items()):
        ax = axes[i]
        ax.errorbar(t.s, t.u, xerr=[t.s - t.s_low, t.s_high - t.s], yerr=[t.u - t.u_low, t.u_high - t.u], fmt="o",
                    ms=3, lw=0.5, color="#2a6fdb", alpha=0.8)
        ax.plot(grid, grid, color="black", lw=0.8, label="random crossing (u = s)")
        med = float(t.psi.median())
        ax.plot(grid, grid / (grid + med * (1 - grid)), color="#d9822b", lw=0.8, label=f"constant psi = {med:.0f}")
        for row in t.itertuples():
            if row.u > 0.3 or row.psi > 200:
                ax.annotate(row.country, (row.s, row.u), fontsize=6, xytext=(2, 2), textcoords="offset points")
        ax.set_title(f"{model} audit")
        ax.set_xlabel("share of audit windows without a facility (s)")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        if i == 0:
            ax.set_ylabel("unmarked share of judged crossings (u)")
            ax.legend(frameon=False, fontsize=8)
        text = t.apply(lambda r: f"{r.country}<br>u={r.u:.3f} s={r.s:.3f}<br>psi={r.psi:.1f} "
                                 f"({r.psi_low:.1f}-{r.psi_high:.1f})<br>judged={r.judged}", axis=1)
        figure.add_trace(go.Scatter(x=t.s, y=t.u, mode="markers", text=text, hoverinfo="text", name=model,
                                    error_x={"type": "data", "symmetric": False, "array": t.s_high - t.s,
                                             "arrayminus": t.s - t.s_low, "thickness": 0.5},
                                    error_y={"type": "data", "symmetric": False, "array": t.u_high - t.u,
                                             "arrayminus": t.u - t.u_low, "thickness": 0.5}), row=1, col=i + 1)
        figure.add_trace(go.Scatter(x=grid, y=grid, mode="lines", name="u = s", line={"color": "black"}),
                         row=1, col=i + 1)
        figure.add_trace(go.Scatter(x=grid, y=grid / (grid + med * (1 - grid)), mode="lines",
                                    name=f"constant psi {med:.0f}", line={"color": "#d9822b"}), row=1, col=i + 1)
    fig.tight_layout()
    save_matplotlib(fig, out_dir / "A1_u_against_s.png", dpi=160)
    figure.update_xaxes(title="share of windows without a facility (s)", range=[0, 1])
    figure.update_yaxes(title="unmarked share of crossings (u)", range=[0, 1], row=1, col=1)
    figure.write_html(out_dir / "A1_u_against_s.html", include_plotlyjs=True)


# ---------------------------------------------------------------- main

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--windows", type=Path, default=Path("results/audit_windows.csv"))
    parser.add_argument("--summaries", nargs="+", type=Path,
                        default=sorted(Path("paper_data/stats").glob("summary_*.json")))
    parser.add_argument("--pickle", type=Path, default=HOME / "results_all.pkl")
    parser.add_argument("--release", type=Path, default=HOME / "release_4tu")
    parser.add_argument("--output-dir", type=Path, default=Path("work/countries"))
    parser.add_argument("--parts", nargs="+", default=["A", "G0"])
    arguments = parser.parse_args()
    out_dir = arguments.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    if arguments.parts == ["plot"]:
        plot_a1(out_dir)
        return

    segments = load_segments(arguments.summaries)
    info = country_info()
    fps = segment_fps(arguments.pickle, out_dir / "segment_fps.csv")
    crossings = load_crossings(arguments.release, fps)
    report = {"crossings_rows_release": len(crossings),
              "release_unmarked": int((crossings.jaywalking_label == "JAYWALKING").sum()),
              "summaries_unmarked": int(segments.jaywalking.sum())}
    for model in MODELS:
        windows = load_windows(arguments.windows, model)
        r = {"windows": len(windows)}
        t, totals = per_unit(segments, windows, ["country"])
        t = t.merge(info, on="country", how="left")
        t.round(5).to_csv(out_dir / f"A1_countries_{model}.csv", index=False)
        r["A1"] = a1_summary(t)
        r["A2"] = a2_nulls(t)
        r["A2"]["decomposition"] = a2_decomposition(t)
        r["A3"] = a3_predictors(t, totals)
        r["A3"]["split_half_spearman_psi_s"] = split_half(segments, windows, ["country"])
        r["A4"] = a4_misclassification(t, totals)
        r["A5"], cities = a5_cities(segments, windows)
        cities.round(5).to_csv(out_dir / f"A5_cities_{model}.csv", index=False)
        r["A6"] = a6_windows(windows, crossings, info, t)
        if "G0" in arguments.parts:
            r["G0"], by = g0_necessity(crossings, windows)
            by.round(4).to_csv(out_dir / f"G0_countries_{model}.csv", index=False)
        report[model] = r
        print(model, json.dumps(r["A1"], indent=1), flush=True)
    (out_dir / "channelling.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    plot_a1(out_dir)


if __name__ == "__main__":
    main()
