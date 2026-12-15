"""Primary analysis: preference for formal crossings against chance; composition of crossings against provision.

Outcome: the unmarked share of judged crossings, u = U / (U + M) (U unmarked, M at a marking). Exposure: the audited
share of street windows without a crossing facility in view, s = K / N. psi = odds(a crossing is made where a
facility is in view) / odds(a window has a facility in view), Haldane-corrected. logit s is the Haldane logit
log((K + 0.5) / (N - K + 0.5)). Both audit models (Qwen3.8-27B first, Gemma 4 31B as replication). Rates per hour
are not modelled here.

Parts (--parts):
  preference   random-effects meta-analysis of log psi over countries (REML, Hartung-Knapp interval, 95% prediction
               interval, I2), by continent and World Bank income group, leave-one-country-out range; two-level
               model (localities in countries) for localities with >= 9 audit windows and >= 10 judged crossings.
  countries    quasi-binomial regression of u on logit s (weights U + M, Pearson scale, robust errors): slope beta
               against 0 and 1, deviance explained; with log GDP, urban share and road deaths; with continent fixed
               effects. Probability scale: weighted linear model (percentage points of u per 10 points of s) and the
               average marginal effect of the quasi-binomial fit. Regression calibration of logit s with each
               country's segment-bootstrap variance (2,000 resamples), interval from a bootstrap over countries.
  localities   the same between localities of a country: country fixed effects, errors clustered by country;
               observed shares, all audited localities with a judged crossing in countries with >= 2 of them, and
               localities with >= 9 windows.
  latent       (long, MCMC) localities with the audit's sampling error modelled: two-stage (posterior mean of each
               locality's logit share from the audit part of the multilevel model alone, then the fixed-effects
               regression) and the joint model re-parameterised to logit u on logit s.
  label_error  wrong "at a marking" labels: uniform share f (U' = U + f M, M' = (1 - f) M) and f proportional to the
               share of windows with a facility (f_i = f0 (1 - s_i) / mean(1 - s)); probabilistic analysis with
               f, m (audit misses) and r (recall ratio) drawn from assumed ranges, with a bootstrap of segments.
  norms        16 country measures of norms, institutions, law and enforcement, each standardised and added to the
               quasi-binomial model with logit s, log GDP, urban share and road deaths (and with logit s only):
               odds ratio per SD, 90% interval against the equivalence bounds 0.8 to 1.25, Benjamini-Hochberg P.
  robustness   specification curve (controls x sample x predictor x audit model) for beta and the
               percentage-point slope; permutation P of beta; share of stage-2 claims rejected against logit s.
  table        collects every estimate into primary_models.csv and the settings into primary_models.json.

    uv run --no-project -p 3.12 --with 'pandas>=3' --with statsmodels --with scipy \
        python scripts/crowd/primary_analysis.py --output-dir OUT --parts preference countries localities \
        label_error norms robustness table
    uv run --no-project -p 3.12 --with 'pandas>=3' --with statsmodels --with scipy --with numpyro --with jax \
        python scripts/crowd/primary_analysis.py --output-dir OUT --parts latent table
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import optimize, stats

sys.path.insert(0, str(Path(__file__).resolve().parent))

from country_effects import fe_sample, left_out_text  # noqa: E402
from channelling import (CAPITALS_FIRST, bootstrap_units, load_segments, load_windows,  # noqa: E402
                         segment_arrays)

SEED = 0
AUDITS = ("qwen", "gemma")
CONTROLS = "log_gdp + urban_pct + traffic_mortality"
F_GRID = (0.0, 0.02, 0.05, 0.10, 0.15, 0.20)
BOUNDS = (0.8, 1.25)
ASSUMED = {"f": [0.0, 0.2], "m": [0.0, 0.2], "r": [1.0, 1.5]}
MEASURES = {  # the 16 measures fixed before any result (scripts/crowd/institutions.py)
    "trust_pct": "Trust (WVS)", "wgi_rule_of_law": "Rule of law (WGI)",
    "wgi_control_of_corruption": "Control of corruption (WGI)",
    "wgi_government_effectiveness": "Government effectiveness (WGI)", "prv_2003": "Rule violations (PRV)",
    "tightness": "Cultural tightness", "metanorm_confrontation": "Metanorm: confront violators",
    "moral_machine_lawful": "Moral Machine: spare the lawful", "hofstede_individualism": "Individualism (Hofstede)",
    "hofstede_uncertainty_avoidance": "Uncertainty avoidance (Hofstede)",
    "who_enforcement_mean": "WHO enforcement, mean of 4 laws", "who_enforcement_speed": "WHO speed enforcement",
    "illegal": "Statutory offence (compilation)", "enforced": "Enforcement strict/moderate (compilation)",
    "log_vehicles_per_1000": "Motorisation (log vehicles/1000)", "two_three_wheeler_share": "Share of 2-3 wheelers"}
Z95, Z90 = 1.959964, 1.6448536


# ---------------------------------------------------------------- helpers

def logit_h(k, n):
    return np.log((np.asarray(k, float) + 0.5) / (np.asarray(n, float) - np.asarray(k, float) + 0.5))


def row(unit, audit, analysis, spec, n, estimate, low, high, p=np.nan, scale="", **extra) -> dict:
    return {"unit": unit, "audit_model": audit, "analysis": analysis, "specification": spec, "n": n,
            "scale": scale, "estimate": estimate, "low": low, "high": high, "p": p, **extra}


def qb_fit(d: pd.DataFrame, formula: str, groups: str | None = None):
    """Quasi-binomial: proportions with weights U + M, Pearson scale; robust (HC0) or cluster-robust errors."""
    model = smf.glm(formula, d, family=sm.families.Binomial(), var_weights=d.judged)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if groups:
            return model.fit(scale="X2", cov_type="cluster", cov_kwds={"groups": pd.factorize(d[groups])[0]})
        return model.fit(scale="X2", cov_type="HC0")


def wls_fit(d: pd.DataFrame, formula: str, groups: str | None = None):
    model = smf.wls(formula, d, weights=d.judged)
    if groups:
        return model.fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d[groups])[0]})
    return model.fit(cov_type="HC0")


def slope_rows(fit, term, unit, audit, analysis, spec, n, extra=None) -> list:
    """beta (logit u on logit s) against 0 and 1."""
    b, se = float(fit.params[term]), float(fit.bse[term])
    p1 = 2 * stats.norm.sf(abs(b - 1) / se)
    return [row(unit, audit, analysis, spec, n, b, b - Z95 * se, b + Z95 * se, float(fit.pvalues[term]),
                "beta_logit_u_on_logit_s", p_vs_1=p1, **(extra or {}))]


def pp_row(fit, term, unit, audit, analysis, spec, n) -> dict:
    b, se = 10 * float(fit.params[term]), 10 * float(fit.bse[term])
    return row(unit, audit, analysis, spec, n, b, b - Z95 * se, b + Z95 * se, float(fit.pvalues[term]),
               "pp_of_u_per_10_points_of_s")


def ame_point(fit, d: pd.DataFrame, term: str, k: str, n: str) -> float:
    """Average (over units, unweighted) marginal effect of s on u, percentage points per 10 points of s."""
    mu = np.asarray(fit.fittedvalues)
    dxds = (d[n] / (d[k] + 0.5) + d[n] / (d[n] - d[k] + 0.5)).to_numpy()
    return 10 * float(np.mean(fit.params[term] * mu * (1 - mu) * dxds))


def boot_summary(point: float, values, ref: float = 0.0) -> tuple:
    v = np.asarray(values, float)
    lo, hi = np.percentile(v, [2.5, 97.5])
    p = 2 * min((v <= ref).mean(), (v >= ref).mean())
    return point, float(lo), float(hi), float(max(p, 1 / len(v)))


def cluster_resample(d: pd.DataFrame, rng, cluster: str = "country") -> pd.DataFrame:
    groups = {g: x for g, x in d.groupby(cluster)}
    names = list(groups)
    pick = rng.integers(0, len(names), len(names))
    return pd.concat([groups[names[i]].assign(**{cluster: f"{names[i]}#{j}"}) for j, i in enumerate(pick)],
                     ignore_index=True)


def bh(p: pd.Series) -> pd.Series:
    ok = p.dropna()
    order = ok.sort_values()
    m = len(order)
    adj = (order * m / np.arange(1, m + 1))[::-1].cummin()[::-1].clip(upper=1)
    return adj.reindex(p.index)


# ---------------------------------------------------------------- meta-analysis

def reml(y: np.ndarray, v: np.ndarray) -> dict:
    """Random-effects meta-analysis: REML tau2, Hartung-Knapp interval, prediction interval, I2."""
    y, v = np.asarray(y, float), np.asarray(v, float)
    k = len(y)

    def negll(t2):
        w = 1 / (v + t2)
        mu = np.sum(w * y) / np.sum(w)
        return 0.5 * (np.sum(np.log(v + t2)) + np.log(np.sum(w)) + np.sum(w * (y - mu) ** 2))

    upper = max(10 * np.var(y), 1e-6)
    t2 = float(optimize.minimize_scalar(negll, bounds=(0, upper), method="bounded").x)
    if negll(0.0) <= negll(t2):
        t2 = 0.0
    w = 1 / (v + t2)
    mu = float(np.sum(w * y) / np.sum(w))
    out = {"k": k, "mu": mu, "tau2": t2, "tau": math.sqrt(t2)}
    w0 = 1 / v
    s2 = (k - 1) * w0.sum() / (w0.sum() ** 2 - (w0 ** 2).sum()) if k > 1 else np.nan
    out["i2"] = t2 / (t2 + s2) if k > 1 else np.nan
    q = np.sum(w0 * (y - np.sum(w0 * y) / w0.sum()) ** 2)
    out["q"], out["q_df"] = float(q), k - 1
    if k >= 2:
        se = math.sqrt(np.sum(w * (y - mu) ** 2) / ((k - 1) * np.sum(w)))
        tq = stats.t.ppf(0.975, k - 1)
        out.update(se_hk=se, low=mu - tq * se, high=mu + tq * se, p=float(2 * stats.t.sf(abs(mu) / se, k - 1)))
    if k >= 3:
        tp = stats.t.ppf(0.975, k - 2)
        half = tp * math.sqrt(t2 + out["se_hk"] ** 2)
        out.update(pi_low=mu - half, pi_high=mu + half)
    return out


def reml_two_level(y: np.ndarray, v: np.ndarray, groups: np.ndarray) -> dict:
    """Three-level meta-analysis (estimates in localities in countries), REML; t interval with countries - 1 df."""
    y, v = np.asarray(y, float), np.asarray(v, float)
    blocks = [np.flatnonzero(groups == g) for g in pd.unique(groups)]

    def parts(tc2, tl2):
        a = b = c = logdet = 0.0
        for idx in blocks:
            d = v[idx] + tl2
            inv = 1 / d
            denom = 1 + tc2 * inv.sum()
            logdet += np.log(d).sum() + math.log(denom)
            one_v_one = inv.sum() - tc2 * inv.sum() ** 2 / denom
            one_v_y = (inv * y[idx]).sum() - tc2 * inv.sum() * (inv * y[idx]).sum() / denom
            y_v_y = (inv * y[idx] ** 2).sum() - tc2 * (inv * y[idx]).sum() ** 2 / denom
            a, b, c = a + one_v_one, b + one_v_y, c + y_v_y
        return a, b, c, logdet

    def negll(theta):
        tc2, tl2 = np.exp(theta)
        a, b, c, logdet = parts(tc2, tl2)
        mu = b / a
        return 0.5 * (logdet + math.log(a) + (c - 2 * mu * b + mu ** 2 * a))

    res = optimize.minimize(negll, x0=np.log([0.3, 0.3]), method="Nelder-Mead",
                            options={"xatol": 1e-6, "fatol": 1e-8, "maxiter": 4000})
    tc2, tl2 = np.exp(res.x)
    a, b, _, _ = parts(tc2, tl2)
    mu, se = b / a, 1 / math.sqrt(a)
    df = len(blocks) - 1
    tq = stats.t.ppf(0.975, df)
    half = tq * math.sqrt(tc2 + tl2 + se ** 2)
    return {"k": len(y), "countries": len(blocks), "mu": mu, "se": se, "low": mu - tq * se, "high": mu + tq * se,
            "p": float(2 * stats.t.sf(abs(mu) / se, df)), "tau2_country": float(tc2), "tau2_locality": float(tl2),
            "pi_low": mu - half, "pi_high": mu + half, "converged": bool(res.success)}


def woolf_var(t: pd.DataFrame) -> pd.Series:
    return (1 / (t.marked + 0.5) + 1 / (t.unmarked + 0.5) + 1 / (t.windows - t.none + 0.5) + 1 / (t.none + 0.5))


def preference(tables: dict, cities: dict, measures: pd.DataFrame) -> tuple[list, dict]:
    rows, detail = [], {}
    for audit, t in tables.items():
        t = t.merge(measures[["country", "wb_income_group"]], on="country", how="left")
        y, v = np.log(t.psi.to_numpy()), t.log_psi_var.to_numpy()
        m = reml(y, v)
        loo = [math.exp(reml(np.delete(y, i), np.delete(v, i))["mu"]) for i in range(len(y))]
        detail[audit] = {"all": m, "leave_one_out_psi_range": [min(loo), max(loo)],
                         "leave_one_out_extremes": [t.country.iloc[int(np.argmax(loo))],
                                                    t.country.iloc[int(np.argmin(loo))]],
                         "countries_psi_ci_above_1": int((t.psi_low > 1).sum())}
        rows.append(row("country", audit, "preference_pooled_psi", "all countries, REML, Hartung-Knapp", m["k"],
                        math.exp(m["mu"]), math.exp(m["low"]), math.exp(m["high"]), m["p"], "psi",
                        tau=m["tau"], i2=m["i2"], pi_low=math.exp(m["pi_low"]), pi_high=math.exp(m["pi_high"])))
        rows.append(row("country", audit, "preference_pooled_psi", "leave one country out (range of pooled psi)",
                        m["k"] - 1, math.exp(m["mu"]), min(loo), max(loo), np.nan, "psi"))
        for column in ("continent", "wb_income_group"):
            for g, sub in t.groupby(column):
                mg = reml(np.log(sub.psi.to_numpy()), sub.log_psi_var.to_numpy())
                detail[audit][f"{column}:{g}"] = mg
                rows.append(row("country", audit, "preference_pooled_psi", f"{column} = {g}", mg["k"],
                                math.exp(mg["mu"]), math.exp(mg.get("low", np.nan)), math.exp(mg.get("high", np.nan)),
                                mg.get("p", np.nan), "psi", tau=mg["tau"], i2=mg["i2"],
                                pi_low=math.exp(mg["pi_low"]) if "pi_low" in mg else np.nan,
                                pi_high=math.exp(mg["pi_high"]) if "pi_high" in mg else np.nan))
        c = cities[audit]
        c = c[(c.windows >= 9) & (c.judged >= 10)].copy()
        c["v_woolf"] = woolf_var(c)
        for name, var in (("Woolf variance", c.v_woolf), ("max(Woolf, segment bootstrap) variance",
                                                          np.maximum(c.v_woolf, c.log_psi_var.fillna(0)))):
            ml = reml_two_level(np.log(c.psi.to_numpy()), var.to_numpy(), c.country.to_numpy())
            detail[audit][f"localities:{name}"] = ml
            rows.append(row("locality", audit, "preference_pooled_psi",
                            f"two-level (localities in countries), >= 9 windows and >= 10 judged, {name}", ml["k"],
                            math.exp(ml["mu"]), math.exp(ml["low"]), math.exp(ml["high"]), ml["p"], "psi",
                            countries=ml["countries"], tau_country=math.sqrt(ml["tau2_country"]),
                            tau_locality=math.sqrt(ml["tau2_locality"]), pi_low=math.exp(ml["pi_low"]),
                            pi_high=math.exp(ml["pi_high"])))
        detail[audit]["localities_psi_ci_above_1"] = int((c.psi_low > 1).sum()) if "psi_low" in c else None
    return rows, detail


# ---------------------------------------------------------------- countries

def calibrated(d: pd.DataFrame, zform: str) -> pd.Series:
    """Regression calibration of x = logit s given the other covariates: shrink the residual of x on them by
    tau2 / (tau2 + var_i), var_i = each country's segment-bootstrap variance of logit s."""
    f = smf.ols(f"x ~ {zform}", d).fit()
    res = d.x - f.fittedvalues
    tau2 = max(float(res.var(ddof=int(f.df_model) + 1) - d.x_var.mean()), 1e-6)
    return f.fittedvalues + tau2 / (tau2 + d.x_var) * res


def country_specs(t: pd.DataFrame) -> dict:
    full = t.dropna(subset=["log_gdp", "urban_pct", "traffic_mortality"])
    return {"logit s only (all countries)": (t, "1"), "logit s only (countries with controls)": (full, "1"),
            "with log GDP, urban share, road deaths": (full, CONTROLS),
            "with continent fixed effects": (t, "C(continent)"),
            "with controls and continent fixed effects": (full, f"{CONTROLS} + C(continent)")}


def countries(tables: dict, boot: int = 2000) -> tuple[list, dict]:
    rows, detail = [], {}
    for audit, t in tables.items():
        detail[audit] = {}
        for spec, (d, zform) in country_specs(t).items():
            rhs = "x" if zform == "1" else f"x + {zform}"
            f = qb_fit(d, f"u ~ {rhs}")
            null = qb_fit(d, "u ~ 1" if zform == "1" else f"u ~ {zform}")
            dev = 1 - f.deviance / null.deviance
            rows += slope_rows(f, "x", "country", audit, "composition_slope", spec, len(d),
                               {"deviance_explained_by_logit_s": dev})
            g = wls_fit(d, "u ~ s" if zform == "1" else f"u ~ s + {zform}")
            rows.append(pp_row(g, "s", "country", audit, "composition_pp_linear", spec, len(d)))
            # regression calibration with a bootstrap over countries
            dc = d.assign(x=calibrated(d, zform))
            fc = qb_fit(dc, f"u ~ {rhs}")
            rng = np.random.default_rng(SEED)
            bs, am = [], []
            for _ in range(boot):
                db = d.iloc[rng.integers(0, len(d), len(d))].reset_index(drop=True)
                try:
                    am.append(ame_point(qb_fit(db, f"u ~ {rhs}"), db, "x", "none", "windows"))
                    db = db.assign(x=calibrated(db, zform))
                    bs.append(float(qb_fit(db, f"u ~ {rhs}").params["x"]))
                except Exception:  # noqa: BLE001
                    continue
            rows.append(row("country", audit, "composition_pp_ame", spec, len(d),
                            *boot_summary(ame_point(f, d, "x", "none", "windows"), am),
                            "pp_of_u_per_10_points_of_s", note="interval: bootstrap over countries",
                            bootstrap_replicates=len(am)))
            bs = np.array(bs)
            se = float(np.std(bs))
            b = float(fc.params["x"])
            lo, hi = np.percentile(bs, [2.5, 97.5])
            rows.append(row("country", audit, "composition_slope_calibrated", spec, len(d), b, lo, hi,
                            2 * stats.norm.sf(abs(b) / se), "beta_logit_u_on_logit_s",
                            p_vs_1=2 * stats.norm.sf(abs(b - 1) / se), bootstrap_replicates=len(bs)))
            detail[audit][spec] = {"deviance_explained": dev, "pearson_scale": float(f.scale)}
        # a check of the model form: least squares on Haldane logits, and linear models without weights
        d = t
        o = smf.ols("yl ~ x", d.assign(yl=logit_h(d.unmarked, d.judged))).fit()
        rows.append(row("country", audit, "check_ols_haldane_logits", "logit s only", len(d), float(o.params.x),
                        *o.conf_int().loc["x"].tolist(), float(o.pvalues.x), "beta_logit_u_on_logit_s",
                        r2=float(o.rsquared)))
        full = d.dropna(subset=["log_gdp", "urban_pct", "traffic_mortality"])
        o = smf.ols(f"yl ~ x + {CONTROLS}", full.assign(yl=logit_h(full.unmarked, full.judged))).fit()
        rows.append(row("country", audit, "check_ols_haldane_logits", "with log GDP, urban share, road deaths",
                        len(full), float(o.params.x), *o.conf_int().loc["x"].tolist(), float(o.pvalues.x),
                        "beta_logit_u_on_logit_s", r2=float(o.rsquared)))
        for spec, dd, form in (("logit s only", d, "u ~ s"), ("with log GDP, urban share, road deaths", full,
                                                              f"u ~ s + {CONTROLS}")):
            o = smf.ols(form, dd).fit()
            rows.append(row("country", audit, "check_ols_unweighted_pp", spec, len(dd), 10 * float(o.params.s),
                            *(10 * o.conf_int().loc["s"]).tolist(), float(o.pvalues.s),
                            "pp_of_u_per_10_points_of_s"))
    return rows, detail


# ---------------------------------------------------------------- localities

def locality_sample(loc: pd.DataFrame, min_windows: int = 1) -> pd.DataFrame:
    d = loc[(loc.windows >= min_windows) & (loc.judged > 0)].copy()
    d = d[d.country.map(d.country.value_counts()) >= 2].reset_index(drop=True)
    d["u"] = d.unmarked / d.judged
    d["s"] = d.k / d.windows
    d["x"] = logit_h(d.k, d.windows)
    return d


def locality_models(d: pd.DataFrame, audit: str, spec: str, xcol: str = "x", scol: str = "s",
                    kcol: str = "k", ncol: str = "windows", boot: int = 0, drop_constant: bool = True) -> list:
    """Within-country models. The logit likelihoods leave out countries whose localities all have u = 0 or all u = 1
    (scripts/crowd/country_effects.py; not for the linear fit, and not when drop_constant is False): n and the
    clusters count the contributing localities (n_analysed beside), while the average effect is over every analysed
    locality, a left-out one at its fitted share (0 or 1) with a derivative of zero (over the contributing ones in
    estimate_contributing)."""
    dd = d.assign(x=d[xcol], s=d[scol])
    dl, left = fe_sample(dd) if drop_constant else (dd, [])
    gone = {"left_out": left_out_text(left), "n_analysed": len(dd)}
    f = qb_fit(dl, "u ~ x + C(country)", "country")
    out = slope_rows(f, "x", "locality", audit, "composition_slope_within_country", spec, len(dl),
                     {"countries": int(dl.country.nunique()), **gone})
    g = wls_fit(dd, "u ~ s + C(country)", "country")
    out.append(pp_row(g, "s", "locality", audit, "composition_pp_linear_within_country", spec, len(dd)))
    out[-1]["countries"] = int(dd.country.nunique())
    if kcol is not None and boot:
        rng = np.random.default_rng(SEED)
        am = []
        for _ in range(boot):
            db = cluster_resample(dd, rng)  # drawn from every country; those without information not fitted
            dbl = fe_sample(db)[0] if drop_constant else db
            try:  # left-out localities: derivative zero, so the mean over all is the sum over the fitted ones / all
                am.append(ame_point(qb_fit(dbl, "u ~ x + C(country)"), dbl, "x", kcol, ncol) * len(dbl) / len(db))
            except Exception:  # noqa: BLE001
                continue
        own = ame_point(f, dl, "x", kcol, ncol)
        out.append(row("locality", audit, "composition_pp_ame_within_country", spec, len(dl),
                       *boot_summary(own * len(dl) / len(dd), am), "pp_of_u_per_10_points_of_s",
                       countries=int(dl.country.nunique()), note="interval: bootstrap over countries",
                       bootstrap_replicates=len(am), estimate_contributing=own, **gone))
    h = qb_fit(dl, "u ~ s + C(country)", "country")
    b, (lo, hi) = float(h.params.s), h.conf_int().loc["s"].tolist()
    out.append(row("locality", audit, "check_odds_ratio_per_10_points_linear_s", spec, len(dl), math.exp(0.1 * b),
                   math.exp(0.1 * lo), math.exp(0.1 * hi), float(h.pvalues.s), "odds_ratio_per_10_points",
                   countries=int(dl.country.nunique()), **gone))
    return out


def localities(locs: dict, boot: int) -> tuple[list, dict]:
    rows, detail = [], {}
    for audit, loc in locs.items():
        for spec, mw in (("observed shares, audited localities with a judged crossing", 1),
                         ("observed shares, localities with >= 9 windows", 9)):
            d = locality_sample(loc, mw)
            rows += locality_models(d, audit, spec, boot=boot)
            detail[f"{audit}:{spec}"] = {"localities": len(d), "countries": int(d.country.nunique())}
    return rows, detail


# ---------------------------------------------------------------- latent (MCMC)

def latent(segments, windows_by_audit: dict, locs: dict, warmup: int, draws: int) -> tuple[list, dict]:
    import jax
    import jax.numpy as jnp
    import numpyro
    import numpyro.distributions as dist
    from numpyro.infer import MCMC, NUTS

    import locality_multilevel as lm

    def joint_logit(d, prior="default"):
        """The joint model of the multilevel script with logit links for the provision terms."""
        p = lm.PRIORS[prior]
        nc, nl = d["n_countries"], d["n_localities"]
        cc = d["loc_country"]
        alpha = numpyro.sample("alpha", dist.Normal(-2.0, p["intercept"]))
        su = numpyro.sample("su", dist.HalfNormal(p["sigma"]))
        sv = numpyro.sample("sv", dist.HalfNormal(p["sigma"]))
        zu = numpyro.sample("zu", dist.Normal(0, 1).expand([nc]))
        zv = numpyro.sample("zv", dist.Normal(0, 1).expand([nl]))
        m0 = numpyro.sample("m0", dist.Normal(0, p["intercept"]))
        sa = numpyro.sample("sa", dist.HalfNormal(p["sigma"]))
        se = numpyro.sample("se", dist.HalfNormal(p["sigma"]))
        sg = numpyro.sample("sg", dist.HalfNormal(p["sigma"]))
        za = numpyro.sample("za", dist.Normal(0, 1).expand([nc]))
        ze = numpyro.sample("ze", dist.Normal(0, 1).expand([nl]))
        zg = numpyro.sample("zg", dist.Normal(0, 1).expand([d["n_segments"]]))
        country_level = m0 + sa * za
        loc_level = country_level[cc] + se * ze
        numpyro.sample("audit", dist.Binomial(d["seg_n"], logits=loc_level[d["seg_loc"]] + sg * zg),
                       obs=d["seg_k"])
        scale = jnp.sqrt(1 + lm.C2 * sg ** 2)
        lc, ll = country_level / scale, loc_level / scale  # logit of the population-averaged shares
        b_between = numpyro.sample("b_between", dist.Normal(0, p["slope"]))
        b_within = numpyro.sample("b_within", dist.Normal(0, p["slope"]))
        eta = (alpha + su * zu[cc] + sv * zv + b_between * (lc[cc] - math.log(lm.CENTRE / (1 - lm.CENTRE)))
               + b_within * (ll - lc[cc]))
        numpyro.sample("y", dist.Binomial(d["n"], logits=eta), obs=d["y"])

    rows, detail = [], {"warmup": warmup, "draws": draws, "chains": 4, "target_accept": 0.9, "seed": SEED}
    for audit in AUDITS:
        d = lm.build(segments, windows_by_audit[audit], "none")
        loc = d["loc"]
        cc = np.asarray(d["loc_country"])
        # two-stage: audit part alone, posterior mean of each locality's logit share
        mcmc, sec1 = lm.fit(d, SEED, warmup, draws, outcome="none", provision=True)
        s = {k: np.asarray(v) for k, v in mcmc.get_samples().items()}
        scale = np.sqrt(1 + lm.C2 * s["sg"] ** 2)[:, None]
        country_level = s["m0"][:, None] + s["sa"][:, None] * s["za"]
        loc_level = country_level[:, cc] + s["se"][:, None] * s["ze"]
        x_post = (loc_level / scale).mean(axis=0)
        pi_post = (1 / (1 + np.exp(-loc_level / scale))).mean(axis=0)
        detail[f"{audit}:audit_part"] = {"seconds": round(sec1, 1), **lm.diagnostics(mcmc)}
        lt = loc.assign(x_post=x_post, pi_post=pi_post)
        for spec, mw in (("two-stage (audit part posterior mean), audited localities with a judged crossing", 1),
                         ("two-stage (audit part posterior mean), localities with >= 9 windows", 9)):
            dd = locality_sample(lt, mw)
            rows += locality_models(dd, audit, spec, xcol="x_post", scol="pi_post", kcol=None, drop_constant=False)
        # joint model, logit u on logit s
        kernel = NUTS(joint_logit, target_accept_prob=0.9)
        mc = MCMC(kernel, num_warmup=warmup, num_samples=draws, num_chains=4, chain_method="parallel",
                  progress_bar=False)
        start = time.time()
        mc.run(jax.random.PRNGKey(SEED), d, extra_fields=("diverging",))
        sec2 = time.time() - start
        o = {k: np.asarray(v) for k, v in mc.get_samples().items()}
        diag = lm.diagnostics(mc)
        detail[f"{audit}:joint_logit"] = {"seconds": round(sec2, 1), **diag,
                                          "localities": d["n_localities"], "countries": d["n_countries"]}
        sample = ((loc.windows > 0) & (loc.judged > 0)).to_numpy()
        for name in ("b_within", "b_between"):
            b = o[name]
            lo, mid, hi = np.percentile(b, [2.5, 50, 97.5])
            rows.append(row("locality" if name == "b_within" else "country", audit,
                            f"composition_slope_joint_model_{name.split('_')[1]}",
                            "joint multilevel model, logit u on logit s (posterior median, 95% credible interval; "
                            "p = posterior P(beta <= 0) x 2)", d["n_localities"], float(mid), float(lo), float(hi),
                            float(2 * min((b <= 0).mean(), (b >= 0).mean())), "beta_logit_u_on_logit_s",
                            p_vs_1=float(2 * min((b <= 1).mean(), (b >= 1).mean())),
                            max_rhat=diag["max_rhat"], divergences=diag["divergences"]))
        # within-country average marginal effect (pp per 10 points), audited localities with a judged crossing
        sc = np.sqrt(1 + lm.C2 * o["sg"] ** 2)[:, None]
        cl = o["m0"][:, None] + o["sa"][:, None] * o["za"]
        ll = (cl[:, cc] + o["se"][:, None] * o["ze"]) / sc
        lc = cl / sc
        eta = (o["alpha"][:, None] + o["su"][:, None] * o["zu"][:, cc] + o["sv"][:, None] * o["zv"]
               + o["b_between"][:, None] * (lc[:, cc] - math.log(lm.CENTRE / (1 - lm.CENTRE)))
               + o["b_within"][:, None] * (ll - lc[:, cc]))
        mu = 1 / (1 + np.exp(-eta))
        pi = 1 / (1 + np.exp(-ll))
        eff = 10 * (o["b_within"][:, None] * mu * (1 - mu) / (pi * (1 - pi)))[:, sample].mean(axis=1)
        lo, mid, hi = np.percentile(eff, [2.5, 50, 97.5])
        rows.append(row("locality", audit, "composition_pp_ame_joint_model_within",
                        "joint multilevel model, average over audited localities with a judged crossing",
                        int(sample.sum()), float(mid), float(lo), float(hi),
                        float(2 * min((eff <= 0).mean(), (eff >= 0).mean())), "pp_of_u_per_10_points_of_s"))
    return rows, detail


# ---------------------------------------------------------------- label error

def adjust(t: pd.DataFrame, f) -> pd.DataFrame:
    f = np.clip(np.asarray(f, float), 0, 1)
    return t.assign(unmarked=t.unmarked + f * t.marked, marked=(1 - f) * t.marked).assign(
        u=lambda x: x.unmarked / x.judged)


def label_error(tables: dict, locs: dict, segments, windows_by_audit: dict, draws: int) -> tuple[list, dict]:
    rows, detail = [], {}
    for audit, t in tables.items():
        full = t.dropna(subset=["log_gdp", "urban_pct", "traffic_mortality"])
        loc = locality_sample(locs[audit], 1)
        targets = (("country", "logit s only", t, "u ~ x", "u ~ s", None),
                   ("country", "with log GDP, urban share, road deaths", full, f"u ~ x + {CONTROLS}",
                    f"u ~ s + {CONTROLS}", None),
                   ("locality", "within country, audited localities with a judged crossing", loc,
                    "u ~ x + C(country)", "u ~ s + C(country)", "country"))
        for unit, spec, d, fx, fs, groups in targets:
            for kind, f0 in itertools.product(("uniform", "proportional to facility share"), F_GRID):
                fvec = (np.full(len(d), f0) if kind == "uniform"
                        else f0 * (1 - d.s) / float((1 - d.s).mean()))
                dd = adjust(d, fvec)
                lab = f"{spec}; f {kind}, f0 = {f0:.2f}"
                dl, left = fe_sample(dd) if groups else (dd, [])  # logit with country effects
                rows += slope_rows(qb_fit(dl, fx, groups), "x", unit, audit, "label_error_slope", lab, len(dl),
                                   {"f0": f0, "f_kind": kind, "left_out": left_out_text(left), "n_analysed": len(dd)})
                r = pp_row(wls_fit(dd, fs, groups), "s", unit, audit, "label_error_pp_linear", lab, len(dd))
                r.update(f0=f0, f_kind=kind)
                rows.append(r)
        r_, d_ = probabilistic(t, segments, windows_by_audit[audit], audit, draws)
        rows += r_
        detail[audit] = d_
    return rows, detail


def probabilistic(t: pd.DataFrame, segments, windows, audit: str, draws: int) -> tuple[list, dict]:
    arrays = segment_arrays(segments, windows, ["country"])
    names = sorted(arrays)
    info = t.set_index("country").loc[names, ["log_gdp", "urban_pct", "traffic_mortality", "log_psi_var"]]
    rng = np.random.default_rng(SEED)
    k = len(names)
    out = []
    for scen in ("sampling_only", "systematic", "per_country"):
        for i in range(draws):
            tot = np.array([rng.multinomial(len(arrays[c]), np.full(len(arrays[c]), 1 / len(arrays[c])))
                            @ arrays[c] for c in names])
            if scen == "sampling_only":
                f, m, r = np.zeros(k), np.zeros(k), np.ones(k)
            elif scen == "systematic":
                f, m, r = (np.repeat(rng.uniform(*ASSUMED[p]), k) for p in ("f", "m", "r"))
            else:
                f, m, r = (rng.uniform(*ASSUMED[p], k) for p in ("f", "m", "r"))
            c, j, n, none = tot[:, 0], tot[:, 1], tot[:, 2], tot[:, 3]
            d = pd.DataFrame({"country": names, "marked": (1 - f) * c, "unmarked": (j + f * c) * r,
                              "windows": n, "none": (1 - m) * none}, index=names).join(info)
            d["judged"] = d.marked + d.unmarked
            d["u"] = d.unmarked / d.judged
            d["s"] = d.none / d.windows
            d["x"] = logit_h(d.none, d.windows)
            full = d.dropna(subset=["log_gdp", "urban_pct", "traffic_mortality"])
            try:
                e = {"beta_plain": float(qb_fit(d, "u ~ x").params.x),
                     "beta_controls": float(qb_fit(full, f"u ~ x + {CONTROLS}").params.x),
                     "pp_plain": 10 * float(wls_fit(d, "u ~ s").params.s),
                     "pp_controls": 10 * float(wls_fit(full, f"u ~ s + {CONTROLS}").params.s)}
                lpsi = np.log(((d.marked + 0.5) / (d.unmarked + 0.5)) / ((d.windows - d.none + 0.5) / (d.none + 0.5)))
                e["pooled_psi"] = math.exp(reml(lpsi.to_numpy(), d.log_psi_var.to_numpy())["mu"])
            except Exception:  # noqa: BLE001
                continue
            out.append({"scenario": scen, **e})
    dr = pd.DataFrame(out)
    rows, detail = [], {"draws_per_scenario": draws, "assumed": ASSUMED, "seed": SEED}
    for scen, g in dr.groupby("scenario", sort=False):
        detail[scen] = {"replicates": len(g)}
        for col, scale in (("beta_plain", "beta_logit_u_on_logit_s"), ("beta_controls", "beta_logit_u_on_logit_s"),
                           ("pp_plain", "pp_of_u_per_10_points_of_s"), ("pp_controls", "pp_of_u_per_10_points_of_s"),
                           ("pooled_psi", "psi")):
            v = g[col].to_numpy()
            lo, mid, hi = np.percentile(v, [2.5, 50, 97.5])
            ref = 1.0 if col == "pooled_psi" else 0.0
            p = 2 * min((v <= ref).mean(), (v >= ref).mean())
            extra = {}
            if col.startswith("beta"):
                extra["p_vs_1"] = float(2 * min((v <= 1).mean(), (v >= 1).mean()))
            rows.append(row("country", audit, "label_error_probabilistic", f"{scen}: {col}", len(names),
                            float(mid), float(lo), float(hi), float(p), scale, replicates=len(g), **extra))
            detail[scen][col] = [float(lo), float(mid), float(hi)]
    return rows, detail


# ---------------------------------------------------------------- norms

def norms(tables: dict, measures: pd.DataFrame) -> tuple[list, dict]:
    rows = []
    extra_cols = [m for m in MEASURES if m not in ("trust_pct", "illegal", "enforced")]
    for audit, t in tables.items():
        data = t.merge(measures[["country"] + extra_cols], on="country", how="left")
        block = []
        for measure, label in MEASURES.items():
            for spec, form in (("with logit s, log GDP, urban share, road deaths", f"x + {CONTROLS}"),
                               ("with logit s only", "x")):
                d = data.dropna(subset=[measure, "log_gdp", "urban_pct", "traffic_mortality"]).copy()
                d["z"] = (d[measure] - d[measure].mean()) / d[measure].std()
                f = qb_fit(d, f"u ~ {form} + z")
                b, se = float(f.params.z), float(f.bse.z)
                r = row("country", audit, "norms_odds_ratio_per_sd", f"{label}; {spec}", len(d), math.exp(b),
                        math.exp(b - Z95 * se), math.exp(b + Z95 * se), float(f.pvalues.z), "odds_ratio_per_sd",
                        measure=measure, ci90_low=math.exp(b - Z90 * se), ci90_high=math.exp(b + Z90 * se),
                        beta_logit_s=float(f.params.x))
                r["equivalent_0.8_1.25"] = bool(BOUNDS[0] < r["ci90_low"] and r["ci90_high"] < BOUNDS[1])
                block.append(r)
        b = pd.DataFrame(block)
        b["spec_key"] = b.specification.str.split("; ").str[-1]
        b["p_bh"] = b.groupby("spec_key", group_keys=False).p.apply(bh)
        rows += b.drop(columns="spec_key").to_dict("records")
    return rows, {"bounds": BOUNDS, "measures": MEASURES,
                  "note": "share outcome specified after the rate results were seen"}


# ---------------------------------------------------------------- robustness

def robustness(tables: dict, perms: int = 2000) -> tuple[list, dict]:
    rows, detail = [], {}
    controls = {"none": "", "gdp": " + log_gdp", "gdp_urban_deaths": f" + {CONTROLS}",
                "gdp_urban_deaths_continent": f" + {CONTROLS} + C(continent)"}
    preds = {"s": ("none", "windows"), "needs_share": ("needs", "windows"), "s_demand": ("needs", "demand_windows")}
    curve = []
    for audit, t in tables.items():
        t = t.dropna(subset=["log_gdp", "urban_pct", "traffic_mortality"])
        top3 = list(t.sort_values("rate", ascending=False).country[:3])
        samples = {"all": t, "no_capital_first": t[~t.country.isin(CAPITALS_FIRST)],
                   "at_least_50h": t[t.hours >= 50], "no_top3_rate": t[~t.country.isin(top3)]}
        for (cname, cform), (sname, sub), (pname, (k, n)) in itertools.product(
                controls.items(), samples.items(), preds.items()):
            d = sub.assign(x=logit_h(sub[k], sub[n]), s=sub[k] / sub[n])
            f = qb_fit(d, f"u ~ x{cform}")
            g = wls_fit(d, f"u ~ s{cform}")
            spec = f"controls={cname}; sample={sname}; predictor={pname}"
            r1 = slope_rows(f, "x", "country", audit, "specification_curve_slope", spec, len(d))[0]
            r2 = pp_row(g, "s", "country", audit, "specification_curve_pp_linear", spec, len(d))
            rows += [r1, r2]
            curve.append({"audit_model": audit, "controls": cname, "sample": sname, "predictor": pname, "n": len(d),
                          "beta": r1["estimate"], "beta_low": r1["low"], "beta_high": r1["high"],
                          "pp": r2["estimate"], "pp_low": r2["low"], "pp_high": r2["high"]})
    c = pd.DataFrame(curve)
    detail["curve"] = {"specifications_per_estimand": len(c),
                       "beta_ci_above_0": int((c.beta_low > 0).sum()), "beta_ci_includes_1": int(
                           ((c.beta_low <= 1) & (c.beta_high >= 1)).sum()),
                       "beta_ci_above_1": int((c.beta_low > 1).sum()), "beta_range": [c.beta.min(), c.beta.max()],
                       "beta_median": float(c.beta.median()), "pp_ci_above_0": int((c.pp_low > 0).sum()),
                       "pp_range": [c.pp.min(), c.pp.max()], "pp_median": float(c.pp.median()),
                       "by_model": {m: {"beta_ci_above_1": int((g.beta_low > 1).sum()),
                                        "beta_ci_includes_1": int(((g.beta_low <= 1) & (g.beta_high >= 1)).sum()),
                                        "n": len(g)} for m, g in c.groupby("audit_model")}}
    detail["curve_table"] = c
    for audit, t in tables.items():
        d = t.copy()
        b0 = float(qb_fit(d, "u ~ x").params.x)
        rng = np.random.default_rng(SEED)
        across, within = [], []
        for _ in range(perms):
            across.append(float(qb_fit(d.assign(x=rng.permutation(d.x.to_numpy())), "u ~ x").params.x))
            xw = d.groupby("continent").x.transform(lambda v: rng.permutation(v.to_numpy()))
            within.append(float(qb_fit(d.assign(x=xw), "u ~ x").params.x))
        for name, vals in (("s permuted across countries", across), ("s permuted within continents", within)):
            vals = np.array(vals)
            p = (1 + (np.abs(vals) >= abs(b0)).sum()) / (perms + 1)
            rows.append(row("country", audit, "permutation_test_slope", name, len(d), b0,
                            *np.percentile(vals, [2.5, 97.5]).tolist(), float(p), "beta_logit_u_on_logit_s",
                            note="low/high: 95% range of the permutation distribution"))
        d = d.assign(claims=d.judged + d.rejected, rej=d.rejected / (d.judged + d.rejected))
        f = smf.glm("rej ~ x", d, family=sm.families.Binomial(), var_weights=d.claims).fit(scale="X2",
                                                                                           cov_type="HC0")
        b, se = float(f.params.x), float(f.bse.x)
        rows.append(row("country", audit, "pipeline_check_rejected_share", "share of stage-2 claims rejected on "
                        "logit s (not a clean negative control)", len(d), b, b - Z95 * se, b + Z95 * se,
                        float(f.pvalues.x), "slope_logit_rejected_on_logit_s"))
    return rows, detail


# ---------------------------------------------------------------- main

def load(args) -> tuple:
    tables, cities, locs = {}, {}, {}
    for audit in AUDITS:
        t = pd.read_csv(args.countries.format(audit=audit))
        t["u"] = t.unmarked / t.judged
        t["x"] = logit_h(t.none, t.windows)
        tables[audit] = t
        cities[audit] = pd.read_csv(args.cities.format(audit=audit))
        locs[audit] = pd.read_csv(args.localities.format(audit=audit))
    return tables, cities, locs, pd.read_csv(args.measures)


def add_x_var(tables: dict, segments, windows_by_audit: dict, boot: int = 2000) -> dict:
    out = {}
    for audit, t in tables.items():
        totals = bootstrap_units(segment_arrays(segments, windows_by_audit[audit], ["country"]), boot, SEED)
        var = {c: float(np.var(logit_h(v[:, 3], v[:, 2]))) for c, v in totals.items()}
        t["x_var"] = t.country.map(var)
        out[audit] = {"median_var_logit_s": float(t.x_var.median()), "var_of_logit_s": float(t.x.var()),
                      "reliability": float(1 - t.x_var.mean() / t.x.var())}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    res = Path("work")
    parser.add_argument("--countries", default=str(res / "countries/A1_countries_{audit}.csv"))
    parser.add_argument("--cities", default=str(res / "countries/A5_cities_{audit}.csv"))
    parser.add_argument("--localities", default=str(res / "localities/J_localities_primary_{audit}.csv"))
    parser.add_argument("--measures", default=str(res / "country_measures/country_measures.csv"))
    parser.add_argument("--windows", type=Path, default=Path("results/audit_windows.csv"))
    parser.add_argument("--summaries", nargs="+", type=Path,
                        default=sorted(Path("paper_data/stats").glob("summary_*.json")))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--parts", nargs="+", default=["preference", "countries", "localities", "label_error",
                                                       "norms", "robustness", "table"])
    parser.add_argument("--boot", type=int, default=2000)
    parser.add_argument("--draws", type=int, default=1000, help="draws per scenario of the probabilistic analysis")
    parser.add_argument("--mcmc-warmup", type=int, default=1500)
    parser.add_argument("--mcmc-draws", type=int, default=2000)
    args = parser.parse_args()
    out = args.output_dir
    (out / "parts").mkdir(parents=True, exist_ok=True)
    tables, cities, locs, measures = load(args)
    segments = windows_by_audit = None
    if set(args.parts) & {"countries", "label_error", "latent"}:
        segments = load_segments(args.summaries)
        windows_by_audit = {a: load_windows(args.windows, a) for a in AUDITS}
        xv = add_x_var(tables, segments, windows_by_audit, args.boot)
        (out / "parts" / "logit_s_sampling_variance.json").write_text(json.dumps(xv, indent=1))
        for audit, t in tables.items():
            check = segment_arrays(segments, windows_by_audit[audit], ["country"])
            tot = pd.DataFrame({c: v.sum(axis=0)[:4] for c, v in check.items()}, index=["m", "u", "n", "k"]).T
            tt = t.set_index("country")
            assert np.allclose(tot.loc[tt.index, "u"], tt.unmarked) and np.allclose(tot.loc[tt.index, "k"], tt.none)
    steps = {"preference": lambda: preference(tables, cities, measures),
             "countries": lambda: countries(tables, args.boot),
             "localities": lambda: localities(locs, args.boot),
             "latent": lambda: latent(segments, windows_by_audit, locs, args.mcmc_warmup, args.mcmc_draws),
             "label_error": lambda: label_error(tables, locs, segments, windows_by_audit, args.draws),
             "norms": lambda: norms(tables, measures),
             "robustness": lambda: robustness(tables, args.boot)}
    for part, fn in steps.items():
        if part not in args.parts:
            continue
        rows, detail = fn()
        if isinstance(detail, dict) and "curve_table" in detail:
            detail.pop("curve_table").to_csv(out / "specification_curve_share.csv", index=False)
        (out / "parts" / f"{part}.json").write_text(json.dumps({"rows": rows, "detail": detail}, indent=1,
                                                               default=float), encoding="utf-8")
        print(part, "done", len(rows), "rows", flush=True)
    if "table" in args.parts:
        rows, details = [], {}
        for part in steps:
            p = out / "parts" / f"{part}.json"
            if p.is_file():
                j = json.loads(p.read_text())
                rows += [{"part": part, **r} for r in j["rows"]]
                details[part] = j["detail"]
        table = pd.DataFrame(rows)
        lead = ["part", "unit", "audit_model", "analysis", "specification", "n", "scale", "estimate", "low", "high",
                "p", "p_vs_1"]
        table = table[lead + [c for c in table.columns if c not in lead]]
        table.to_csv(out / "primary_models.csv", index=False, float_format="%.6g")
        settings = {"seed": SEED, "country_bootstrap_for_calibration": args.boot,
                    "segment_bootstrap_for_var_logit_s": args.boot, "permutations": args.boot,
                    "probabilistic_draws_per_scenario": args.draws,
                    "ame_interval": "bootstrap over countries (resampled clusters for localities)",
                    "mcmc": {"warmup": args.mcmc_warmup, "draws": args.mcmc_draws, "chains": 4},
                    "f_grid": F_GRID, "assumed_error_ranges": ASSUMED, "equivalence_bounds": BOUNDS,
                    "controls": CONTROLS, "inputs": {k: str(getattr(args, k)) for k in
                                                     ("countries", "cities", "localities", "measures", "windows")},
                    "robust_errors": "HC0 for countries; clustered by country for localities"}
        (out / "primary_models.json").write_text(json.dumps({"settings": settings, "details": details}, indent=1,
                                                            default=float), encoding="utf-8")
        print("table", len(table), "rows")


if __name__ == "__main__":
    main()
