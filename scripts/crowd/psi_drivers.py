"""Where is the concentration of crossings at facilities weaker? log psi against crossing spacing and norm measures.

Added after review (planned before its results were seen). psi is the odds of a crossing at a facility divided by the
odds of a street window with one: psi = ((M + 0.5) / (U + 0.5)) / ((W - K + 0.5) / (K + 0.5)) for U unmarked and M
marked crossings, W audit windows of which K show no facility (as primary_followup.pooled_psi). Under a constant psi
the slope of logit u on logit s is 1; a slope above 1 means psi is smaller where facilities are scarce. This script

  slope        the slope of logit u on logit s with its test against 1 (between countries without and with controls,
               localities within countries; primary_followup.estimates), per audit model
  countries    random-effects meta-regression of log psi (sampling variance log_psi_var of the country table, between-
               country variance by the method of moments, z tests) on
                 the spacing of mapped crossings, log road metres per marked or signalised crossing node pooled over
                 the country's 5 km circles (1000 / exp(x) of the map analysis' country table), per SD,
                 each of the 16 norm measures of the norms analysis (primary_analysis.MEASURES), per SD,
               side by side on the same countries: spacing alone, the measure alone, both; each without and with the
               controls of the norms analysis (log GDP, urban share, road deaths); Benjamini-Hochberg over the 16
               measures per specification
  localities   log psi of each locality (windows >= MIN_WINDOWS) on log spacing with country fixed effects, weights 1 /
               variance, errors clustered by country; without and with log population; spacing per within-country SD

Both audit models. Effects as ratios of psi per SD. Association only.

    uv run --no-project -p 3.12 --with 'pandas>=3' --with statsmodels --with scipy \
        python scripts/crowd/psi_drivers.py --output-dir work/psi_drivers
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))

from osm_provision_models import keep_multi, locality_table, mapping_population, with_x  # noqa: E402
from primary_analysis import AUDITS, CONTROLS, MEASURES, Z95, bh, locality_sample, logit_h  # noqa: E402
from primary_followup import estimates  # noqa: E402

CONTROL_COLUMNS = ["log_gdp", "urban_pct", "traffic_mortality"]
MIN_WINDOWS = 5


# ---------------------------------------------------------------- pure helpers (tested)

def log_psi(unmarked, marked, windows, none) -> np.ndarray:
    U, M, W, K = (np.asarray(a, float) for a in (unmarked, marked, windows, none))
    return np.log(((M + 0.5) / (U + 0.5)) / ((W - K + 0.5) / (K + 0.5)))


def log_psi_variance(unmarked, marked, windows, none) -> np.ndarray:
    U, M, W, K = (np.asarray(a, float) for a in (unmarked, marked, windows, none))
    return 1 / (U + 0.5) + 1 / (M + 0.5) + 1 / (W - K + 0.5) + 1 / (K + 0.5)


def meta_regression(y, v, X) -> dict:
    """Random-effects meta-regression, method-of-moments tau^2 (DerSimonian and Laird for regression).
    X includes the constant. Returns coefficients, standard errors, tau^2 and the residual Q."""
    y, v, X = np.asarray(y, float), np.asarray(v, float), np.asarray(X, float)
    w = 1 / v
    W = np.diag(w)
    xtwx = np.linalg.inv(X.T @ W @ X)
    b = xtwx @ X.T @ W @ y
    q = float(((y - X @ b) ** 2 * w).sum())
    k, p = X.shape
    trace = float(w.sum() - np.trace(xtwx @ X.T @ np.diag(w ** 2) @ X))
    tau2 = max(0.0, (q - (k - p)) / trace) if trace > 0 else 0.0
    w2 = 1 / (v + tau2)
    cov = np.linalg.inv(X.T @ np.diag(w2) @ X)
    b2 = cov @ X.T @ np.diag(w2) @ y
    return {"b": b2, "se": np.sqrt(np.diag(cov)), "tau2": tau2, "q": q, "k": k, "p": p}


def ratio_row(b: float, se: float) -> dict:
    return {"ratio_per_sd": math.exp(b), "low": math.exp(b - Z95 * se), "high": math.exp(b + Z95 * se),
            "p": float(2 * stats.norm.sf(abs(b / se)))}


# ---------------------------------------------------------------- data

def country_data(countries: str, map_countries: str, measures: Path, audit: str) -> pd.DataFrame:
    t = pd.read_csv(countries.format(audit=audit))
    t["u"] = t.unmarked / t.judged
    t["x"] = logit_h(t.none, t.windows)
    t["lpsi"] = log_psi(t.unmarked, t.marked, t.windows, t.none)
    t["vpsi"] = t.log_psi_var
    mc = pd.read_csv(map_countries.format(audit=audit))[["country", "xo"]]
    t = t.merge(mc, on="country", how="left")
    t["log_spacing"] = math.log(1000) - t.xo
    extra = [m for m in MEASURES if m not in t.columns]
    return t.merge(pd.read_csv(measures)[["country"] + extra], on="country", how="left")


def z(s: pd.Series) -> pd.Series:
    return (s - s.mean()) / s.std()


# ---------------------------------------------------------------- parts

def slopes(countries: str, localities: str) -> pd.DataFrame:
    rows = []
    for audit in AUDITS:
        t = pd.read_csv(countries.format(audit=audit))
        t["u"] = t.unmarked / t.judged
        t["x"] = logit_h(t.none, t.windows)
        targets = {"between countries": (t, "country_plain"),
                   "between countries with controls": (t.dropna(subset=CONTROL_COLUMNS), "country_controls"),
                   "localities within countries": (locality_sample(pd.read_csv(localities.format(audit=audit)), 1),
                                                   "within")}
        for name, (d, kind) in targets.items():
            e = estimates(d, kind)
            rows.append({"key": f"{audit}|{name}", "audit_model": audit, "target": name, "n": e.get("n_beta", len(d)),
                         "beta": e["beta"], "beta_low": e["beta_low"], "beta_high": e["beta_high"],
                         "p_vs_0": e["beta_p"], "p_vs_1": e["beta_p_vs_1"]})
    return pd.DataFrame(rows)


def country_models(data: dict) -> pd.DataFrame:
    rows = []
    for audit, t in data.items():
        def fit(d, terms, spec, measure="", label=""):
            X = np.column_stack([np.ones(len(d))] + [d[c].to_numpy(float) for c in terms])
            m = meta_regression(d.lpsi, d.vpsi, X)
            for i, term in enumerate(terms, start=1):
                if term not in ("z_spacing", "z_measure"):
                    continue
                rows.append({"key": f"{audit}|{spec}|{measure or 'none'}|{term}", "audit_model": audit,
                             "specification": spec, "measure": measure, "measure_label": label, "term": term,
                             "n": len(d), "tau2": m["tau2"], **ratio_row(float(m["b"][i]), float(m["se"][i]))})

        base = t.dropna(subset=["log_spacing"]).copy()
        base["z_spacing"] = z(base.log_spacing)
        fit(base, ["z_spacing"], "spacing alone, all countries")
        bc = base.dropna(subset=CONTROL_COLUMNS).copy()
        bc["z_spacing"] = z(bc.log_spacing)
        fit(bc, ["z_spacing", *CONTROL_COLUMNS], "spacing with controls, all countries with controls")
        for measure, label in MEASURES.items():
            d = base.dropna(subset=[measure, *CONTROL_COLUMNS]).copy()
            d["z_spacing"], d["z_measure"] = z(d.log_spacing), z(d[measure])
            for suffix, controls in (("", []), (" with controls", CONTROL_COLUMNS)):
                fit(d, ["z_spacing", *controls], "spacing alone" + suffix, measure, label)
                fit(d, ["z_measure", *controls], "measure alone" + suffix, measure, label)
                fit(d, ["z_spacing", "z_measure", *controls], "spacing and measure" + suffix, measure, label)
    out = pd.DataFrame(rows)
    out["p_bh"] = np.nan
    m = out.measure != ""
    for (audit, spec, term), g in out[m].groupby(["audit_model", "specification", "term"]):
        out.loc[g.index, "p_bh"] = bh(g.p)
    return out


def locality_models(osm: Path, localities: str, mapping: Path) -> pd.DataFrame:
    rows = []
    population = mapping_population(mapping)
    for audit in AUDITS:
        d = with_x(locality_table(pd.read_csv(osm), Path(localities.format(audit=audit)), population, 5))
        d = keep_multi(d[(d.N >= MIN_WINDOWS)])
        d["lpsi"] = log_psi(d.unmarked, d.marked, d.N, d.k)
        d["w"] = 1 / log_psi_variance(d.unmarked, d.marked, d.N, d.k)
        d["log_spacing"] = math.log(1000) - d.xo
        sd = float((d.log_spacing - d.groupby("country").log_spacing.transform("mean")).std())
        for spec, formula, sub in (("country effects", "lpsi ~ log_spacing + C(country)", d),
                                   ("country effects and log population",
                                    "lpsi ~ log_spacing + log_population + C(country)",
                                    d.dropna(subset=["log_population"]))):
            sub = keep_multi(sub)
            groups = {"groups": pd.factorize(sub.country)[0]}
            f = smf.wls(formula, sub, weights=sub.w).fit(cov_type="cluster", cov_kwds=groups)
            b, se = float(f.params.log_spacing) * sd, float(f.bse.log_spacing) * sd
            rows.append({"key": f"{audit}|{spec}", "audit_model": audit, "specification": spec, "n": len(sub),
                         "countries": int(sub.country.nunique()), "min_windows": MIN_WINDOWS,
                         "within_sd_log_spacing": sd, **ratio_row(b, se)})
    return pd.DataFrame(rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--countries", required=True, help="country table, {audit}")
    p.add_argument("--map-countries", required=True, help="country table of the map analysis (with xo), {audit}")
    p.add_argument("--localities", required=True, help="locality table, {audit}")
    p.add_argument("--measures", type=Path, required=True)
    p.add_argument("--osm", type=Path, required=True)
    p.add_argument("--mapping", type=Path, default=Path("mapping.csv"))
    p.add_argument("--output-dir", type=Path, required=True)
    a = p.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=True)

    s = slopes(a.countries, a.localities)
    s.to_csv(a.output_dir / "slope_against_one.csv", index=False)
    data = {audit: country_data(a.countries, a.map_countries, a.measures, audit) for audit in AUDITS}
    c = country_models(data)
    c.to_csv(a.output_dir / "psi_countries.csv", index=False)
    lo = locality_models(a.osm, a.localities, a.mapping)
    lo.to_csv(a.output_dir / "psi_localities.csv", index=False)
    spaced = {k: int(v.log_spacing.notna().sum()) for k, v in data.items()}
    summary = {"planned": "added after review, before its results were seen", "min_windows_locality": MIN_WINDOWS,
               "controls": CONTROLS, "countries_with_spacing": spaced}
    (a.output_dir / "psi_drivers.json").write_text(json.dumps(summary, indent=1))

    for _, r in s.iterrows():
        print(f"slope {r.key}: {r.beta:.2f} ({r.beta_low:.2f}-{r.beta_high:.2f}), n {r.n}, P vs 1 {r.p_vs_1:.3g}")
    for _, r in c[c.measure == ""].iterrows():
        print(f"psi {r.key}: {r.ratio_per_sd:.2f} ({r.low:.2f}-{r.high:.2f}) P {r.p:.3g}, n {r.n}")
    w = c[(c.specification == "spacing and measure with controls")]
    for _, r in w.iterrows():
        print(f"psi {r.key}: {r.ratio_per_sd:.2f} ({r.low:.2f}-{r.high:.2f}) P {r.p:.3g} BH {r.p_bh:.3g}, n {r.n}")
    for _, r in lo.iterrows():
        print(f"psi locality {r.key}: {r.ratio_per_sd:.2f} ({r.low:.2f}-{r.high:.2f}) P {r.p:.3g}, n {r.n}")


if __name__ == "__main__":
    main()
