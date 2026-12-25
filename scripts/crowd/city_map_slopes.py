"""Unmarked share against OpenStreetMap crossing provision between localities of one country.

Reads the per-circle OpenStreetMap counts (`D_osm_locality_measures.csv`, written by osm_provision.py) and the
per-locality crossing counts, and reports for the 5 km circles:

- the pooled within-country slope of logit u on x = log((marked + signalised nodes + 0.5) / km of road), country
  fixed effects, quasi-binomial with weights U + M, errors clustered by country (as osm_provision_models.py);
- that slope as an odds ratio and in percentage points of u per within-country SD of x;
- leave one country out, a bootstrap over whole countries, an empirical-logit fit and a fit with log population;
- one slope per country for the countries with at least 10 localities, their random-effects mean and a figure;
- between countries: Spearman correlations of the map measure with the unmarked share and with the audit;
- exploratory: the within-country slope by World Bank income group (current classification).

Countries whose localities have no unmarked crossing, or none at a marking, carry no information on a within-country
slope (their country effect has no finite estimate): they are left out of every logit fit with country effects and
every bootstrap replicate (scripts/crowd/country_effects.py), and the output names them and gives the number of
localities that contribute. The empirical-logit fit is linear and keeps every country.

Association only. Deterministic apart from the bootstrap (seed recorded in the output).

    uv run --no-project -p 3.12 --with 'pandas>=3' --with statsmodels --with scipy --with plotly --with kaleido \
        python scripts/crowd/city_map_slopes.py --output-dir work/city_map
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.meta_analysis import combine_effects

sys.path.insert(0, str(Path(__file__).resolve().parent))

from country_effects import fe_sample  # noqa: E402
from osm_provision_models import (Z95, keep_multi, locality_table, mapping_population, qb,  # noqa: E402
                                  result, with_x, within_sd)
from figure_files import save_plotly  # noqa: E402

MIN_LOCALITIES = 10


def informative(comp: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """The localities of countries with both unmarked crossings and crossings at a marking (then countries with at
    least two such localities), and the countries left out (scripts/crowd/country_effects.py)."""
    kept, left_out = fe_sample(comp)
    return keep_multi(kept), left_out


def fast_slope(d: pd.DataFrame) -> float:
    """Point estimate of the x slope with country fixed effects (no standard errors needed)."""
    dummies = pd.get_dummies(d["cid"], drop_first=True, dtype=float).to_numpy()
    design = np.column_stack([np.ones(len(d)), d["xo"].to_numpy(), dummies])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sm.GLM(d["u"].to_numpy(), design, family=sm.families.Binomial(),
                     var_weights=d["judged"].to_numpy()).fit()
    return float(fit.params[1])


def per_sd(row: dict, sd: float, dens: float) -> dict:
    return {"within_country_sd": sd, "or_per_sd": math.exp(row["slope"] * sd),
            "or_per_sd_low": math.exp(row["low"] * sd), "or_per_sd_high": math.exp(row["high"] * sd),
            "pp_per_sd": 100 * row["slope"] * sd * dens, "pp_per_sd_low": 100 * row["low"] * sd * dens,
            "pp_per_sd_high": 100 * row["high"] * sd * dens}


def country_slopes(comp: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for country, g in comp.groupby("country"):
        if len(g) < MIN_LOCALITIES:
            continue
        row = {"country": country, "localities": len(g), "judged": int(g.judged.sum()),
               "unmarked": int(g.unmarked.sum())}
        if g.unmarked.sum() == 0 or g.unmarked.sum() == g.judged.sum():
            row["note"] = "u constant, slope not estimable"
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit = smf.glm("u ~ xo", g, family=sm.families.Binomial(), var_weights=g["judged"]).fit(scale="X2")
            b, se = float(fit.params["xo"]), float(fit.bse["xo"])
            row.update({"slope": b, "se": se, "low": b - Z95 * se, "high": b + Z95 * se,
                        "p": float(fit.pvalues["xo"])})
        rows.append(row)
    return pd.DataFrame(rows)


def figure(slopes: pd.DataFrame, pooled: dict, re_mean: dict, out: Path) -> None:
    import plotly.graph_objects as go
    s = slopes.dropna(subset=["slope"]).sort_values("slope", ascending=False).reset_index(drop=True)
    labels = [f"{c} ({n})" for c, n in zip(s.country, s.localities)]
    fig = go.Figure()
    fig.add_vrect(x0=pooled["low"], x1=pooled["high"], fillcolor="#2a6fdb", opacity=0.15, line_width=0)
    fig.add_vline(x=pooled["slope"], line_color="#2a6fdb", line_width=2)
    fig.add_vline(x=0, line_color="#555555", line_dash="dash", line_width=1)
    fig.add_trace(go.Scatter(
        x=s.slope, y=labels, mode="markers", marker={"color": "#222222", "size": 6},
        error_x={"type": "data", "symmetric": False, "array": s.high - s.slope, "arrayminus": s.slope - s.low,
                 "color": "#888888", "thickness": 1, "width": 0},
        hovertemplate="%{y}: %{x:.2f}<extra></extra>", showlegend=False))
    fig.add_annotation(x=pooled["slope"], y=1.0, yref="paper", yanchor="bottom", showarrow=False,
                       text=f"pooled within countries {pooled['slope']:.2f} ({pooled['low']:.2f} to "
                            f"{pooled['high']:.2f}); random-effects mean {re_mean['mean']:.2f}",
                       font={"size": 10, "color": "#2a6fdb"})
    x_range = [max(-4, float(s.low.min()) - 0.1), min(3, float(s.high.max()) + 0.1)]
    fig.update_xaxes(title_text="slope of logit jaywalking share per unit of log(crossing nodes per km), 5 km",
                     range=x_range)
    fig.update_yaxes(autorange="reversed", tickfont={"size": 9})
    fig.update_layout(template="simple_white", width=760, height=max(520, 15 * len(s) + 140),
                      margin={"l": 170, "r": 20, "t": 50, "b": 60}, font={"size": 10})
    fig.write_html(out / "city_map_slopes.html", include_plotlyjs=True)
    save_plotly(fig, out / "city_map_slopes.png", scale=3)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    res = Path("work")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--osm", type=Path, default=res / "map/D_osm_locality_measures.csv")
    parser.add_argument("--localities", type=Path, default=res / "localities/J_localities_primary_qwen.csv",
                        help="the unmarked and judged counts are the same in the Qwen and Gemma tables")
    parser.add_argument("--country-table", default=str(res / "map/D_countries_{audit}.csv"))
    parser.add_argument("--measures", type=Path, default=res / "country_measures/country_measures.csv")
    parser.add_argument("--mapping", type=Path, default=Path("mapping.csv"))
    parser.add_argument("--boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    osm = pd.read_csv(args.osm)
    population = mapping_population(args.mapping)
    table = keep_multi(with_x(locality_table(osm, args.localities, population, 5)))
    comp, left_out = informative(table)
    out: dict = {"settings": {"radius_km": 5, "boot": args.boot, "seed": args.seed,
                              "min_localities_per_country_slope": MIN_LOCALITIES},
                 "localities_contributing": len(comp), "countries_contributing": int(comp.country.nunique()),
                 "countries_left_out_u_constant": left_out}

    # pooled within-country slope, per SD and in points
    # the likelihood uses the contributing localities (n); the SD of x and the average over the sample use every
    # analysed locality (n_analysed), a left-out one at its fitted share (0 or 1)
    fit = qb(comp, "u ~ xo + C(country)", "judged", "country")
    pooled = result(fit, "xo", comp)
    pooled["n_analysed"] = len(table)
    mu = np.asarray(fit.fittedvalues)
    dens = float(np.sum(mu * (1 - mu)) / len(table))
    sd = within_sd(table, "xo")
    pooled.update(per_sd(pooled, sd, dens))
    pooled["mean_mu_1_minus_mu"] = dens
    pooled["pp_per_sd_contributing"] = per_sd(pooled, sd, float(np.mean(mu * (1 - mu))))["pp_per_sd"]
    out["within_country"] = pooled

    # leave one country out
    loo = {c: result(qb(comp[comp.country != c], "u ~ xo + C(country)", "judged", "country"), "xo",
                     comp[comp.country != c])["slope"] for c in table.country.unique()}
    out["leave_one_country_out"] = {"min": min(loo.values()), "max": max(loo.values()),
                                    "argmin": min(loo, key=loo.get), "argmax": max(loo, key=loo.get)}

    # bootstrap over whole countries
    rng = np.random.default_rng(args.seed)
    countries = table.country.unique()  # drawn from all countries of the table; those left out are not fitted
    groups = {c: g for c, g in comp.groupby("country")}
    draws = []
    for _ in range(args.boot):
        pick = rng.choice(countries, size=len(countries), replace=True)
        d = pd.concat([groups[c].assign(cid=i) for i, c in enumerate(pick) if c in groups], ignore_index=True)
        draws.append(fast_slope(d))
    draws = np.array(draws)
    out["country_bootstrap"] = {"replicates": len(draws), "low": float(np.percentile(draws, 2.5)),
                                "high": float(np.percentile(draws, 97.5)), "median": float(np.median(draws))}

    # empirical logit, weighted least squares, clustered by country (a linear fit: every country of the table)
    e = table.assign(elogit=np.log((table.unmarked + 0.5) / (table.judged - table.unmarked + 0.5)),
                     w=1 / (1 / (table.unmarked + 0.5) + 1 / (table.judged - table.unmarked + 0.5)))
    fe = smf.wls("elogit ~ xo + C(country)", e, weights=e.w).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(e.country)[0]})
    out["empirical_logit"] = result(fe, "xo", e)

    # with log population of the locality
    pop = keep_multi(comp.dropna(subset=["log_population"]))
    fp = qb(pop, "u ~ xo + log_population + C(country)", "judged", "country")
    out["with_log_population"] = result(fp, "xo", pop)
    out["with_log_population"]["n_analysed"] = len(keep_multi(table.dropna(subset=["log_population"])))
    out["with_log_population"]["log_population"] = result(fp, "log_population", pop)
    f0 = qb(pop, "u ~ xo + C(country)", "judged", "country")
    out["with_log_population"]["same_sample_without_population"] = result(f0, "xo", pop)

    # one slope per country, random-effects mean
    slopes = country_slopes(table)  # one country at a time, no country effects
    slopes.to_csv(args.output_dir / "city_map_slopes_by_country.csv", index=False, float_format="%.6g")
    ok = slopes.dropna(subset=["slope"])
    meta = {}
    for method in ("chi2", "iterated"):  # DerSimonian-Laird, Paule-Mandel
        m = combine_effects(ok.slope.to_numpy(), (ok.se ** 2).to_numpy(), method_re=method, use_t=True)
        frame = m.summary_frame()
        meta[method] = {"mean": float(frame.loc["random effect", "eff"]),
                        "low": float(frame.loc["random effect", "ci_low"]),
                        "high": float(frame.loc["random effect", "ci_upp"]), "tau2": float(m.tau2)}
    out["per_country"] = {"countries_with_min_localities": len(slopes), "estimable": len(ok),
                          "negative": int((ok.slope < 0).sum()),
                          "negative_interval_below_0": int((ok.high < 0).sum()),
                          "positive_interval_above_0": int((ok.low > 0).sum()),
                          "positive": ok.loc[ok.slope >= 0, "country"].tolist(),
                          "random_effects_dersimonian_laird_t": meta["chi2"],
                          "random_effects_paule_mandel_t": meta["iterated"]}
    figure(slopes, pooled, meta["chi2"], args.output_dir)

    # between countries
    between = {}
    for audit in ("qwen", "gemma"):
        ct = pd.read_csv(args.country_table.format(audit=audit))
        rho_u = stats.spearmanr(ct.xo, ct.u_share)
        rho_a = stats.spearmanr(ct.xo, ct.fac)
        between[audit] = {"n": len(ct), "spearman_map_unmarked_share": float(rho_u[0]),
                          "p_unmarked": float(rho_u[1]), "spearman_map_audit_facility_share": float(rho_a[0]),
                          "p_audit": float(rho_a[1])}
    out["between_countries"] = between

    # exploratory: within-country slope by World Bank income group
    measures = pd.read_csv(args.measures)[["country", "wb_income_group"]]
    every = table.merge(measures, on="country", how="left")
    out_inc = {"missing_income_group": sorted(every.loc[every.wb_income_group.isna(), "country"].unique().tolist())}
    inc = comp.merge(measures, on="country", how="left")
    for group, g in inc.dropna(subset=["wb_income_group"]).groupby("wb_income_group"):
        g = keep_multi(g)
        if g.country.nunique() < 2:
            continue
        out_inc[group] = result(qb(g, "u ~ xo + C(country)", "judged", "country"), "xo", g)
    ii = keep_multi(inc.dropna(subset=["wb_income_group"]))
    fi = qb(ii, "u ~ xo + xo:C(wb_income_group) + C(country)", "judged", "country")
    terms = [t for t in fi.params.index if t.startswith("xo:")]
    wald = fi.wald_test(" , ".join(f"{t} = 0" for t in terms), scalar=True)
    out_inc["interaction_wald"] = {"terms": terms, "statistic": float(wald.statistic), "df": len(terms),
                                   "p": float(wald.pvalue)}
    out["exploratory_by_income_group"] = out_inc

    (args.output_dir / "city_map_slopes.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
