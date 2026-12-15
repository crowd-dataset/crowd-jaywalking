"""Unmarked share against the spacing of formal crossings from OpenStreetMap, between localities of one country.

Exploratory. Same data, outcome and estimator as the within-country map slope (osm_provision_models.py,
city_map_slopes.py): per locality the unmarked share u = U / (U + M) of judged crossings, the map measure
x = log((marked + signalised crossing nodes + 0.5) / km of road) in the 5 km circle, quasi-binomial (weights U + M,
Pearson scale), country fixed effects, errors clustered by country, countries with at least two localities.
Spacing is the inverse of the density: road length per formal crossing node, in metres (spacing = 1000 / exp(x)).

  shape        x linear, a natural cubic spline in x (3 df) and one break point (hinge, chosen on a grid);
               compared by leave-one-country-out predictive deviance; fitted curve with 90% intervals
  spacing      predicted unmarked share at 1,000, 500, 250 and 125 m for a typical country (the country with the
               median country effect), with and without log population; only inside the 5th-95th percentile
  generality   slopes by World Bank income group and by continent with Wald tests of equal slopes; per-country
               slopes and their random-effects SD; main roads only; radii 2 and 10 km; >= 20 judged crossings
  completeness slope by the share of crossing nodes with a type (mapping completeness proxy); in the half of the
               countries where the street audit and the map agree best (each audit model)
  exposure     unmarked share and spacing by income group, countries and localities (bootstrap over countries)
  figure       the curve on a spacing axis with the localities, png and html (Plotly embedded)

Association only. Bootstrap seed recorded in the output.

    uv run --no-project -p 3.12 --with 'pandas>=3' --with statsmodels --with scipy --with plotly --with kaleido \
        python scripts/crowd/crossing_spacing.py --output-dir work/spacing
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
from scipy import stats
from statsmodels.stats.meta_analysis import combine_effects

sys.path.insert(0, str(Path(__file__).resolve().parent))

from city_map_slopes import country_slopes  # noqa: E402
from country_effects import ends, fe_sample, left_out_text, lower_median_name, median_value  # noqa: E402
from osm_provision_models import (Z95, keep_multi, locality_table, mapping_population, qb,  # noqa: E402
                                  result, with_x)
from figure_files import save_plotly  # noqa: E402

SPACINGS_M = (1000, 500, 250, 125)
Z90 = 1.644854
INCOME_ORDER = ("Low income", "Lower middle income", "Upper middle income", "High income")


# ---------------------------------------------------------------- pure helpers (tested)

def spacing_m(x):
    """Road metres per formal crossing node for x = log(nodes per km)."""
    return 1000.0 / np.exp(x)


def x_of_spacing(metres):
    return np.log(1000.0 / np.asarray(metres, dtype=float))


def spline_knots(x, df: int = 3) -> np.ndarray:
    """Boundary and interior knots of a natural cubic spline with df basis functions (no intercept), at quantiles."""
    return np.quantile(np.asarray(x, dtype=float), np.linspace(0, 1, df + 1))


def natural_spline_basis(x, knots) -> np.ndarray:
    """Natural cubic spline basis without the constant (Hastie, Tibshirani and Friedman, eq. 5.4 and 5.5).

    With K knots (two boundary knots included) it has K - 1 columns: x and K - 2 truncated-power terms; it is linear
    beyond the boundary knots.
    """
    x = np.asarray(x, dtype=float)
    k = np.asarray(knots, dtype=float)
    last = len(k) - 1

    def d(j):
        return (np.maximum(x - k[j], 0) ** 3 - np.maximum(x - k[last], 0) ** 3) / (k[last] - k[j])

    cols = [x] + [d(j) - d(last - 1) for j in range(last - 1)]
    return np.column_stack(cols)


def hinge_basis(x, break_point: float) -> np.ndarray:
    """x and the change of slope after the break point."""
    x = np.asarray(x, dtype=float)
    return np.column_stack([x, np.maximum(x - break_point, 0)])


def binomial_deviance(u, mu, weights) -> float:
    """Weighted binomial deviance of shares u against fitted shares mu."""
    u, mu, w = (np.asarray(a, dtype=float) for a in (u, mu, weights))
    mu = np.clip(mu, 1e-12, 1 - 1e-12)
    with np.errstate(divide="ignore", invalid="ignore"):
        a = np.where(u > 0, u * np.log(u / mu), 0.0)
        b = np.where(u < 1, (1 - u) * np.log((1 - u) / (1 - mu)), 0.0)
    return float(2 * np.sum(w * (a + b)))


def equal_slopes_wald(b: np.ndarray, cov: np.ndarray) -> tuple[float, int, float]:
    """Wald test that all slopes in b are equal (successive differences = 0)."""
    m = len(b)
    contrast = np.zeros((m - 1, m))
    for i in range(m - 1):
        contrast[i, i], contrast[i, i + 1] = 1, -1
    diff = contrast @ b
    stat = float(diff @ np.linalg.pinv(contrast @ cov @ contrast.T) @ diff)
    return stat, m - 1, float(stats.chi2.sf(stat, m - 1))


# ---------------------------------------------------------------- model fitting

class Shape:
    """A shape of x: its basis is built from training data only (knots, break point)."""

    def __init__(self, kind: str, x_train, u=None, weights=None, countries=None, x_all=None):
        """x_all: the x of every analysed locality (knots and candidate breaks depend on x alone); the fit data
        (x_train, u, weights, countries) may leave out countries without information."""
        self.kind = kind
        x_all = x_train if x_all is None else x_all
        if kind == "spline":
            self.knots = spline_knots(x_all)
        if kind == "break":
            self.break_point = choose_break(x_train, u, weights, countries, x_all)

    def basis(self, x) -> np.ndarray:
        if self.kind == "linear":
            return np.asarray(x, dtype=float).reshape(-1, 1)
        if self.kind == "spline":
            return natural_spline_basis(x, self.knots)
        return hinge_basis(x, self.break_point)


def expit(v):
    return 1 / (1 + np.exp(-np.asarray(v, dtype=float)))


def dummies(countries) -> tuple[np.ndarray, list]:
    codes, names = pd.factorize(pd.Series(countries), sort=True)
    out = np.zeros((len(codes), len(names)))
    out[np.arange(len(codes)), codes] = 1
    return out, list(names)


def glm_fit(u, design, weights, groups=None):
    model = sm.GLM(np.asarray(u, dtype=float), design, family=sm.families.Binomial(),
                   var_weights=np.asarray(weights, dtype=float))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if groups is None:
            return model.fit(scale="X2")
        return model.fit(scale="X2", cov_type="cluster", cov_kwds={"groups": pd.factorize(pd.Series(groups))[0]})


def choose_break(x, u, weights, countries, x_grid=None) -> float:
    """Break point on a grid of the 10th to 90th percentiles of x (of x_grid when given: every analysed locality),
    minimum deviance with country effects."""
    dm, _ = dummies(countries)
    best = (math.inf, None)
    for q in np.arange(0.10, 0.901, 0.05):
        c = float(np.quantile(x if x_grid is None else x_grid, q))
        fit = glm_fit(u, np.column_stack([hinge_basis(x, c), dm]), weights)
        if fit.deviance < best[0]:
            best = (fit.deviance, c)
    return best[1]


def fit_shape(d: pd.DataFrame, kind: str, extra: tuple = (), groups: bool = True):
    x_all = d.xo.to_numpy()
    d = fe_sample(d)[0]  # the likelihood leaves out countries without information (country_effects.py)
    shape = Shape(kind, d.xo.to_numpy(), d.u.to_numpy(), d.judged.to_numpy(), d.country.to_numpy(), x_all)
    dm, names = dummies(d.country)
    cols = [shape.basis(d.xo.to_numpy())] + [d[[c]].to_numpy() for c in extra] + [dm]
    fit = glm_fit(d.u, np.column_stack(cols), d.judged, d.country if groups else None)
    return shape, fit, names


def loco(d: pd.DataFrame, kind: str) -> dict:
    """Leave one country out: shape fitted on the other countries; held-out deviance with the held-out country's
    level re-estimated (shape as offset), and with the median country effect of the training fit."""
    refit, median_level = 0.0, 0.0
    for country in sorted(d.country.unique()):
        train, test = keep_multi(d[d.country != country]), d[d.country == country]
        shape, fit, names = fit_shape(train, kind, groups=False)
        p = shape.basis(train.xo.to_numpy()).shape[1]
        beta, levels = fit.params[:p], fit.params[p:]
        offset = shape.basis(test.xo.to_numpy()) @ beta
        low, high = ends(train)  # countries left out of the fit count at their end of the effects
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            f1 = sm.GLM(test.u.to_numpy(), np.ones((len(test), 1)), family=sm.families.Binomial(), offset=offset,
                        var_weights=test.judged.to_numpy()).fit()
        refit += binomial_deviance(test.u, f1.fittedvalues, test.judged)
        mu = expit(offset + median_value(levels, len(low), len(high)))
        median_level += binomial_deviance(test.u, mu, test.judged)
    return {"loco_deviance_level_refit": refit, "loco_deviance_median_level": median_level}


def curve(shape, fit, names, x, level_country: str, extra_values: tuple = (), z: float = Z90) -> pd.DataFrame:
    """Predicted share for one country's effect (the typical country), interval from the clustered covariance."""
    b = shape.basis(x)
    lev = np.zeros((len(x), len(names)))
    lev[:, names.index(level_country)] = 1
    extra = np.tile(np.asarray(extra_values, dtype=float), (len(x), 1)) if extra_values else np.zeros((len(x), 0))
    design = np.column_stack([b, extra, lev])
    eta = design @ fit.params
    se = np.sqrt(np.einsum("ij,jk,ik->i", design, fit.cov_params(), design))
    return pd.DataFrame({"x": x, "spacing_m": spacing_m(x), "share": expit(eta), "low": expit(eta - z * se),
                         "high": expit(eta + z * se), "se_logit": se})


def odds_ratio_between(shape, fit, metres: float, reference_m: float) -> dict:
    """Odds ratio of an unmarked crossing at one spacing against a reference spacing; country effects cancel."""
    if metres == reference_m:
        return {"odds_ratio": 1.0, "low": 1.0, "high": 1.0, "p": float("nan")}
    diff = (shape.basis(x_of_spacing([metres])) - shape.basis(x_of_spacing([reference_m])))[0]
    p = len(diff)
    b = float(diff @ np.asarray(fit.params)[:p])
    se = float(math.sqrt(diff @ np.asarray(fit.cov_params())[:p, :p] @ diff))
    return {"odds_ratio": math.exp(b), "low": math.exp(b - Z95 * se), "high": math.exp(b + Z95 * se),
            "p": float(2 * stats.norm.sf(abs(b / se)))}


def median_country(fit, names, sample: pd.DataFrame | None = None) -> str:
    """The country whose fixed effect is the lower median of all country effects (the last columns), the countries
    of sample left out of the fit ranked at their end (no unmarked crossing: lowest)."""
    levels = pd.Series(np.asarray(fit.params)[-len(names):], index=names)
    low, high = ends(sample) if sample is not None else ([], [])
    return lower_median_name(levels, [c for c in low if c not in names], [c for c in high if c not in names])


# ---------------------------------------------------------------- analyses

def slope_row(d: pd.DataFrame, label: str, **info) -> dict:
    analysed = len(keep_multi(d))
    d, left = fe_sample(keep_multi(d))
    return result(qb(d, "u ~ xo + C(country)", "judged", "country"), "xo", d, spec=label,
                  left_out=left_out_text(left), n_analysed=analysed, **info)


def slopes_by_group(d: pd.DataFrame, column: str, order=None) -> tuple[list, dict]:
    d, left = fe_sample(keep_multi(d.dropna(subset=[column])))
    groups = list(order) if order else sorted(d[column].unique())
    groups = [g for g in groups if (d[column] == g).any()]
    dm, _ = dummies(d.country)
    inter = np.column_stack([d.xo.to_numpy() * (d[column] == g).to_numpy() for g in groups])
    fit = glm_fit(d.u, np.column_stack([inter, dm]), d.judged, d.country)
    rows = []
    for i, g in enumerate(groups):
        b, se = float(fit.params[i]), float(fit.bse[i])
        sub = d[d[column] == g]
        rows.append({"spec": f"by {column}: {g}", "n": len(sub), "countries": int(sub.country.nunique()),
                     "slope": b, "low": b - Z95 * se, "high": b + Z95 * se,
                     "p": float(2 * stats.norm.sf(abs(b / se)))})
    k = len(groups)
    stat, df, p = equal_slopes_wald(np.asarray(fit.params[:k]), np.asarray(fit.cov_params())[:k, :k])
    return rows, {"groups": groups, "wald_chi2": stat, "df": df, "p": p, "n": len(d),
                  "countries": int(d.country.nunique()), "left_out": left_out_text(left)}


def random_slopes(d: pd.DataFrame) -> dict:
    s = country_slopes(d)
    ok = s.dropna(subset=["slope"])
    out = {"countries_with_10_localities": len(s), "estimable": len(ok),
           "observed_negative": int((ok.slope < 0).sum())}
    for method, name in (("chi2", "dersimonian_laird"), ("iterated", "paule_mandel")):
        m = combine_effects(ok.slope.to_numpy(), (ok.se ** 2).to_numpy(), method_re=method, use_t=True)
        fr = m.summary_frame()
        mean, tau = float(fr.loc["random effect", "eff"]), math.sqrt(max(float(m.tau2), 0.0))
        out[name] = {"mean": mean, "low": float(fr.loc["random effect", "ci_low"]),
                     "high": float(fr.loc["random effect", "ci_upp"]), "tau": tau,
                     "share_of_slopes_below_0": float(stats.norm.cdf(-mean / tau)) if tau > 0 else float(mean < 0),
                     "prediction_interval_95": [mean - Z95 * tau, mean + Z95 * tau]}
    return out


def boot_ci(values_fn, d: pd.DataFrame, rng, reps: int) -> tuple[float, float]:
    countries = d.country.unique()
    groups = {c: g for c, g in d.groupby("country")}
    draws = []
    for _ in range(reps):
        pick = rng.choice(countries, len(countries), replace=True)
        draws.append(values_fn(pd.concat([groups[c] for c in pick])))
    return float(np.nanpercentile(draws, 2.5)), float(np.nanpercentile(draws, 97.5))


def exposure_by_income(loc: pd.DataFrame, ct: pd.DataFrame, rng, reps: int) -> pd.DataFrame:
    rows = []
    for g in INCOME_ORDER:
        c = ct[ct.wb_income_group == g]
        lo = loc[loc.wb_income_group == g]
        if c.empty:
            continue
        cu = boot_ci(lambda t: t.u_share.mean(), c, rng, reps)
        cs = boot_ci(lambda t: t.spacing_m.median(), c, rng, reps)
        lu = boot_ci(lambda t: t.unmarked.sum() / t.judged.sum(), lo, rng, reps)
        ls_ = boot_ci(lambda t: t.spacing_m.median(), lo, rng, reps)
        lf = boot_ci(lambda t: (t.spacing_m > 1000).mean(), lo, rng, reps)
        rows.append({"income_group": g, "countries": len(c), "country_mean_unmarked_share": c.u_share.mean(),
                     "country_mean_unmarked_share_low": cu[0], "country_mean_unmarked_share_high": cu[1],
                     "country_median_spacing_m": c.spacing_m.median(), "country_median_spacing_m_low": cs[0],
                     "country_median_spacing_m_high": cs[1], "localities": len(lo),
                     "localities_countries": int(lo.country.nunique()), "judged": int(lo.judged.sum()),
                     "locality_pooled_unmarked_share": lo.unmarked.sum() / lo.judged.sum(),
                     "locality_pooled_unmarked_share_low": lu[0], "locality_pooled_unmarked_share_high": lu[1],
                     "locality_median_spacing_m": lo.spacing_m.median(), "locality_median_spacing_m_low": ls_[0],
                     "locality_median_spacing_m_high": ls_[1],
                     "locality_share_spacing_over_1km": (lo.spacing_m > 1000).mean(),
                     "locality_share_spacing_over_1km_low": lf[0], "locality_share_spacing_over_1km_high": lf[1],
                     "localities_without_formal_node": int((lo["count"] == 0).sum())})
    return pd.DataFrame(rows)


def agreement_halves(ct: pd.DataFrame, countries) -> list:
    """Countries ranked by |residual| of the audited facility share (logit) on the map measure across countries;
    the better-agreeing half of the countries in the locality sample."""
    t = ct.copy()
    t["logit_fac"] = np.log((t.windows - t.none + 0.5) / (t.none + 0.5))
    fit = sm.OLS(t.logit_fac, sm.add_constant(t.xo)).fit()
    t["abs_resid"] = (t.logit_fac - fit.fittedvalues).abs()
    t = t[t.country.isin(countries)]
    return t.loc[t.abs_resid <= t.abs_resid.median(), "country"].tolist()


# ---------------------------------------------------------------- figure

COLOURS = {"Low income": "#d55e00", "Lower middle income": "#e69f00", "Upper middle income": "#009e73",
           "High income": "#0072b2", "not classified": "#999999"}


def figure(loc: pd.DataFrame, cv: pd.DataFrame, label: str, typical: str, p5: float, p95: float, out: Path) -> None:
    import plotly.graph_objects as go
    fig = go.Figure()
    inside = cv[(cv.spacing_m >= p5) & (cv.spacing_m <= p95)]
    fig.add_trace(go.Scatter(x=list(inside.spacing_m) + list(inside.spacing_m[::-1]),
                             y=list(inside.high) + list(inside.low[::-1]), fill="toself", fillcolor="rgba(0,0,0,0.12)",
                             line={"width": 0}, hoverinfo="skip", name="90% interval"))
    for g in list(INCOME_ORDER) + ["not classified"]:
        s = loc[loc.income_label == g]
        if s.empty:
            continue
        fig.add_trace(go.Scatter(
            x=s.spacing_m, y=s.u, mode="markers", name=f"{g} ({len(s)})",
            marker={"color": COLOURS[g], "size": 2 + 0.9 * np.sqrt(s.judged), "sizemode": "diameter",
                    "opacity": 0.5, "line": {"width": 0}},
            text=[f"{c}, {n}: {j} judged" for c, n, j in zip(s.country, s.locality, s.judged)],
            hovertemplate="%{text}<br>spacing %{x:.0f} m<br>unmarked share %{y:.2f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=inside.spacing_m, y=inside.share, mode="lines", line={"color": "#111111", "width": 2.5},
                             name=f"{label}, typical country ({typical})"))
    for v in (p5, p95):
        fig.add_vline(x=v, line_color="#777777", line_dash="dot", line_width=1)
    fig.update_xaxes(type="log", range=[np.log10(50), np.log10(4e6)],
                     title_text="road length per formal crossing node in 5 km (m), log scale; dotted: 5th and 95th "
                                "percentiles")
    fig.update_yaxes(title_text="unmarked share of judged crossings", range=[-0.02, 1.02])
    fig.update_layout(template="simple_white", width=900, height=560, legend={"orientation": "h", "y": -0.18},
                      font={"size": 11}, margin={"t": 60},
                      title="Localities: unmarked share against the spacing of formal crossings (within countries)")
    fig.write_html(out / "spacing_curve.html", include_plotlyjs=True)
    save_plotly(fig, out / "spacing_curve.png", scale=2)


# ---------------------------------------------------------------- main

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
    parser.add_argument("--seed", type=int, default=15)
    args = parser.parse_args()
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    osm = pd.read_csv(args.osm)
    population = mapping_population(args.mapping)
    income = pd.read_csv(args.measures)[["country", "wb_income_group"]]
    ct_q = pd.read_csv(args.country_table.format(audit="qwen"))
    continent = ct_q[["country", "continent"]]
    d = keep_multi(with_x(locality_table(osm, args.localities, population, 5)))
    d = d.merge(income, on="country", how="left").merge(continent, on="country", how="left")
    d["spacing_m"] = spacing_m(d.xo)
    summary: dict = {"settings": {"radius_km": 5, "seed": args.seed, "boot": args.boot,
                                  "estimator": "quasi-binomial, weights U + M, country fixed effects, "
                                               "errors clustered by country"},
                     "sample": {"localities": len(d), "countries": int(d.country.nunique()),
                                "judged": int(d.judged.sum()),
                                "localities_without_formal_node": int((d["count"] == 0).sum())}}
    q = d.spacing_m.quantile([0.05, 0.25, 0.5, 0.75, 0.95])
    nz = d[d["count"] > 0]
    qn = nz.spacing_m.quantile([0.05, 0.5, 0.95])
    summary["spacing_percentiles_m"] = {"all": {f"p{int(k * 100)}": float(v) for k, v in q.items()},
                                        "with_formal_node": {f"p{int(k * 100)}": float(v) for k, v in qn.items()},
                                        "judged_weighted_median": float(np.interp(
                                            0.5, d.sort_values("spacing_m").judged.cumsum() / d.judged.sum(),
                                            d.sort_values("spacing_m").spacing_m))}
    p5, p95 = float(q[0.05]), float(q[0.95])

    # (a) shape
    shape_rows, fits = [], {}
    for sample_name, sample in (("all localities", d), ("localities with a formal node", keep_multi(nz))):
        for kind in ("linear", "spline", "break"):
            shape, fit, names = fit_shape(sample, kind)
            used, left = fe_sample(sample)
            row = {"sample": sample_name, "shape": kind, "n": len(used), "n_analysed": len(sample),
                   "left_out": left_out_text(left),
                   "countries": int(used.country.nunique()), "shape_parameters": shape.basis(sample.xo[:1]).shape[1],
                   "in_sample_deviance": float(fit.deviance), "pearson_scale": float(fit.scale),
                   "break_point_x": getattr(shape, "break_point", np.nan),
                   "break_point_spacing_m": float(spacing_m(shape.break_point)) if kind == "break" else np.nan}
            if kind == "break":
                row.update({"slope_before": float(fit.params[0]), "slope_after": float(fit.params[0] + fit.params[1]),
                            "change": float(fit.params[1]), "change_low": float(fit.params[1] - Z95 * fit.bse[1]),
                            "change_high": float(fit.params[1] + Z95 * fit.bse[1]), "change_p": float(fit.pvalues[1])})
            if kind == "linear":
                row.update({"slope_before": float(fit.params[0]), "change_low": np.nan})
            row.update(loco(sample, kind))
            shape_rows.append(row)
            if sample_name == "all localities":
                fits[kind] = (shape, fit, names)
    shape_table = pd.DataFrame(shape_rows)
    shape_table.to_csv(out_dir / "spacing_shape.csv", index=False, float_format="%.6g")
    main_rows = shape_table[shape_table["sample"] == "all localities"]
    chosen = str(main_rows.sort_values("loco_deviance_level_refit").iloc[0]["shape"])
    summary["shape_chosen_by_loco_level_refit"] = chosen

    grid = np.linspace(d.xo.min(), d.xo.max(), 300)
    curves = []
    for kind, (shape, fit, names) in fits.items():
        typical = median_country(fit, names, d)
        c = curve(shape, fit, names, grid, typical).assign(shape=kind, typical_country=typical)
        c["inside_p5_p95"] = (c.spacing_m >= p5) & (c.spacing_m <= p95)
        curves.append(c)
    cv = pd.concat(curves)
    cv.to_csv(out_dir / "spacing_curve.csv", index=False, float_format="%.6g")

    # (b) predictions at fixed spacings, 95% intervals
    pred = []
    dp = keep_multi(d.dropna(subset=["log_population"])).copy()
    pop_median = float(dp.log_population.median())
    dp["log_population_c"] = dp.log_population - pop_median
    for kind in ("linear", chosen) if chosen != "linear" else ("linear",):
        for with_pop, sample, extra in ((False, d, ()), (True, dp, ("log_population_c",))):
            shape, fit, names = fit_shape(sample, kind, extra=extra)
            typical = median_country(fit, names, sample)
            xs = x_of_spacing(SPACINGS_M)
            c = curve(shape, fit, names, xs, typical, extra_values=(0.0,) * len(extra), z=Z95)
            for m, (_, r) in zip(SPACINGS_M, c.iterrows()):
                inside = p5 <= m <= p95
                ratio = odds_ratio_between(shape, fit, m, 250) if inside else {}
                used = fe_sample(sample)[0]
                pred.append({"shape": kind, "log_population": with_pop, "n": len(used), "n_analysed": len(sample),
                             "countries": int(used.country.nunique()), "typical_country": typical, "spacing_m": m,
                             "inside_p5_p95": inside, "share": r.share if inside else np.nan,
                             "low": r.low if inside else np.nan, "high": r.high if inside else np.nan,
                             "population_at": float(np.exp(pop_median)) if with_pop else np.nan,
                             "odds_ratio_vs_250m": ratio.get("odds_ratio", np.nan),
                             "odds_ratio_vs_250m_low": ratio.get("low", np.nan),
                             "odds_ratio_vs_250m_high": ratio.get("high", np.nan),
                             "odds_ratio_vs_250m_p": ratio.get("p", np.nan)})
    pd.DataFrame(pred).to_csv(out_dir / "spacing_predictions.csv", index=False, float_format="%.6g")

    # (c), (d) slopes
    slopes = [slope_row(d, "primary, 5 km (reproduces the map slope)")]
    rows_inc, wald_inc = slopes_by_group(d, "wb_income_group", INCOME_ORDER)
    rows_con, wald_con = slopes_by_group(d, "continent")
    slopes += rows_inc + rows_con
    summary["equal_slopes_income_group"] = wald_inc
    summary["equal_slopes_continent"] = wald_con
    for column, keep, key in (("wb_income_group", INCOME_ORDER[1:], "income_group_without_low_income"),
                              ("continent", ("Africa", "Asia", "Europe"), "continent_with_6_or_more_countries")):
        summary[f"equal_slopes_{key}"] = slopes_by_group(d[d[column].isin(keep)], column, keep)[1]
    summary["missing_income_group"] = sorted(d.loc[d.wb_income_group.isna(), "country"].unique().tolist())
    main_roads = d[d.main_road_km > 0].copy()
    main_roads["xo"] = np.log((main_roads["count"] + 0.5) / main_roads.main_road_km)
    slopes.append(slope_row(main_roads, "main roads only (nodes per km of main road)"))
    for radius in (2, 10):
        lr = keep_multi(with_x(locality_table(osm, args.localities, population, radius)))
        slopes.append(slope_row(lr, f"{radius} km (localities that have it)"))
        same = d[d.set_index(["country", "locality"]).index.isin(lr.set_index(["country", "locality"]).index)]
        slopes.append(slope_row(same, f"5 km on the localities that have {radius} km"))
    slopes.append(slope_row(d[d.judged >= 20], ">= 20 judged crossings"))
    slopes.append(slope_row(nz, "localities with a formal node (zeros dropped)"))
    # (d) mapping completeness
    t = keep_multi(d.dropna(subset=["typed_share"]))
    med = t.typed_share.median()
    slopes.append(slope_row(t[t.typed_share > med], f"typed share above its median ({med:.3f})"))
    slopes.append(slope_row(t[t.typed_share <= med], f"typed share at or below its median ({med:.3f})"))
    t_all = t.assign(typed_c=t.typed_share - med)
    t, left = fe_sample(t_all)
    fi = qb(t, "u ~ xo + typed_c + xo:typed_c + C(country)", "judged", "country")
    for term in ("xo", "typed_c", "xo:typed_c"):
        slopes.append(result(fi, term, t, spec=f"with typed share and its interaction: {term}",
                             left_out=left_out_text(left), n_analysed=len(t_all)))
    for audit in ("qwen", "gemma"):
        cta = pd.read_csv(args.country_table.format(audit=audit))
        best = agreement_halves(cta, d.country.unique())
        slopes.append(slope_row(d[d.country.isin(best)], f"countries where audit and map agree best ({audit})"))
        slopes.append(slope_row(d[~d.country.isin(best)], f"countries where audit and map agree least ({audit})"))
        summary[f"agree_best_half_{audit}"] = best
    summary["random_slopes"] = random_slopes(d)
    pd.DataFrame(slopes).to_csv(out_dir / "spacing_slopes.csv", index=False, float_format="%.6g")

    # (e) exposure by income group
    ct = ct_q.merge(income, on="country", how="left")
    ct["spacing_m"] = spacing_m(ct.xo)
    ex = exposure_by_income(d, ct, rng, args.boot)
    ex.to_csv(out_dir / "spacing_by_income.csv", index=False, float_format="%.6g")

    # (f) figure, chosen shape
    d["income_label"] = d.wb_income_group.fillna("not classified")
    c = cv[cv["shape"] == chosen]
    figure(d, c, {"linear": "linear in log density", "spline": "natural spline, 3 df",
                  "break": "one break point"}[chosen], c.typical_country.iloc[0], p5, p95, out_dir)
    (out_dir / "spacing_summary.json").write_text(json.dumps(summary, indent=1, default=float) + "\n")
    print(json.dumps(summary, indent=1, default=float))
    print(shape_table.to_string(float_format=lambda v: f"{v:.4g}"))
    print(pd.DataFrame(pred).to_string(float_format=lambda v: f"{v:.4g}"))
    print(pd.DataFrame(slopes)[["spec", "n", "countries", "slope", "low", "high", "p"]].to_string(
        float_format=lambda v: f"{v:.4g}"))
    print(ex.to_string(float_format=lambda v: f"{v:.4g}"))


if __name__ == "__main__":
    main()
