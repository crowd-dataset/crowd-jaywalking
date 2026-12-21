"""Is there a spacing of formal crossings beyond which the unmarked share rises steeply, or is the relation smooth?

Exploratory. Same data and map measure as crossing_spacing.py: per locality the unmarked share u = U / (U + M) of
judged crossings and the spacing of formal crossings, road metres per marked or signalised crossing node in the 5 km
circle (spacing = 1000 / exp(x), x = log((nodes + 0.5) / km)); quasi-binomial with weights U + M and Pearson scale.

  localities   within countries (country fixed effects, errors clustered by country, countries with at least two
               localities); a natural cubic spline in log spacing (3 df, knots at quantiles, as crossing_spacing.py)
               and one break point (hinge, chosen on the grid of the 10th to 90th percentiles, as there)
  countries    between countries (country table of the map analysis: unmarked share of the country, country
               spacing), the same two shapes without fixed effects, robust (HC0) errors

For each level:
  rate of rise  the change of u per doubling of the spacing, du / d log2(spacing), from the spline for a typical
                unit (localities: the country at the median country effect), on a grid inside the 5th to 95th
                percentile of spacing; the spacing at which it is largest ("steepest rise"); the same on the logit
                scale (the spacing at which the logit slope is largest, independent of the country level)
  break point   the hinge's spacing and its change of slope with Wald interval
  non-linearity Wald test (clustered or robust) that the spline's two non-linear terms are 0
  bootstrap     localities resampled with replacement (localities level) or countries (countries level); 95%
                percentile intervals of the steepest-rise spacing, the break point and the rate curve; the share of
                bootstrap steepest-rise spacings at the edges of the grid (no interior maximum)

No threshold is imposed: the output says where the rise is steepest, how precisely that is located and whether a
straight line in log spacing would do. Association only. Seed recorded in the output.

    uv run --no-project -p 3.12 --with 'pandas>=3' --with statsmodels --with scipy --with plotly --with kaleido \
        --with matplotlib python scripts/crowd/spacing_threshold.py --output-dir work/spacing_threshold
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

sys.path.insert(0, str(Path(__file__).resolve().parent))

from country_effects import fe_sample  # noqa: E402
from crossing_spacing import Shape, Z90, expit, fit_shape, median_country, spacing_m, x_of_spacing  # noqa: E402
from figure_files import save_matplotlib  # noqa: E402
from osm_provision_models import Z95, keep_multi, locality_table, mapping_population, with_x  # noqa: E402

SEED = 40
GRID_POINTS = 200
LN2 = math.log(2)
LOCALITY_SAMPLES = ("localities with a formal node", "all localities")


# ---------------------------------------------------------------- pure helpers (tested)

def rise_per_doubling(x: np.ndarray, share: np.ndarray) -> np.ndarray:
    """du / d log2(spacing) on a grid of x = log(nodes per km); spacing grows as x falls."""
    return -np.gradient(share, x) * LN2


def steepest(x: np.ndarray, rate: np.ndarray) -> tuple[float, bool]:
    """(spacing in metres at the largest rate, whether that is at an end of the grid)."""
    i = int(np.nanargmax(rate))
    return float(spacing_m(x[i])), i in (0, len(x) - 1)


def wald(fit, columns: list[int]) -> tuple[float, int, float]:
    b = np.asarray(fit.params)[columns]
    cov = np.asarray(fit.cov_params())[np.ix_(columns, columns)]
    stat = float(b @ np.linalg.pinv(cov) @ b)
    return stat, len(columns), float(stats.chi2.sf(stat, len(columns)))


# ---------------------------------------------------------------- fits

def fit_countries(c: pd.DataFrame, kind: str, robust: bool = True):
    shape = Shape(kind, c.xo.to_numpy(), c.u.to_numpy(), c.judged.to_numpy(), np.zeros(len(c)))
    design = np.column_stack([shape.basis(c.xo.to_numpy()), np.ones(len(c))])
    model = sm.GLM(c.u.to_numpy(), design, family=sm.families.Binomial(), var_weights=c.judged.to_numpy())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = model.fit(scale="X2", cov_type="HC0") if robust else model.fit(scale="X2")
    return shape, fit


def predict(shape, fit, x: np.ndarray, level: np.ndarray, z: float = Z90) -> pd.DataFrame:
    """Share on the grid x: the shape's coefficients (first columns) plus the level columns given (one row)."""
    b = shape.basis(x)
    design = np.column_stack([b, np.tile(level, (len(x), 1))])
    eta = design @ np.asarray(fit.params)
    se = np.sqrt(np.einsum("ij,jk,ik->i", design, np.asarray(fit.cov_params()), design))
    p = b.shape[1]
    logit_slope = -np.gradient(b @ np.asarray(fit.params)[:p], x) * LN2
    share = expit(eta)
    return pd.DataFrame({"x": x, "spacing_m": spacing_m(x), "share": share, "low": expit(eta - z * se),
                         "high": expit(eta + z * se), "rise_pp_per_doubling": 100 * rise_per_doubling(x, share),
                         "logit_rise_per_doubling": logit_slope})


def level_localities(fit, names, sample) -> np.ndarray:
    lev = np.zeros(len(names))
    lev[names.index(median_country(fit, names, sample))] = 1
    return lev


def analyse(level: str, d: pd.DataFrame, grid: np.ndarray) -> dict:
    """Spline and hinge at one level; returns curves and numbers (no bootstrap)."""
    if level in LOCALITY_SAMPLES:
        sp, f, names = fit_shape(d, "spline")
        hg, fh, names_h = fit_shape(d, "break")
        cs = predict(sp, f, grid, level_localities(f, names, d))
        ch = predict(hg, fh, grid, level_localities(fh, names_h, d))
    else:
        sp, f = fit_countries(d, "spline")
        hg, fh = fit_countries(d, "break")
        cs, ch = predict(sp, f, grid, np.ones(1)), predict(hg, fh, grid, np.ones(1))
    s_share, edge = steepest(grid, cs.rise_pp_per_doubling.to_numpy())
    s_logit, edge_logit = steepest(grid, cs.logit_rise_per_doubling.to_numpy())
    stat, df, p = wald(f, [1, 2])
    b0, b1 = float(fh.params[0]), float(fh.params[1])
    se1 = float(fh.bse[1])
    return {"spline": sp, "spline_fit": f, "curve_spline": cs, "curve_hinge": ch,
            "steepest_spacing_m": s_share, "steepest_at_edge": edge,
            "steepest_logit_spacing_m": s_logit, "steepest_logit_at_edge": edge_logit,
            "max_rise_pp_per_doubling": float(cs.rise_pp_per_doubling.max()),
            "nonlinearity_wald_chi2": stat, "nonlinearity_df": df, "nonlinearity_p": p,
            "break_spacing_m": float(spacing_m(hg.break_point)),
            # slopes on x (log density); per doubling of spacing they change sign and are times log 2
            "hinge_rise_per_doubling_sparser_side": -b0 * LN2,
            "hinge_rise_per_doubling_denser_side": -(b0 + b1) * LN2,
            "hinge_change": -b1 * LN2, "hinge_change_low": -(b1 + Z95 * se1) * LN2,
            "hinge_change_high": -(b1 - Z95 * se1) * LN2, "hinge_change_p": float(2 * stats.norm.sf(abs(b1 / se1))),
            "deviance_spline": float(f.deviance), "deviance_hinge": float(fh.deviance), "n": int(f.nobs)}


def bootstrap(level: str, d: pd.DataFrame, grid: np.ndarray, reps: int, rng) -> tuple[pd.DataFrame, np.ndarray]:
    rows, rates = [], []
    for rep in range(reps):
        b = d.iloc[rng.integers(0, len(d), len(d))].reset_index(drop=True)
        if level in LOCALITY_SAMPLES:
            b = keep_multi(b)
        try:
            a = analyse(level, b, grid)
        except Exception as error:  # noqa: BLE001
            rows.append({"rep": rep, "error": str(error)})
            continue
        keys = ("steepest_spacing_m", "steepest_at_edge", "steepest_logit_spacing_m", "steepest_logit_at_edge",
                "max_rise_pp_per_doubling", "break_spacing_m", "hinge_change")
        rows.append({"rep": rep, **{k: a[k] for k in keys}})
        rates.append(a["curve_spline"].rise_pp_per_doubling.to_numpy())
    return pd.DataFrame(rows), np.array(rates)


# ---------------------------------------------------------------- figure

def figure(results: dict, data: dict, out: Path) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.ticker
    import matplotlib.pyplot as plt
    plt.rcParams["pdf.fonttype"] = 42
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5), sharex="col")
    titles = {"localities with a formal node": "Localities with a marked or signalised crossing, within countries",
              "countries": "Between countries"}
    ticks = [50, 100, 250, 500, 1000, 2500, 5000, 10_000, 25_000, 50_000, 100_000, 250_000, 500_000]
    for j, level in enumerate(("localities with a formal node", "countries")):
        r, d = results[level], data[level]
        cs, ch = r["curve_spline"], r["curve_hinge"]
        lo, hi = r["boot_steepest_low"], r["boot_steepest_high"]
        ax = axes[0, j]
        inside = d[(d.spacing_m >= cs.spacing_m.min()) & (d.spacing_m <= cs.spacing_m.max())]
        ax.scatter(inside.spacing_m, inside.u, s=np.sqrt(inside.judged) * (1.0 if level in LOCALITY_SAMPLES else 2),
                   color="0.6", alpha=0.35, lw=0, label="units in range (size: judged crossings)")
        ax.fill_between(cs.spacing_m, cs.low, cs.high, color="#0072b2", alpha=0.2, lw=0)
        ax.plot(cs.spacing_m, cs.share, color="#0072b2", label="spline (90% band)")
        ax.plot(ch.spacing_m, ch.share, color="#d55e00", ls="--", label="one break point")
        ax.set_ylabel("Unmarked share of judged crossings")
        ax.set_title(titles[level], fontsize=10)
        ax.legend(fontsize=7, loc="upper left")
        ax2 = axes[1, j]
        band = r["boot_rate_band"]
        ax2.fill_between(cs.spacing_m, band[0], band[1], color="#0072b2", alpha=0.2, lw=0,
                         label="95% bootstrap band")
        ax2.plot(cs.spacing_m, cs.rise_pp_per_doubling, color="#0072b2", label="spline")
        ax2.axhline(0, color="0.5", lw=0.6)
        ax2.set_ylabel("Rise of the unmarked share per doubling\nof the spacing (percentage points)")
        ax2.set_xlabel("Road metres per marked or signalised crossing (5 km circle)")
        for a in (ax, ax2):
            a.axvspan(lo, hi, color="#009e73", alpha=0.12, lw=0)
            a.axvline(r["steepest_spacing_m"], color="#009e73", lw=1)
            a.set_xscale("log")
            lo_x, hi_x = cs.spacing_m.min(), cs.spacing_m.max()
            shown = [t for t in ticks if lo_x <= t <= hi_x]
            a.set_xticks(shown)
            a.set_xticklabels([f"{t:,}" if t < 10_000 else f"{t // 1000:,} km" for t in shown], fontsize=7)
            a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            a.set_xlim(lo_x, hi_x)
        ax2.legend(fontsize=7, loc="upper right", title=f"steepest at {r['steepest_spacing_m']:.0f} m "
                   f"(95% {lo:.0f} to {hi:.0f} m)", title_fontsize=7)
    fig.tight_layout()
    rasterised = save_matplotlib(fig, out / "spacing_threshold.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return rasterised


def figure_html(results: dict, data: dict, out: Path) -> None:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    fig = make_subplots(rows=2, cols=2, shared_xaxes=True,
                        subplot_titles=("Localities with a formal crossing, within countries", "Between countries",
                                        "", ""))
    for j, level in enumerate(("localities with a formal node", "countries"), start=1):
        r, d, cs = results[level], data[level], results[level]["curve_spline"]
        inside = d[(d.spacing_m >= cs.spacing_m.min()) & (d.spacing_m <= cs.spacing_m.max())]
        name = inside.locality if level in LOCALITY_SAMPLES else inside.country
        fig.add_trace(go.Scatter(x=inside.spacing_m, y=inside.u, mode="markers", text=name, name=level,
                                 marker={"color": "grey", "opacity": 0.4, "size": 4}), 1, j)
        fig.add_trace(go.Scatter(x=cs.spacing_m, y=cs.share, name="spline", line={"color": "#0072b2"}), 1, j)
        ch = r["curve_hinge"]
        fig.add_trace(go.Scatter(x=ch.spacing_m, y=ch.share, name="one break point",
                                 line={"color": "#d55e00", "dash": "dash"}), 1, j)
        band = r["boot_rate_band"]
        fig.add_trace(go.Scatter(x=list(cs.spacing_m) + list(cs.spacing_m[::-1]),
                                 y=list(band[1]) + list(band[0][::-1]), fill="toself", name="95% bootstrap band",
                                 line={"width": 0}, fillcolor="rgba(0,114,178,0.2)"), 2, j)
        fig.add_trace(go.Scatter(x=cs.spacing_m, y=cs.rise_pp_per_doubling, name="rise per doubling (pp)",
                                 line={"color": "#0072b2"}), 2, j)
        for row in (1, 2):
            fig.add_vline(x=r["steepest_spacing_m"], line={"color": "#009e73"}, row=row, col=j)
    fig.update_xaxes(type="log", title_text="Road metres per marked or signalised crossing", row=2)
    fig.update_xaxes(type="log", row=1)
    fig.update_yaxes(title_text="Unmarked share", row=1, col=1)
    fig.update_yaxes(title_text="Rise per doubling of spacing (pp)", row=2, col=1)
    fig.update_layout(width=1000, height=750, template="simple_white")
    fig.write_html(out / "spacing_threshold.html", include_plotlyjs=True)


# ---------------------------------------------------------------- main

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--osm", type=Path, required=True, help="OSM locality measures")
    parser.add_argument("--localities", type=Path, required=True, help="locality table (one audit model)")
    parser.add_argument("--country-table", required=True, help="country table of the map analysis, {audit}")
    parser.add_argument("--mapping", type=Path, default=Path("mapping.csv"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--boot-localities", type=int, default=500)
    parser.add_argument("--boot-countries", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    d = keep_multi(with_x(locality_table(pd.read_csv(args.osm), args.localities,
                                         mapping_population(args.mapping), 5)))
    d["spacing_m"] = spacing_m(d.xo)
    c = pd.read_csv(args.country_table.format(audit="qwen"))
    c = c[c.judged > 0].dropna(subset=["xo"]).copy()
    c["u"] = c.unmarked / c.judged
    c["spacing_m"] = spacing_m(c.xo)
    nodes = keep_multi(d[d["count"] > 0])
    data = {"localities with a formal node": nodes, "all localities": d, "countries": c}
    reps = {k: args.boot_localities for k in LOCALITY_SAMPLES} | {"countries": args.boot_countries}
    ranges = {k: np.quantile(nodes.spacing_m, [0.05, 0.95]) for k in LOCALITY_SAMPLES}
    ranges["countries"] = np.quantile(c.spacing_m, [0.05, 0.95])

    results, rows, summary = {}, [], {"settings": {"seed": args.seed, "boot": reps, "radius_km": 5,
                                                   "grid": "5th to 95th percentile of spacing (localities: of "
                                                           "the localities with a formal node), 200 points",
                                                   "planned": False}}
    curves = []
    for level, t in data.items():
        lo_m, hi_m = ranges[level]
        grid = np.linspace(x_of_spacing([hi_m])[0], x_of_spacing([lo_m])[0], GRID_POINTS)
        r = analyse(level, t, grid)
        boot, rates = bootstrap(level, t, grid, reps[level], rng)
        ok = boot.dropna(subset=["steepest_spacing_m"]) if "steepest_spacing_m" in boot else boot.iloc[:0]
        q = np.quantile(ok.steepest_spacing_m, [0.025, 0.975])
        r["boot_steepest_low"], r["boot_steepest_high"] = float(q[0]), float(q[1])
        r["boot_rate_band"] = np.quantile(rates, [0.025, 0.975], axis=0)
        results[level] = r
        info = {k: v for k, v in r.items() if not isinstance(v, (pd.DataFrame, np.ndarray)) and
                k not in ("spline", "spline_fit")}
        for name in ("steepest_logit_spacing_m", "break_spacing_m", "max_rise_pp_per_doubling", "hinge_change"):
            info[f"boot_{name.removesuffix('_m')}_low"] = float(np.quantile(ok[name], 0.025))
            info[f"boot_{name.removesuffix('_m')}_high"] = float(np.quantile(ok[name], 0.975))
        info.update({"boot_reps": int(len(boot)), "boot_failed": int(len(boot) - len(ok)),
                     "boot_share_steepest_at_edge": float(ok.steepest_at_edge.astype(bool).mean()),
                     "range_low_m": float(lo_m), "range_high_m": float(hi_m),
                     "units": int(len(t)), "countries": int(t.country.nunique())})
        if level != "countries":
            info["n_fitted"] = int(len(fe_sample(t)[0]))
        rows.append({"level": level, **info})
        summary[level] = info
        boot.assign(level=level).to_csv(out / f"spacing_threshold_bootstrap_{level.replace(' ', '_')}.csv",
                                        index=False)
        cv = r["curve_spline"].assign(level=level, shape="spline", rate_low=r["boot_rate_band"][0],
                                      rate_high=r["boot_rate_band"][1])
        curves += [cv, r["curve_hinge"].assign(level=level, shape="break")]
    pd.DataFrame(rows).to_csv(out / "spacing_threshold.csv", index=False)
    pd.concat(curves).to_csv(out / "spacing_threshold_curves.csv", index=False)
    (out / "spacing_threshold.json").write_text(json.dumps(summary, indent=1, default=float))
    rasterised = figure(results, data, out)
    figure_html(results, data, out)

    for level in data:
        s = summary[level]
        print(f"Spacing threshold, {level} (n {s['units']}, {s['countries']} countries)")
        print(f"  steepest rise of the unmarked share at {s['steepest_spacing_m']:.0f} m "
              f"(bootstrap 95% {results[level]['boot_steepest_low']:.0f} to "
              f"{results[level]['boot_steepest_high']:.0f} m; at the range's edge in "
              f"{100 * s['boot_share_steepest_at_edge']:.0f}% of draws), "
              f"{s['max_rise_pp_per_doubling']:.2f} pp per doubling")
        print(f"  steepest on the logit scale at {s['steepest_logit_spacing_m']:.0f} m; non-linearity Wald chi2 "
              f"{s['nonlinearity_wald_chi2']:.2f} df {s['nonlinearity_df']} P {s['nonlinearity_p']:.3g}")
        print(f"  break point {s['break_spacing_m']:.0f} m (bootstrap {s['boot_break_spacing_low']:.0f} to "
              f"{s['boot_break_spacing_high']:.0f} m); change of rise per doubling {s['hinge_change']:.3f} "
              f"({s['hinge_change_low']:.3f} to {s['hinge_change_high']:.3f}) P {s['hinge_change_p']:.3g}")
    if rasterised:
        print("  rasterised in the PDF:", rasterised)


if __name__ == "__main__":
    main()
