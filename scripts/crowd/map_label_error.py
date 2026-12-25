"""Four forms of label error applied to the slopes of the unmarked share on OpenStreetMap crossing provision.

The forms, grids and corrections are those of primary_followup.py (imported): A constant sensitivity (with
specificity 1, 0.995, 0.99), B an unmarked crossing labelled "at a marking" with probability e1 where a facility is
in view and e0 where none is (e0 0 and 0.05), C a constant share f of wrong "at a marking" labels, D that share
proportional to the share of scenes with a facility in view (f0 a_i / mean(a)). The fits are those of
osm_provision_models.py: x = log((marked + signalised nodes + 0.5) / km of road) at 5 km, quasi-binomial.

Targets: localities within countries (country fixed effects, errors clustered by country), without and with the
locality's log population; countries (robust errors), without and with log GDP per capita.

Share in view a_i: for a country, 1 - s of its audit (as in primary_followup.py); for a locality, predicted from its
map measure by the between-country relation of the audited facility share to x (quasi-binomial over the 67 countries,
per audit model): a_i = expit(alpha + beta x_i). Forms A and C do not use a_i, so they are fitted once.

Reported: the slope with its 95% interval along each grid, the first grid value at which the interval includes 0
(tipping point), the slopes at f = 0.025 and 0.045, and for C and D the implied sensitivity U / U' (median and
minimum over units with U > 0).

    uv run --no-project -p 3.12 --with 'pandas>=3' --with statsmodels --with scipy --with matplotlib --with plotly \
        --with kaleido python scripts/crowd/map_label_error.py --output-dir work/city_map
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from country_effects import fe_sample, left_out_text  # noqa: E402
from osm_provision_models import AUDITS, keep_multi, locality_table, mapping_population, qb, with_x  # noqa: E402
from primary_figures import AUDIT_COLOURS, rgba  # noqa: E402
from primary_followup import GRIDS, apply_form  # noqa: E402
from figure_files import save_plotly  # noqa: E402

SECONDS = {"A": [1.0, 0.995, 0.99], "B": [0.0, 0.05], "C": [np.nan], "D": [np.nan]}
TARGETS = {
    "within": ("u ~ xo + C(country)", "country"),
    "within_log_population": ("u ~ xo + log_population + C(country)", "country"),
    "countries": ("u ~ xo", None),
    "countries_log_gdp": ("u ~ xo + log_gdp", None),
}
JAAD_F = (0.025, 0.045)


def expit(z):
    return 1 / (1 + np.exp(-z))


def slope(d: pd.DataFrame, target: str) -> dict:
    formula, groups = TARGETS[target]
    left, analysed = [], len(d)
    if "C(country)" in formula:  # countries without information left out (scripts/crowd/country_effects.py)
        d, left = fe_sample(d)
    f = qb(d, formula, "judged", groups)
    b, se = float(f.params["xo"]), float(f.bse["xo"])
    return {"n": len(d), "n_analysed": analysed, "left_out": left_out_text(left), "slope": b, "low": b - 1.959964 * se,
            "high": b + 1.959964 * se, "p": float(f.pvalues["xo"])}


def data(args) -> tuple[dict, dict]:
    """Per target, a table with judged, unmarked, marked, xo and the covariates (outcome identical for both audits)."""
    osm = pd.read_csv(args.osm)
    population = mapping_population(args.mapping)
    loc = keep_multi(with_x(locality_table(osm, args.localities, population, 5)))
    loc = loc.assign(u=loc.unmarked / loc.judged).reset_index(drop=True)
    pop = keep_multi(loc.dropna(subset=["log_population"])).reset_index(drop=True)
    countries, fits = {}, {}
    for audit in AUDITS:
        ct = pd.read_csv(args.country_table.format(audit=audit))
        ct = ct.assign(u=ct.unmarked / ct.judged)
        countries[audit] = ct
        f = qb(ct, "fac ~ xo", "windows", None)  # between-country relation of the audited facility share to x
        fits[audit] = {"alpha": float(f.params["Intercept"]), "beta": float(f.params["xo"]),
                       "beta_low": float(f.conf_int().loc["xo", 0]), "beta_high": float(f.conf_int().loc["xo", 1])}
    return {"within": loc, "within_log_population": pop, "countries": countries,
            "countries_log_gdp": {a: t.dropna(subset=["log_gdp"]).reset_index(drop=True)
                                  for a, t in countries.items()}}, fits


def table_for(tables: dict, fits: dict, target: str, audit: str) -> pd.DataFrame:
    t = tables[target]
    if target.startswith("countries"):
        return t[audit].copy()  # s is that audit's share of windows without a facility
    f = fits[audit]
    return t.assign(s=1 - expit(f["alpha"] + f["beta"] * t.xo))


def run(tables: dict, fits: dict) -> pd.DataFrame:
    rows = []
    for target in TARGETS:
        for form, grid in GRIDS.items():
            audits = AUDITS if (form in ("B", "D") or target.startswith("countries")) else ("any",)
            for audit in audits:
                d0 = table_for(tables, fits, target, "qwen" if audit == "any" else audit)
                for second in SECONDS[form]:
                    for p in grid:
                        d, clipped, se = apply_form(d0, form, float(p), second)
                        r = {"target": target, "audit_model": audit, "form": form, "parameter": float(p),
                             "second": second, "n": len(d), "clipped": clipped}
                        try:
                            r.update(slope(d, target))
                        except Exception as error:  # noqa: BLE001
                            r["error"] = str(error)
                        if form in ("C", "D"):  # implied sensitivity over units with at least one unmarked crossing
                            se = se[d0.unmarked.to_numpy() > 0]
                            r.update(se_min=float(np.nanmin(se)), se_median=float(np.nanmedian(se)),
                                     units_with_unmarked=int(len(se)))
                        rows.append(r)
    return pd.DataFrame(rows)


def tipping(res: pd.DataFrame) -> dict:
    out = {}
    for (target, audit, form, second), g in res.groupby(["target", "audit_model", "form", "second"], dropna=False):
        g = g.sort_values("parameter", ascending=(form != "A"))
        hit = g[g.high >= 0]
        key = f"{target}|{audit}|{form}|{'' if pd.isna(second) else second}"
        out[key] = {"interval_includes_0_at": float(hit.parameter.iloc[0]) if len(hit) else "not reached",
                    "slope_at_start": float(g.slope.iloc[0]), "grid": [float(g.parameter.min()),
                                                                       float(g.parameter.max())]}
        if form in ("C", "D"):
            for f in JAAD_F:
                r = g[np.isclose(g.parameter, f)].iloc[0]
                out[key][f"at_{f}"] = {"slope": float(r.slope), "low": float(r.low), "high": float(r.high),
                                       "se_median": float(r.se_median), "se_min": float(r.se_min)}
    return out


def figure(res: pd.DataFrame, out: Path) -> None:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    forms = {"A": "A: sensitivity Se (Sp 1)", "B": "B: e1 (e0 = 0)", "C": "C: constant share f",
             "D": "D: share f0 a_i / mean(a)"}
    targets = {"within": "within countries", "within_log_population": "within countries,<br>with log population",
               "countries": "between countries", "countries_log_gdp": "between countries,<br>with log GDP"}
    colours = {"any": "#222222", **AUDIT_COLOURS}
    names = {"any": "A and C (no audit involved)", "qwen": "Qwen", "gemma": "Gemma"}
    shown = set()
    fig = make_subplots(rows=4, cols=4, shared_xaxes="columns", vertical_spacing=0.04, horizontal_spacing=0.06,
                        column_titles=list(forms.values()))
    for i, target in enumerate(targets, 1):
        for j, form in enumerate(forms, 1):
            g = res[(res.target == target) & (res.form == form)]
            g = g[(g.second == (1.0 if form == "A" else 0.0)) | g.second.isna()]
            groups = {audit: h.sort_values("parameter") for audit, h in g.groupby("audit_model")}
            if form in ("A", "C"):  # no audit involved: every audit model has the same values, drawn once
                values = [h[["parameter", "slope", "low", "high"]].to_numpy(float) for h in groups.values()]
                if not all(np.allclose(values[0], v) for v in values):
                    raise SystemExit(f"form {form}, {target}: the audit models differ")
                groups = {"any": next(iter(groups.values()))}
            for audit in [a for a in ("any", "qwen", "gemma") if a in groups]:  # Gemma dashed, on top of Qwen
                h = groups[audit]
                dash = "8px,5px" if audit == "gemma" else "solid"
                c = colours[audit]
                fig.add_trace(go.Scatter(x=np.r_[h.parameter, h.parameter[::-1]], y=np.r_[h.low, h.high[::-1]],
                                         fill="toself", line={"width": 0},
                                         fillcolor=rgba(c, 0.15 if audit == "any" else 0.07),
                                         showlegend=False, hoverinfo="skip"), i, j)
                if audit != "any":  # the bands of the two models nearly coincide: their edges tell them apart
                    for edge in (h.low, h.high):
                        fig.add_trace(go.Scatter(x=h.parameter, y=edge, mode="lines", showlegend=False,
                                                 line={"color": c, "width": 1.5, "dash": dash},
                                                 hoverinfo="skip"), i, j)
                fig.add_trace(go.Scatter(x=h.parameter, y=h.slope, mode="lines",
                                         line={"color": c, "width": 3.5, "dash": dash},
                                         name=names[audit], legendgroup=audit, showlegend=audit not in shown), i, j)
                shown.add(audit)
            fig.add_hline(y=0, line_dash="dot", line_color="#555555", row=i, col=j)
            if form in ("C", "D"):
                for f in JAAD_F:
                    fig.add_vline(x=f, line_dash="dash", line_color="#666666", line_width=1.2, row=i, col=j)
        fig.update_xaxes(autorange="reversed", row=i, col=1)
        fig.update_yaxes(title_text=f"<b>{targets[target]}</b><br>slope of logit u on x", row=i, col=1)
    fig.update_annotations(font_size=18)
    fig.update_xaxes(tickfont_size=15)
    fig.update_yaxes(tickfont_size=15, title_font_size=16)
    fig.update_layout(template="simple_white", width=1300, height=1150, font={"size": 16, "color": "#222222"},
                      margin={"l": 110, "r": 20, "t": 50, "b": 80},
                      legend={"orientation": "h", "y": -0.05, "x": 0.5, "xanchor": "center"})
    fig.write_html(out / "map_label_error.html", include_plotlyjs=True)
    save_plotly(fig, out / "map_label_error.png", scale=2)


def share_in_view(d: pd.DataFrame) -> dict:
    a = 1 - d.s
    return {"min": float(a.min()), "median": float(a.median()), "max": float(a.max())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    res = Path("work")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--osm", type=Path, default=res / "map/D_osm_locality_measures.csv")
    parser.add_argument("--localities", type=Path, default=res / "localities/J_localities_primary_qwen.csv")
    parser.add_argument("--country-table", default=str(res / "map/D_countries_{audit}.csv"))
    parser.add_argument("--mapping", type=Path, default=Path("mapping.csv"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tables, fits = data(args)
    res = run(tables, fits)
    res.to_csv(args.output_dir / "map_label_error_grid.csv", index=False, float_format="%.6g")
    sizes = {k: (len(v) if isinstance(v, pd.DataFrame) else {a: len(t) for a, t in v.items()})
             for k, v in tables.items()}
    summary = {"a_i_fit": fits, "n": sizes,
               "tipping": tipping(res),
               "a_i_localities": {a: share_in_view(table_for(tables, fits, "within", a)) for a in AUDITS}}
    (args.output_dir / "map_label_error.json").write_text(json.dumps(summary, indent=1, default=float))
    figure(res, args.output_dir)
    print(json.dumps(summary["tipping"], indent=0, default=float)[:6000])


if __name__ == "__main__":
    main()
