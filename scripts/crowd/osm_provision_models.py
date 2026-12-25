"""Crossing provision from OpenStreetMap against the street audit and the unmarked share (locality and country).

Inputs: the per-circle OpenStreetMap counts (osm_provision.py table), the locality tables of both audit models (U
unmarked and M at-a-marking crossings, N audit windows and K windows without a facility in view) and the country
tables. Measure x = log((marked + signalised crossing nodes + 0.5) / km of road), 5 km circle (primary); a circle
without road length has no measure; a country's value pools nodes and km over its localities with a judged crossing.

  quality      data timestamps, empty circles, typed share, agreement with the earlier Overpass node downloads
  audit        share of windows WITH a facility, (N - K) / N, on x: quasi-binomial (weights N, Pearson scale);
               within countries (country fixed effects, errors clustered by country, localities with >= 9 windows)
               and between countries (robust errors)
  composition  unmarked share U / (U + M) on x: quasi-binomial (weights U + M); within countries (all localities
               with a judged crossing) and between countries
  comparison   on localities with >= 9 windows: x and the audited exposure logit s side by side, per within-country
               SD of each and in percentage points; both in one model
  sensitivity  zeros dropped; asinh instead of + 0.5; radii 2 and 10 km; all crossing nodes; above the median typed
               share; log population of the locality; log GDP between countries
  figure       two panels: audit against x, unmarked share against x (countries), png and html

    uv run --no-project -p 3.12 --with 'pandas>=3' --with statsmodels --with scipy --with plotly --with kaleido \
        python scripts/crowd/osm_provision_models.py --output-dir work/map
"""

from __future__ import annotations

import argparse
import gzip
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

sys.path.insert(0, str(Path(__file__).resolve().parent))

from country_effects import fe_sample, left_out_text  # noqa: E402
from osm_crossings import crossing_type, haversine_km, slug  # noqa: E402
from figure_files import save_plotly  # noqa: E402

AUDITS = ("qwen", "gemma")
Z95 = 1.959964


def mapping_population(mapping_csv: Path) -> dict:
    import ast
    import csv
    out = {}
    with mapping_csv.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            names = [row["locality"]]
            try:
                names += list(ast.literal_eval(row["locality_aka"].replace("[", "['").replace("]", "']")
                                               .replace(",", "','")) if row["locality_aka"] not in ("", "[]") else [])
            except (ValueError, SyntaxError):
                pass
            try:
                population = float(row["population_locality"])
            except ValueError:
                population = float("nan")
            for name in names:
                out.setdefault((row["country"], name.strip()), population)
    return out


def qb(d: pd.DataFrame, formula: str, weight: str, groups: str | None):
    model = smf.glm(formula, d, family=sm.families.Binomial(), var_weights=d[weight])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if groups:
            return model.fit(scale="X2", cov_type="cluster", cov_kwds={"groups": pd.factorize(d[groups])[0]})
        return model.fit(scale="X2", cov_type="HC0")


def within_sd(d: pd.DataFrame, column: str) -> float:
    return float((d[column] - d.groupby("country")[column].transform("mean")).std())


def result(fit, term: str, d: pd.DataFrame, **info) -> dict:
    b, se = float(fit.params[term]), float(fit.bse[term])
    return {**info, "n": len(d), "countries": int(d.country.nunique()), "slope": b, "low": b - Z95 * se,
            "high": b + Z95 * se, "p": float(fit.pvalues[term])}


def with_x(d: pd.DataFrame, nodes: str = "facility", transform: str = "log") -> pd.DataFrame:
    d = d.copy()
    count = d.n_marked + d.n_signalised if nodes == "facility" else d.n_crossing
    km = d.road_km.where(d.road_km > 0)
    d["xo"] = np.log((count + 0.5) / km) if transform == "log" else np.arcsinh(count / km)
    d["count"] = count
    return d.dropna(subset=["xo"])


def keep_multi(d: pd.DataFrame) -> pd.DataFrame:
    return d[d.country.map(d.country.value_counts()) >= 2].copy()


def locality_table(osm: pd.DataFrame, localities: Path, population: dict, radius: int) -> pd.DataFrame:
    loc = pd.read_csv(localities)
    loc = loc[loc.judged > 0].copy()
    loc["u"] = loc.unmarked / loc.judged
    loc["N"] = loc.windows.fillna(0)
    loc["facility"] = (loc.N - loc.k.fillna(0)) / loc.N.where(loc.N > 0)
    loc["logit_s"] = np.log((loc.k + 0.5) / (loc.N - loc.k + 0.5))
    loc["log_population"] = np.log([population.get((c, n), np.nan) for c, n in zip(loc.country, loc.locality)])
    loc["log_population"] = loc.log_population.replace([np.inf, -np.inf], np.nan)
    return loc.merge(osm[osm.radius_km == radius], on=["country", "locality"], how="inner")


def quality(osm: pd.DataFrame, raw_1b: Path) -> dict:
    out = {"circles": osm.groupby("radius_km").size().to_dict(),
           "timestamp_osm_base": [osm.timestamp_osm_base.min(), osm.timestamp_osm_base.max()],
           "endpoints": osm.endpoint.value_counts().to_dict()}
    for r, g in osm.groupby("radius_km"):
        out[f"{r}km"] = {"no_road_length": int((~(g.road_km > 0)).sum()),
                         "no_crossing_node": int((g.n_crossing == 0).sum()),
                         "no_marked_or_signalised_node": int((g.n_marked + g.n_signalised == 0).sum()),
                         "typed_share_pooled": float(1 - g.n_untyped.sum() / g.n_crossing.sum()),
                         "typed_share_median": float(g.typed_share.median())}
    five = osm[osm.radius_km == 5].assign(key=lambda t: [slug(f"{c}_{n}") for c, n in zip(t.country, t.locality)])
    five = five.set_index("key")
    rows = []
    for path in sorted(raw_1b.glob("*_nodes_*km.json.gz")):  # 10 km downloads, or 5 km where 10 km failed
        key = path.name.replace("_nodes_10km.json.gz", "").replace("_nodes_5km.json.gz", "")
        if key not in five.index:
            continue
        c = five.loc[key]
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            elements = json.load(handle)["elements"]
        inside = [e for e in elements if haversine_km(c.lat, c.lon, e["lat"], e["lon"]) <= 5]
        kinds = [crossing_type(e.get("tags", {})) for e in inside if e.get("tags", {}).get("highway") == "crossing"]
        row = {"key": key, "old_crossing": len(kinds), "new_crossing": int(c.n_crossing),
               "old_facility": kinds.count("marked") + kinds.count("signalised"),
               "new_facility": int(c.n_marked + c.n_signalised),
               "old_signals": sum(e.get("tags", {}).get("highway") == "traffic_signals" for e in inside),
               "new_signals": int(c.n_traffic_signals)}
        rows.append(row)
    t = pd.DataFrame(rows)
    agreement = {"cities": len(t)}
    for name in ("crossing", "facility", "signals"):
        diff = (t[f"new_{name}"] - t[f"old_{name}"]).abs()
        rel = diff / t[f"old_{name}"].where(t[f"old_{name}"] > 0)
        agreement[name] = {"identical": int((diff == 0).sum()), "median_abs_diff": float(diff.median()),
                           "max_abs_diff": int(diff.max()), "max_relative_diff": float(rel.max()),
                           "spearman": float(stats.spearmanr(t[f"old_{name}"], t[f"new_{name}"])[0])}
    out["cross_check_with_earlier_overpass_nodes_5km"] = agreement
    return out


def fits(osm: pd.DataFrame, args, population: dict) -> tuple[list, dict]:
    rows, usable = [], {}
    for audit in AUDITS:
        path = Path(str(args.localities).format(audit=audit))
        countries = pd.read_csv(str(args.countries).format(audit=audit))
        loc5 = with_x(locality_table(osm, path, population, 5))
        usable[audit] = {"localities_with_measure": len(loc5), "countries": int(loc5.country.nunique())}
        # country values: nodes and km pooled over localities with a judged crossing
        pooled = loc5.groupby("country").agg(count=("count", "sum"), km=("road_km", "sum"),
                                             all_nodes=("n_crossing", "sum")).reset_index()
        ct = countries.merge(pooled, on="country", how="inner")
        ct["xo"] = np.log((ct["count"] + 0.5) / ct.km)
        ct["u_share"] = ct.unmarked / ct.judged
        ct["fac"] = (ct.windows - ct.none) / ct.windows
        usable[audit]["countries_with_measure"] = len(ct)

        def add(kind, outcome, spec, d, formula, weight, groups, term="xo", unit="locality"):
            left, analysed = [], len(d)
            if outcome == "composition" and "C(country)" in formula:  # scripts/crowd/country_effects.py
                d, left = fe_sample(d)
            if len(d) < 5:
                return
            f = qb(d, formula, weight, groups)
            rows.append(result(f, term, d, kind=kind, outcome=outcome, audit=audit, unit=unit, spec=spec,
                               left_out=left_out_text(left), n_analysed=analysed))
            return f

        def audit_sample(d):
            return keep_multi(d[(d.N >= 9)])

        def comp_sample(d):
            return keep_multi(d)

        # D-a and D-b, primary
        add("planned", "audit", "5 km, primary", audit_sample(loc5), "facility ~ xo + C(country)", "N", "country")
        add("planned", "audit", "5 km, primary", ct, "fac ~ xo", "windows", None, unit="country")
        add("planned", "composition", "5 km, primary", comp_sample(loc5), "u ~ xo + C(country)", "judged", "country")
        add("planned", "composition", "5 km, primary", ct, "u_share ~ xo", "judged", None, unit="country")
        # added (i), (ii): localities with >= 9 windows
        d9all = audit_sample(loc5)
        d9, left9 = fe_sample(d9all)  # the likelihood of composition fits with country effects
        for exposure, label in (("xo", "OpenStreetMap measure"), ("logit_s", "audited logit s")):
            f = qb(d9, f"u ~ {exposure} + C(country)", "judged", "country")
            r = result(f, exposure, d9, kind="added", outcome="composition", audit=audit, unit="locality",
                       spec=f">= 9 windows, exposure: {label}", left_out=left_out_text(left9), n_analysed=len(d9all))
            sd = within_sd(d9all, exposure)  # x alone: every analysed locality
            mu = np.asarray(f.fittedvalues)
            dens = float(np.sum(mu * (1 - mu)) / len(d9all))  # left-out localities: fitted share 0 or 1
            r["pp_per_sd_contributing"] = 100 * r["slope"] * sd * float(np.mean(mu * (1 - mu)))
            r.update({"within_country_sd": sd, "or_per_sd": math.exp(r["slope"] * sd),
                      "or_per_sd_low": math.exp(r["low"] * sd), "or_per_sd_high": math.exp(r["high"] * sd),
                      "pp_per_sd": 100 * r["slope"] * sd * dens, "pp_per_sd_low": 100 * r["low"] * sd * dens,
                      "pp_per_sd_high": 100 * r["high"] * sd * dens})
            rows.append(r)
        f = qb(d9, "u ~ xo + logit_s + C(country)", "judged", "country")
        for term in ("xo", "logit_s"):
            rows.append(result(f, term, d9, kind="added", outcome="composition", audit=audit, unit="locality",
                               spec=f">= 9 windows, both exposures in one model: {term}",
                               left_out=left_out_text(left9), n_analysed=len(d9all)))
        # added (iii): zero handling
        nz = loc5[loc5["count"] > 0]
        add("added", "audit", "5 km, zeros dropped", audit_sample(nz), "facility ~ xo + C(country)", "N", "country")
        add("added", "composition", "5 km, zeros dropped", comp_sample(nz), "u ~ xo + C(country)", "judged",
            "country")
        ash = with_x(locality_table(osm, path, population, 5), transform="asinh")
        add("added", "audit", "5 km, asinh", audit_sample(ash), "facility ~ xo + C(country)", "N", "country")
        add("added", "composition", "5 km, asinh", comp_sample(ash), "u ~ xo + C(country)", "judged", "country")
        # D-c sensitivity
        for radius in (2, 10):
            lr = with_x(locality_table(osm, path, population, radius))
            add("sensitivity", "audit", f"{radius} km", audit_sample(lr), "facility ~ xo + C(country)", "N",
                "country")
            add("sensitivity", "composition", f"{radius} km (localities with >= 9 windows)", comp_sample(lr),
                "u ~ xo + C(country)", "judged", "country")
        small = with_x(locality_table(osm, path, population, 2))
        same = loc5.set_index(["country", "locality"]).index.isin(small.set_index(["country", "locality"]).index)
        add("sensitivity", "composition", "5 km on the localities that have 2 and 10 km", comp_sample(loc5[same]),
            "u ~ xo + C(country)", "judged", "country")
        allc = with_x(locality_table(osm, path, population, 5), nodes="all")
        add("sensitivity", "audit", "5 km, all crossing nodes", audit_sample(allc), "facility ~ xo + C(country)", "N",
            "country")
        add("sensitivity", "composition", "5 km, all crossing nodes", comp_sample(allc), "u ~ xo + C(country)",
            "judged", "country")
        for outcome, sample, formula, weight in (("audit", audit_sample(loc5), "facility ~ xo + C(country)", "N"),
                                                 ("composition", comp_sample(loc5), "u ~ xo + C(country)", "judged")):
            typed = sample.dropna(subset=["typed_share"])
            add("sensitivity", outcome, "5 km, above the median typed share",
                keep_multi(typed[typed.typed_share > typed.typed_share.median()]), formula, weight, "country")
            pop = keep_multi(sample.dropna(subset=["log_population"]))
            add("sensitivity", outcome, "5 km, with log population", pop, formula.replace(" + C", " + log_population"
                                                                                          " + C"), weight, "country")
        cg = ct.dropna(subset=["log_gdp"])
        add("sensitivity", "audit", "5 km, with log GDP", cg, "fac ~ xo + log_gdp", "windows", None, unit="country")
        add("sensitivity", "composition", "5 km, with log GDP", cg, "u_share ~ xo + log_gdp", "judged", None,
            unit="country")
        ct.assign(audit=audit).to_csv(args.output_dir / f"D_countries_{audit}.csv", index=False, float_format="%.6g")
    return rows, usable


def figure(args) -> None:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.1, subplot_titles=(
        "Street audit: share of windows with crossing infrastructure", "Jaywalking share of judged crossings"))
    colours = {"qwen": "#2a6fdb", "gemma": "#e07a1f"}
    for audit in AUDITS:
        ct = pd.read_csv(args.output_dir / f"D_countries_{audit}.csv")
        hover = ct.country
        fig.add_trace(go.Scatter(x=ct.xo, y=ct.fac, mode="markers", name=f"audit: {audit}", text=hover,
                                 marker={"color": colours[audit], "size": 7, "opacity": 0.8}), 1, 1)
        if audit == "qwen":
            fig.add_trace(go.Scatter(x=ct.xo, y=ct.u_share, mode="markers", name="jaywalking share", text=hover,
                                     marker={"color": "#444444", "size": 7, "opacity": 0.8}), 1, 2)
    for col in (1, 2):
        fig.update_xaxes(title_text="log (marked + signalised crossing nodes per km of road), 5 km", row=1, col=col)
    fig.update_yaxes(title_text="share", range=[0, 1])
    fig.update_layout(template="simple_white", width=1100, height=480, legend={"orientation": "h", "y": -0.2},
                      title="Countries: crossing infrastructure in OpenStreetMap against the audit "
                            "and the jaywalking share")
    fig.write_html(args.output_dir / "D_osm_figure.html", include_plotlyjs=True)
    save_plotly(fig, args.output_dir / "D_osm_figure.png", scale=2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    res = Path("work")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--osm", type=Path, default=None)
    parser.add_argument("--localities", default=str(res / "localities/J_localities_primary_{audit}.csv"))
    parser.add_argument("--countries", default=str(res / "countries/A1_countries_{audit}.csv"))
    parser.add_argument("--mapping", type=Path, default=Path("mapping.csv"))
    parser.add_argument("--raw-1b", type=Path, default=res / "country_measures/raw/osm")
    args = parser.parse_args()
    osm = pd.read_csv(args.osm or args.output_dir / "D_osm_locality_measures.csv")
    report = {"quality": quality(osm, args.raw_1b)}
    rows, usable = fits(osm, args, mapping_population(args.mapping))
    report["usable"] = usable
    table = pd.DataFrame(rows)
    table.to_csv(args.output_dir / "D_models.csv", index=False, float_format="%.6g")
    (args.output_dir / "D_models.json").write_text(json.dumps(report, indent=1, default=str) + "\n",
                                                   encoding="utf-8")
    figure(args)
    print(json.dumps(report, indent=1, default=str))
    print(table[["kind", "outcome", "audit", "unit", "spec", "n", "countries", "slope", "low", "high", "p"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4g}"))


if __name__ == "__main__":
    main()
