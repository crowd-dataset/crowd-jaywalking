"""Norms, institutions and enforcement against unmarked crossing: independent public measures.

assemble  Builds one row per country of the 67 from the raw downloads in --raw (sources, licences and dates in
          work/country_measures/sources.md):
            wgi_rule_of_law, wgi_control_of_corruption, wgi_government_effectiveness
                     World Bank Worldwide Governance Indicators, estimate, latest year (2024) per country
            prv_2003 Gachter and Schulz (2016) prevalence of rule violations, Fig. 2 source data (23 countries only)
            tightness, metanorm_confrontation
                     Eriksson et al. (2021) International Study of Metanorms (2019-2020, 57 countries): tightness
                     (adjusted scale) and the metanorm for verbal confrontation of a norm violator (main measure)
            moral_machine_lawful
                     Awad et al. (2018) Moral Machine, country AMCE of sparing the lawful over the unlawful character
                     (Law [Illegal -> Legal], CountriesChangePr.csv, 130 countries)
            hofstede_individualism, hofstede_uncertainty_avoidance
                     Hofstede dimension data matrix (2015 version)
            who_enforcement_speed, who_enforcement_mean
                     WHO Global status report on road safety 2018, statistical annex tables A4 to A7: enforcement
                     score 0-10 for the speed, drink-driving, helmet and seat-belt laws; the mean needs >= 3 of 4
            log_vehicles_per_1000, two_three_wheeler_share
                     WHO Global status report on road safety 2023 indicators: registered vehicles per 1,000
                     people (log) and the share of powered two- and three-wheelers among them
models    Each measure, standardised (mean 0, SD 1 over the countries of the base sample that have it), alone and
          added to the manuscript's country model: negative binomial of the unmarked count with log hours as
          exposure, audited share without a facility, log GDP per capita, urban share and road deaths. Reported per
          SD as a rate ratio with 90% and 95% intervals; equivalent to no effect when the 90% interval lies inside
          0.8 to 1.25. The same with the channelling index as the outcome (simple form from the docs tables):
              psi = [(marked + 0.5) / (unmarked + 0.5)] / [(windows with a facility + 0.5) / (windows without + 0.5)]
          log psi by OLS with HC3 errors on the same terms; ratios are of psi per SD. Every model is run with the
          Qwen3.8-27B audit (docs/audit_by_country.csv) and with the Gemma 4 31B audit (shares rebuilt from the
          Gemma answers with audit_analysis.read_answers). Law: the compilation's legal status and enforcement
          rating (as in streets_or_culture.py) and the WHO enforcement score as an outside check.

    uv run --with pandas --with openpyxl --with pyreadstat --with pdfplumber python scripts/crowd/institutions.py \
        assemble --raw work/country_measures/raw --output work/country_measures/country_measures.csv
    uv run --with pandas --with statsmodels --with scipy --with plotly --with matplotlib python \
        scripts/crowd/institutions.py models --measures work/country_measures/country_measures.csv \
        --gemma-answers ~/crowd-jaywalking-results/audit/gemma/gemma4-31b --output-dir work/country_measures
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

COUNTRIES = Path("docs/audit_by_country.csv")
BOUNDS = (0.8, 1.25)
CONTROLS = "no_facility + log_gdp + urban_pct + traffic_mortality"
# WHO 2018 annex names that differ from ours (matched as a prefix of the annex name)
WHO_NAMES = {"Bosnia and Herzegovina": "Bosnia and", "Gambia": "Gambia", "Iran": "Iran", "South Korea":
             "Republic of Korea", "Russia": "Russian Federation", "Syria": "Syrian Arab", "Türkiye": "Turkey",
             "United States": "United States", "Venezuela": "Venezuela", "Vietnam": "Viet Nam",
             "United Kingdom": "United Kingdom", "Czechia": "Czechia"}
WHO_TABLES = {"speed": range(343, 351), "drink": range(351, 363), "helmet": range(363, 375),
              "seatbelt": range(375, 387)}
HOFSTEDE_NAMES = {"Bosnia and Herzegovina": "Bosnia", "Czechia": "Czech Rep", "United Kingdom": "Great Britain",
                  "South Korea": "Korea South", "United States": "U.S.A.", "Türkiye": "Turkey"}
GS_NAMES = {"UK": "United Kingdom", "Czech Republic": "Czechia", "Turkey": "Türkiye", "Vietnam": "Vietnam"}
MEASURES = {  # name: (label, group)
    "trust_pct": ("Trust (WVS, manuscript)", "norms"),
    "wgi_rule_of_law": ("Rule of law (WGI)", "institutions"),
    "wgi_control_of_corruption": ("Control of corruption (WGI)", "institutions"),
    "wgi_government_effectiveness": ("Government effectiveness (WGI)", "institutions"),
    "prv_2003": ("Rule violations PRV (Gachter-Schulz)", "institutions"),
    "tightness": ("Cultural tightness (Eriksson 2021)", "norms"),
    "metanorm_confrontation": ("Metanorm: confront violators (Eriksson 2021)", "norms"),
    "moral_machine_lawful": ("Moral Machine: spare the lawful (Awad 2018)", "norms"),
    "hofstede_individualism": ("Individualism (Hofstede)", "norms"),
    "hofstede_uncertainty_avoidance": ("Uncertainty avoidance (Hofstede)", "norms"),
    "who_enforcement_mean": ("WHO enforcement, mean of 4 laws (2018)", "enforcement"),
    "who_enforcement_speed": ("WHO speed enforcement (2018)", "enforcement"),
    "illegal": ("Statutory offence (compilation)", "law"),
    "enforced": ("Enforcement strict/moderate (compilation)", "law"),
    "log_vehicles_per_1000": ("Motorisation, log vehicles/1000 (WHO 2023)", "traffic"),
    "two_three_wheeler_share": ("Share of 2-3 wheelers (WHO 2023)", "traffic"),
}


# ---------------------------------------------------------------- assemble

def who2018_enforcement(pdf_path: Path, names: dict[str, str]) -> pd.DataFrame:
    """Enforcement score per law from the annex tables (column headed 'Enforcement'; a table spread over two
    facing pages is one drawing, so names and scores come from the same page). A country's score is the one on the
    first line of its name; for a name wrapped over two lines (no score on its first line) the one within 16 pt
    below it. A dash or a blank means no score."""
    import pdfplumber
    found = {}
    with pdfplumber.open(pdf_path) as pdf:
        for law, pages in WHO_TABLES.items():
            for index in pages:
                words = pdf.pages[index].extract_words()
                heads = [w for w in words if w["text"] == "Country"]
                enforcement = [w for w in words if w["text"] == "Enforcement"]
                if not heads or not enforcement:
                    continue
                x_name, top = heads[0]["x0"], heads[0]["top"]
                centre = (enforcement[0]["x0"] + enforcement[0]["x1"]) / 2
                values = [w for w in words if abs((w["x0"] + w["x1"]) / 2 - centre) < 14 and w["top"] > top + 12
                          and re.fullmatch(r"\d{1,2}|[—–-]", w["text"])]
                lines = {}
                for w in words:
                    if x_name - 1 <= w["x0"] < x_name + 110 and w["top"] > top + 12:
                        lines.setdefault(round(w["top"]), []).append(w)
                for line_top, ws in lines.items():
                    text = " ".join(x["text"] for x in sorted(ws, key=lambda x: x["x0"]))
                    for country, prefix in names.items():
                        if not text.startswith(prefix) or country in found.get(law, {}):
                            continue
                        same = [v for v in values if abs(v["top"] - line_top) <= 7]
                        wrapped = [v for v in values if 7 < v["top"] - line_top <= 16]
                        hit = same or wrapped
                        score = float(hit[0]["text"]) if hit and hit[0]["text"].isdigit() else np.nan
                        found.setdefault(law, {})[country] = score
    rows = []
    for country in names:
        row = {"country": country}
        for law in WHO_TABLES:
            row[f"who_{law}"] = found.get(law, {}).get(country, np.nan)
        rows.append(row)
    table = pd.DataFrame(rows)
    laws = [f"who_{law}" for law in WHO_TABLES]
    table["who_enforcement_mean"] = table[laws].mean(axis=1).where(table[laws].notna().sum(axis=1) >= 3)
    return table.rename(columns={"who_speed": "who_enforcement_speed"})


def assemble(arguments: argparse.Namespace) -> None:
    raw = arguments.raw
    base = pd.read_csv(COUNTRIES)[["country"]]
    iso = pd.read_csv("mapping.csv", usecols=["country", "iso3"]).drop_duplicates("country")
    base = base.merge(iso, on="country", how="left")

    for code, name in (("RL", "wgi_rule_of_law"), ("CC", "wgi_control_of_corruption"),
                       ("GE", "wgi_government_effectiveness")):
        data = json.loads((raw / "worldbank" / f"wgi_{code}.json").read_text(encoding="utf-8"))[1]
        latest = {}
        for x in data:
            if x["value"] is not None and int(x["date"]) > latest.get(x["countryiso3code"], (0, 0))[0]:
                latest[x["countryiso3code"]] = (int(x["date"]), x["value"])
        base[name] = base.iso3.map(lambda c: latest.get(c, (0, np.nan))[1])
        base[f"{name}_year"] = base.iso3.map(lambda c: latest.get(c, (np.nan, 0))[0])
    income = {c["id"]: c["incomeLevel"]["value"] for c in json.loads(
        (raw / "worldbank" / "wb_countries.json").read_text(encoding="utf-8"))[1]}
    base["wb_income_group"] = base.iso3.map(income)

    gs = pd.read_excel(raw / "gachter_schulz" / "moesm76.xlsx")
    gs["country"] = gs.country.replace(GS_NAMES)
    base = base.merge(gs[["country", "PRV2003"]].rename(columns={"PRV2003": "prv_2003"}), on="country", how="left")

    import pyreadstat
    er, _ = pyreadstat.read_sav(str(raw / "eriksson2021" / "Metanorms_and_other_country_measures.sav"))
    er = er.rename(columns={"CountryISO": "iso3", "Tightness_adjusted_scale": "tightness",
                            "metanorm_verbal_controlled": "metanorm_confrontation"})
    base = base.merge(er[["iso3", "tightness", "metanorm_confrontation"]], on="iso3", how="left")

    mm = pd.read_csv(raw / "moral_machine" / "CountriesChangePr.csv", index_col=0)
    base["moral_machine_lawful"] = base.iso3.map(mm["Law [Illegal -> Legal]: Estimates"])

    hof = pd.read_csv(raw / "hofstede" / "6-dimensions-for-website-2015-08-16.csv", sep=";", na_values="#NULL!")
    hof = hof.set_index("country")
    for column, name in (("idv", "hofstede_individualism"), ("uai", "hofstede_uncertainty_avoidance")):
        base[name] = base.country.map(lambda c: hof[column].get(HOFSTEDE_NAMES.get(c, c), np.nan)).astype(float)

    names = {c: WHO_NAMES.get(c, c) for c in base.country}
    base = base.merge(who2018_enforcement(raw / "who" / "gsrrs2018_report.pdf", names), on="country", how="left")

    wb = pd.read_excel(raw / "who" / "gsrrs23_indicators.xlsx", sheet_name="Indicators", header=1)
    wb = wb.rename(columns={"ISO_3 country name": "iso3"})
    vehicles = pd.to_numeric(wb["Total registered vehicles "], errors="coerce")
    wheelers = pd.to_numeric(wb["Powered 2- and 3-wheelers "], errors="coerce")
    population = pd.to_numeric(wb["Population"], errors="coerce")
    cars = pd.to_numeric(wb["Cars and 4-wheeled light vehicles "], errors="coerce")
    # a total smaller than one of its own parts is an entry error in the source (Cyprus, the Philippines): drop it
    vehicles = vehicles.where(~((vehicles < cars) | (vehicles < wheelers)))
    wb = wb.assign(log_vehicles_per_1000=np.log(vehicles / population * 1000),
                   two_three_wheeler_share=(wheelers / vehicles).where(vehicles > 0),
                   who2023_vehicle_year=wb["Year total registered vehicles"])
    base = base.merge(wb[["iso3", "log_vehicles_per_1000", "two_three_wheeler_share", "who2023_vehicle_year"]],
                      on="iso3", how="left")
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    base.to_csv(arguments.output, index=False, float_format="%.5g")
    print(base.notna().sum().to_string())


# ---------------------------------------------------------------- models

def gemma_country_and_city(windows_csv: Path, answers: Path, qwen_answers: Path) -> tuple:
    """Gemma's shares on the windows both models answered (8,509), as for docs/audit_models_gemma.json."""
    from audit_analysis import read_answers
    from exclusions import read_windows
    w = read_answers(read_windows(windows_csv), answers)
    both = set(read_answers(read_windows(windows_csv), qwen_answers).clip_id)
    w = w[w.clip_id.isin(both)]
    country = w.groupby("country").agg(windows=("clip_id", "size"), no_facility=("no_facility", "mean"),
                                       needs_crossing=("needs_crossing", "mean")).reset_index()
    city = w.groupby(["country", "locality"]).agg(windows=("clip_id", "size"), no_facility=("no_facility", "mean"),
                                                  needs_crossing=("needs_crossing", "mean")).reset_index()
    return country, city


def base_table(audit: str, gemma: pd.DataFrame | None) -> pd.DataFrame:
    data = pd.read_csv(COUNTRIES)
    if audit == "gemma":
        data = data.drop(columns=["windows", "no_facility", "needs_crossing"]).merge(
            gemma[["country", "windows", "no_facility", "needs_crossing"]], on="country", how="inner")
    rates = pd.read_csv("docs/jaywalking_rates.csv")[["country", "at_zebra_or_light"]]
    data = data.merge(rates, on="country", how="left")
    soc = pd.read_csv("docs/streets_or_culture_countries.csv")[["country", "trust_pct", "illegal", "enforced"]]
    data = data.merge(soc, on="country", how="left")
    data["log_gdp"] = np.log(data.gdp_pc_ppp)
    with_facility = data.windows * (1 - data.no_facility)
    without = data.windows * data.no_facility
    data["log_psi"] = (np.log((data.at_zebra_or_light + 0.5) / (data.unmarked + 0.5))
                       - np.log((with_facility + 0.5) / (without + 0.5)))
    return data


def effect(fit, term: str) -> dict:
    b, se = float(fit.params[term]), float(fit.bse[term])
    z90, z95 = 1.6448536, 1.959964
    entry = {"ratio": math.exp(b), "ci90": [math.exp(b - z90 * se), math.exp(b + z90 * se)],
             "ci95": [math.exp(b - z95 * se), math.exp(b + z95 * se)], "p": float(fit.pvalues[term])}
    entry["equivalent"] = bool(BOUNDS[0] < entry["ci90"][0] and entry["ci90"][1] < BOUNDS[1])
    return entry


def fit_models(data: pd.DataFrame, measure: str) -> dict:
    import statsmodels.formula.api as smf
    d = data.dropna(subset=[measure, "log_gdp", "urban_pct", "traffic_mortality", "no_facility"]).copy()
    out = {"n": int(len(d)), "countries_missing": sorted(set(data.country) - set(d.country))}
    if len(d) < 12:
        out["note"] = "too few countries to fit"
        return out
    if len(d) < 30:
        out["note"] = "fewer than 30 countries: seven parameters, not interpretable"
    sd = float(d[measure].std())
    out["sd"] = sd
    out["spearman_with"] = {c: float(d[[measure, c]].corr("spearman").iloc[0, 1])
                            for c in ("no_facility", "log_gdp", "urban_pct", "traffic_mortality")}
    d["z"] = (d[measure] - d[measure].mean()) / sd
    nb = {}
    for name, formula in (("alone", "unmarked ~ z"), ("with_streets_and_controls", f"unmarked ~ {CONTROLS} + z"),
                          ("base_same_sample", f"unmarked ~ {CONTROLS}")):
        fit = smf.negativebinomial(formula, d, exposure=d.hours).fit(disp=0, maxiter=5000, method="bfgs")
        fit = smf.negativebinomial(formula, d, exposure=d.hours).fit(disp=0, maxiter=500, start_params=fit.params)
        if "z" in fit.params:
            nb[name] = effect(fit, "z")
        nb[name + "_streets_per_10_points"] = (math.exp(0.1 * fit.params["no_facility"])
                                               if "no_facility" in fit.params else None)
        nb[name + "_converged"] = bool(fit.mle_retvals.get("converged", True))
    out["rate"] = nb
    psi = {}
    for name, formula in (("alone", "log_psi ~ z"), ("with_streets_and_gdp", "log_psi ~ no_facility + log_gdp + z"),
                          ("with_streets_and_controls", f"log_psi ~ {CONTROLS} + z")):
        fit = smf.ols(formula, d).fit(cov_type="HC3")
        psi[name] = effect(fit, "z")
    out["psi"] = psi
    if set(d[measure].dropna().unique()) <= {0.0, 1.0}:
        fit = smf.negativebinomial(f"unmarked ~ {CONTROLS} + {measure}", d, exposure=d.hours).fit(
            disp=0, maxiter=5000, method="bfgs")
        out["rate"]["binary_contrast_with_controls"] = effect(fit, measure)
    return out


SENSITIVITY = ("who_enforcement_mean", "who_enforcement_speed", "enforced", "wgi_rule_of_law", "trust_pct")


def base_check(data: pd.DataFrame) -> dict:
    """The manuscript's country model on all countries with controls (reproduces docs/audit_models*.json)."""
    import statsmodels.formula.api as smf
    d = data.dropna(subset=["log_gdp", "urban_pct", "traffic_mortality"])
    fit = smf.negativebinomial(f"unmarked ~ {CONTROLS}", d, exposure=d.hours).fit(disp=0, maxiter=2000)
    z = d.assign(z_gdp=(d.log_gdp - d.log_gdp.mean()) / d.log_gdp.std())
    psi = smf.ols("log_psi ~ no_facility + z_gdp", z).fit(cov_type="HC3")
    return {"n": len(d), "streets_per_10_points": math.exp(0.1 * fit.params["no_facility"]),
            "p": float(fit.pvalues["no_facility"]), "psi_per_sd_log_gdp_with_streets": effect(psi, "z_gdp")}


def sensitivity(data: pd.DataFrame, measure: str) -> dict:
    """For the measures that matter for the claim: without the three highest rates, with continent fixed effects
    (continent as in audit_analysis.py), and the range over leaving out each country."""
    import statsmodels.formula.api as smf
    d = data.dropna(subset=[measure, "log_gdp", "urban_pct", "traffic_mortality"]).copy()
    d["z"] = (d[measure] - d[measure].mean()) / d[measure].std()
    continents = pd.read_csv("mapping.csv", usecols=["country", "continent"])
    d["continent"] = d.country.map(continents.groupby("country").continent.agg(lambda x: x.value_counts().index[0]))

    def fit(table: pd.DataFrame, extra: str = "") -> dict:
        f = smf.negativebinomial(f"unmarked ~ {CONTROLS} + z{extra}", table, exposure=table.hours).fit(
            disp=0, maxiter=5000, method="bfgs")
        return {"n": int(f.nobs), **effect(f, "z")}

    top = list(d.sort_values("rate", ascending=False).country[:3])
    each = {c: fit(d[d.country != c]) for c in d.country}
    return {"without_top_3": {"countries": top, **fit(d[~d.country.isin(top)])},
            "continent_fixed_effects": fit(d, " + C(continent)"),
            "leave_one_out_ratio_range": [min(e["ratio"] for e in each.values()),
                                          max(e["ratio"] for e in each.values())],
            "leave_one_out_largest_p": max((e["p"], c) for c, e in each.items())}


def law_checks(data: pd.DataFrame) -> dict:
    import statsmodels.formula.api as smf
    from scipy import stats
    out = {}
    law = data.dropna(subset=["illegal", "enforced"])
    both = law.dropna(subset=["who_enforcement_mean"])
    rho, p = stats.spearmanr(both.enforced, both.who_enforcement_mean)
    out["compilation_enforced_vs_who_mean_spearman"] = {"n": len(both), "rho": rho, "p": p}
    rho, p = stats.mannwhitneyu(both[both.enforced == 1].who_enforcement_mean,
                                both[both.enforced == 0].who_enforcement_mean)
    out["who_mean_enforced_vs_not"] = {"median_enforced": float(both[both.enforced == 1].who_enforcement_mean
                                                                .median()),
                                       "median_not": float(both[both.enforced == 0].who_enforcement_mean.median()),
                                       "mannwhitney_p": float(p)}
    d = both.dropna(subset=["log_gdp", "urban_pct", "traffic_mortality"]).copy()
    d["z_who"] = (d.who_enforcement_mean - d.who_enforcement_mean.mean()) / d.who_enforcement_mean.std()
    fit = smf.negativebinomial(f"unmarked ~ {CONTROLS} + illegal + enforced + z_who", d, exposure=d.hours).fit(
        disp=0, maxiter=5000, method="bfgs")
    out["rate_all_three_law_terms"] = {"n": len(d), "illegal": effect(fit, "illegal"),
                                       "enforced": effect(fit, "enforced"), "who_per_sd": effect(fit, "z_who")}
    return out


def plot(results: dict, output_dir: Path) -> None:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    panels = [("qwen", "rate"), ("gemma", "rate"), ("qwen", "psi"), ("gemma", "psi")]
    titles = [f"{'Unmarked rate' if o == 'rate' else 'Channelling psi'}, {a.capitalize()} audit" for a, o in panels]
    fig = make_subplots(rows=1, cols=4, shared_yaxes=True, subplot_titles=titles, horizontal_spacing=0.02)
    names = [m for m in MEASURES if "rate" in results["qwen"].get(m, {}) and results["qwen"][m]["n"] >= 30]
    labels = [f"{MEASURES[m][0]} (n={results['qwen'][m]['n']})" for m in names]
    for col, (audit, outcome) in enumerate(panels, start=1):
        for x, dash in ((BOUNDS[0], "dash"), (1.0, "solid"), (BOUNDS[1], "dash")):
            fig.add_trace(go.Scatter(x=[x, x], y=[labels[0], labels[-1]], mode="lines", showlegend=False,
                                     line=dict(color="#969696", width=1, dash=dash)), row=1, col=col)
        for label, m in zip(labels, names):
            r = results[audit][m][outcome]["with_streets_and_controls"]
            colour = ("#1b7837" if r["equivalent"] else "#b2182b" if r["ci95"][0] > 1 or r["ci95"][1] < 1
                      else "#525252")
            for level, width in (("ci95", 1.5), ("ci90", 5)):
                fig.add_trace(go.Scatter(x=r[level], y=[label, label], mode="lines", showlegend=False,
                                         line=dict(color=colour, width=width)), row=1, col=col)
            fig.add_trace(go.Scatter(x=[r["ratio"]], y=[label], mode="markers", showlegend=False,
                                     marker=dict(color="white", size=8, line=dict(color=colour, width=2))),
                          row=1, col=col)
        fig.update_xaxes(type="log", range=[math.log10(0.45), math.log10(2.0)], title_text="ratio per SD",
                         row=1, col=col)
    fig.update_yaxes(categoryorder="array", categoryarray=labels, autorange="reversed")
    fig.update_layout(height=160 + 34 * len(names), width=1500, template="simple_white",
                      title="Each measure added to streets + log GDP + urban share + road deaths: ratio per SD, "
                            "90% (thick), 95% (thin) intervals; dashed 0.8 and 1.25;<br>green = equivalent to none, "
                            "red = 95% interval excludes 1, grey = neither. Measures with < 30 countries left out "
                            "(PRV, n = 13)", margin=dict(t=110))
    fig.write_html(output_dir / "institutions_coefficients.html", include_plotlyjs=True)
    try:
        fig.write_image(output_dir / "institutions_coefficients.png", scale=2)
    except Exception as error:  # kaleido missing: say so, the html is the figure
        print("png not written:", error)


def models(arguments: argparse.Namespace) -> None:
    measures = pd.read_csv(arguments.measures).drop(columns=["iso3"])
    gemma_country, _ = gemma_country_and_city(arguments.windows, arguments.gemma_answers, arguments.qwen_answers)
    results = {"definitions": {"bounds_per_sd": BOUNDS, "controls": CONTROLS,
                               "psi": "[(marked+0.5)/(unmarked+0.5)] / [(windows with facility+0.5)/(windows "
                                      "without+0.5)], log scale, OLS HC3"}}
    tables = []
    for audit in ("qwen", "gemma"):
        data = base_table(audit, gemma_country).merge(measures, on="country", how="left")
        results[audit] = {m: fit_models(data, m) for m in MEASURES}
        results[audit]["law_checks"] = law_checks(data)
        results[audit]["base_model"] = base_check(data)
        results[audit]["sensitivity"] = {m: sensitivity(data, m) for m in SENSITIVITY}
        for m in MEASURES:
            r = results[audit][m]
            if "rate" not in r:
                tables.append({"audit": audit, "measure": m, "n": r["n"], "note": r.get("note")})
                continue
            for outcome in ("rate", "psi"):
                for spec in ("alone", "with_streets_and_gdp", "with_streets_and_controls"):
                    if spec not in r[outcome]:
                        continue
                    e = r[outcome][spec]
                    tables.append({"audit": audit, "measure": m, "label": MEASURES[m][0], "group": MEASURES[m][1],
                                   "n": r["n"], "outcome": outcome, "spec": spec, "ratio_per_sd": e["ratio"],
                                   "ci90_low": e["ci90"][0], "ci90_high": e["ci90"][1], "ci95_low": e["ci95"][0],
                                   "ci95_high": e["ci95"][1], "p": e["p"], "equivalent_0.8_1.25": e["equivalent"]})
    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    (arguments.output_dir / "institutions_models.json").write_text(
        json.dumps(results, indent=1, default=float) + "\n", encoding="utf-8")
    pd.DataFrame(tables).to_csv(arguments.output_dir / "institutions_effects.csv", index=False, float_format="%.4g")
    gemma_country.to_csv(arguments.output_dir / "gemma_country_shares.csv", index=False, float_format="%.4f")
    plot(results, arguments.output_dir)
    keep = pd.DataFrame(tables)
    print(keep[keep.spec == "with_streets_and_controls"].to_string())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("assemble", "models"))
    parser.add_argument("--raw", type=Path, default=Path("work/country_measures/raw"))
    parser.add_argument("--output", type=Path, default=Path("work/country_measures/country_measures.csv"))
    parser.add_argument("--measures", type=Path, default=Path("work/country_measures/country_measures.csv"))
    parser.add_argument("--windows", type=Path, default=Path("results/audit_windows.csv"))
    parser.add_argument("--gemma-answers", type=Path,
                        default=Path.home() / "crowd-jaywalking-results/audit/gemma/gemma4-31b")
    parser.add_argument("--qwen-answers", type=Path,
                        default=Path.home() / "crowd-jaywalking-results/audit/qwen/answers/qwen3.8-27b")
    parser.add_argument("--output-dir", type=Path, default=Path("work/country_measures"))
    arguments = parser.parse_args()
    assemble(arguments) if arguments.step == "assemble" else models(arguments)


if __name__ == "__main__":
    main()
