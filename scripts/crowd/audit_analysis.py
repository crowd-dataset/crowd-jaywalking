"""Unmarked crossings against the independent street audit, at segment, city and country level.

The street audit (spike/audit_client.py, vlm-street-audit's prompt with Qwen3.8-27B) coded random 10-second windows
of the analysed footage, drawn without looking at any crossing (scripts/crowd/sample_audit_windows.py). A window
is *without a crossing facility* when the audit codes crossing_facility as none, and *needs a crossing* when it
also sees a reason to cross. Unmarked crossings per segment come from the run summaries.

Models (negative binomial, log hours of footage as exposure):
  segment  unmarked ~ share of the segment's windows without a facility + country fixed effects (within country)
  city     unmarked ~ share of the city's windows without a facility, cities with >= --min-windows windows,
           GEE with an exchangeable correlation within country (cities of one country are not independent)
  country  unmarked ~ share without a facility (+ log GDP per capita, urban share, road deaths)
The audit share is also compared with the marking check's share of scenes without crossing infrastructure.
Robustness: other exposures (people tracked, crossings detected), the country and city models without the three
countries with the highest rates (and with each country left out in turn), and with each continent left out
(continent from --mapping, the one most of a country's cities are in).

    uv run --with pandas --with statsmodels python scripts/crowd/audit_analysis.py results/audit_windows.csv \
        <answers folder> paper_data/stats/summary_*.json --controls docs/country_controls.csv --output-dir docs
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

from exclusions import drop_excluded, load_summary, read_windows


def read_answers(windows: pd.DataFrame, folder: Path) -> pd.DataFrame:
    rows = []
    windows = drop_excluded(windows)  # windows of excluded segments (configs/excluded_segments.csv)
    for clip_id in windows.clip_id:
        path = folder / f"{clip_id}.json"
        if not path.is_file():
            continue
        answer = json.loads(path.read_text(encoding="utf-8")).get("answer")
        if not answer:
            continue
        crossing, road = answer["crossing"], answer["road"]
        sides = [answer["left_side"]["footway"], answer["right_side"]["footway"]]
        rows.append({"clip_id": clip_id, "facility": crossing["crossing_facility"],
                     "no_facility": crossing["crossing_facility"] == "none",
                     "demand": bool(crossing["crossing_demand"]),
                     "needs_crossing": bool(crossing["crossing_demand"]) and crossing["crossing_facility"] == "none",
                     "no_footway": any(s in ("informal_path_1m_or_more", "informal_path_under_1m", "none")
                                       for s in sides),
                     "urban": road["area_type"] == "urban", "wide_road": road["number_of_lanes"] == "4_or_more",
                     "motorway": answer["scene"]["road_type"] == "motorway", "transit": road["transit_stops"] != "0"})
    return windows.merge(pd.DataFrame(rows), on="clip_id")


def segments_table(paths: list[Path]) -> pd.DataFrame:
    seen, rows = set(), []
    for path in sorted(paths):
        for s in load_summary(path)["segments"]:
            if s["video_key"] not in seen:
                seen.add(s["video_key"])
                rows.append(s)
    data = pd.DataFrame(rows)
    data["judged"] = (data.jaywalking + data.compliant) > 0
    data["check_without"] = data.judged & (data.compliant == 0)
    return data


def p_text(value: float) -> str:
    return "p < 0.001" if value < 0.001 else f"p = {value:.3f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("windows", type=Path)
    parser.add_argument("answers", type=Path)
    parser.add_argument("summaries", nargs="+", type=Path)
    parser.add_argument("--controls", type=Path, default=Path("docs/country_controls.csv"))
    parser.add_argument("--mapping", type=Path, default=Path("mapping.csv"), help="CROWD mapping, for continents")
    parser.add_argument("--min-windows", type=int, default=9)
    parser.add_argument("--output-dir", type=Path, default=Path("docs"))
    arguments = parser.parse_args()

    windows = read_answers(read_windows(arguments.windows), arguments.answers)
    segments = segments_table(arguments.summaries)
    report = {"windows_answered": len(windows)}

    # Segment level: the audited segments, within country.
    per_segment = windows.groupby("video_key").agg(no_facility=("no_facility", "mean"),
                                                   needs=("needs_crossing", "mean")).reset_index()
    seg = per_segment.merge(segments, on="video_key")
    fit = smf.negativebinomial("jaywalking ~ no_facility + C(country)", seg, exposure=seg.hours).fit(
        disp=0, maxiter=1000)
    report["segment"] = {"n": len(seg), "ratio_all_vs_none": float(np.exp(fit.params["no_facility"])),
                         "p": float(fit.pvalues["no_facility"])}

    # City and country tables.
    def level(keys: list[str]) -> pd.DataFrame:
        audit = windows.groupby(keys).agg(windows=("clip_id", "size"), no_facility=("no_facility", "mean"),
                                          needs_crossing=("needs_crossing", "mean"),
                                          no_footway=("no_footway", "mean"), urban=("urban", "mean"),
                                          wide_road=("wide_road", "mean"), motorway=("motorway", "mean"),
                                          transit=("transit", "mean")).reset_index()
        crossings = segments.groupby(keys).agg(segments=("video_key", "size"), hours=("hours", "sum"),
                                               unmarked=("jaywalking", "sum"), judged=("judged", "sum"),
                                               check_without=("check_without", "sum"),
                                               tracked=("tracked", "sum"), detected=("detected", "sum")).reset_index()
        table = audit.merge(crossings, on=keys)
        table["rate"] = table.unmarked / table.hours
        table["check_share"] = table.check_without / table.judged.replace(0, np.nan)
        return table

    city = level(["country", "locality"])
    country = level(["country"]).merge(pd.read_csv(arguments.controls), on="country", how="left")
    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    city.round(4).to_csv(arguments.output_dir / "audit_by_city.csv", index=False)
    country.round(4).to_csv(arguments.output_dir / "audit_by_country.csv", index=False)

    c = city[city.windows >= arguments.min_windows].copy()
    gee = smf.gee("unmarked ~ no_facility", "country", c, family=sm.families.NegativeBinomial(alpha=1.0),
                  cov_struct=sm.cov_struct.Exchangeable(), exposure=c.hours).fit()
    rho, p_rho = stats.spearmanr(c.no_facility, c.rate)
    report["city"] = {"n": len(c), "countries": int(c.country.nunique()), "spearman": rho, "p_spearman": p_rho,
                      "ratio_per_10_points": float(np.exp(0.1 * gee.params["no_facility"])),
                      "p": float(gee.pvalues["no_facility"])}

    # City controls: the city's population (CROWD mapping), its pedestrians per hour, the audit's road mix (wide
    # roads, motorways, transit stops, urban area) and the country's GDP, urban share and road deaths; then cities
    # compared within their own country only (country fixed effects, countries with two or more cities).
    mapping = pd.read_csv(arguments.mapping, usecols=["country", "locality", "population_locality", "gmp"])
    mapping = mapping.groupby(["country", "locality"]).first().reset_index()
    cc = c.merge(mapping, on=["country", "locality"], how="left").merge(
        pd.read_csv(arguments.controls), on="country", how="left")
    cc = cc.assign(log_population=np.log(cc.population_locality), log_gdp=np.log(cc.gdp_pc_ppp),
                   log_people_per_hour=np.log(cc.tracked / cc.hours),
                   log_gmp_per_person=np.log(cc.gmp * 1e9 / cc.population_locality))
    city_controls = ("log_population + log_people_per_hour + wide_road + motorway + transit + urban"
                     " + log_gdp + urban_pct + traffic_mortality")
    report["city_controlled"] = {}
    for name, extra in (("controls", ""), ("controls_with_gmp", " + log_gmp_per_person")):
        d = cc.replace([np.inf, -np.inf], np.nan).dropna(
            subset=["log_population", "log_people_per_hour", "log_gdp", "urban_pct", "traffic_mortality"]
            + (["log_gmp_per_person"] if extra else []))
        f = smf.gee(f"unmarked ~ no_facility + {city_controls}{extra}", "country", d,
                    family=sm.families.NegativeBinomial(alpha=1.0), cov_struct=sm.cov_struct.Exchangeable(),
                    exposure=d.hours).fit()
        report["city_controlled"][name] = {
            "n": len(d), "countries": int(d.country.nunique()),
            "ratio_per_10_points": float(np.exp(0.1 * f.params["no_facility"])), "p": float(f.pvalues["no_facility"]),
            "controls": {v: {"coefficient": float(f.params[v]), "p": float(f.pvalues[v])}
                         for v in f.params.index if v not in ("Intercept", "no_facility")}}
    d = cc[cc.groupby("country").locality.transform("size") > 1]
    f = smf.negativebinomial("unmarked ~ no_facility + C(country)", d, exposure=d.hours).fit(disp=0, maxiter=2000)
    report["city_controlled"]["within_country"] = {
        "n": len(d), "countries": int(d.country.nunique()),
        "ratio_per_10_points": float(np.exp(0.1 * f.params["no_facility"])), "p": float(f.pvalues["no_facility"])}
    f = smf.negativebinomial("unmarked ~ no_facility + log_population + log_people_per_hour + wide_road + motorway"
                             " + transit + urban + C(country)", d, exposure=d.hours).fit(disp=0, maxiter=2000)
    report["city_controlled"]["within_country_with_city_controls"] = {
        "n": len(d), "countries": int(d.country.nunique()),
        "ratio_per_10_points": float(np.exp(0.1 * f.params["no_facility"])), "p": float(f.pvalues["no_facility"])}

    k = country.copy()
    k["log_gdp"] = np.log(k.gdp_pc_ppp)
    plain = smf.negativebinomial("unmarked ~ no_facility", k, exposure=k.hours).fit(disp=0, maxiter=1000)
    k2 = k.dropna(subset=["log_gdp", "urban_pct", "traffic_mortality"])
    full = smf.negativebinomial("unmarked ~ no_facility + log_gdp + urban_pct + traffic_mortality", k2,
                                exposure=k2.hours).fit(disp=0, maxiter=1000)
    rho, p_rho = stats.spearmanr(k.no_facility, k.rate)
    agree, p_agree = stats.spearmanr(k.no_facility, k.check_share, nan_policy="omit")
    report["country"] = {
        "n": len(k), "spearman": rho, "p_spearman": p_rho,
        "ratio_per_10_points": float(np.exp(0.1 * plain.params["no_facility"])),
        "p": float(plain.pvalues["no_facility"]),
        "controlled_n": len(k2), "controlled_ratio_per_10_points": float(np.exp(0.1 * full.params["no_facility"])),
        "controlled_p": float(full.pvalues["no_facility"]),
        "controls_p": {v: float(full.pvalues[v]) for v in ("log_gdp", "urban_pct", "traffic_mortality")},
        "audit_vs_marking_check_spearman": agree, "audit_vs_marking_check_p": p_agree}
    # Robustness: more people on the street means more crossings of every kind, so replace hours as the exposure
    # by the people tracked or by all crossings detected in stage 1 (the latter models the unmarked share).
    robust = {}
    for name, table, grouped in (("country", k, False), ("city", c, True)):
        for exposure in ("tracked", "detected"):
            d = table[table[exposure] > 0].copy()
            if grouped:
                f = smf.gee("unmarked ~ no_facility", "country", d, family=sm.families.NegativeBinomial(alpha=1.0),
                            cov_struct=sm.cov_struct.Exchangeable(), exposure=d[exposure]).fit()
            else:
                f = smf.negativebinomial("unmarked ~ no_facility", d, exposure=d[exposure]).fit(disp=0, maxiter=1000)
            robust[f"{name}_per_{exposure}"] = {"n": len(d),
                                                "ratio_per_10_points": float(np.exp(0.1 * f.params["no_facility"])),
                                                "p": float(f.pvalues["no_facility"])}
        d = table[table.tracked > 0].assign(log_people_per_hour=lambda x: np.log(x.tracked / x.hours))
        formula = "unmarked ~ no_facility + log_people_per_hour"
        if grouped:
            f = smf.gee(formula, "country", d, family=sm.families.NegativeBinomial(alpha=1.0),
                        cov_struct=sm.cov_struct.Exchangeable(), exposure=d.hours).fit()
        else:
            f = smf.negativebinomial(formula, d, exposure=d.hours).fit(disp=0, maxiter=1000)
        robust[f"{name}_hours_with_people_per_hour"] = {
            "n": len(d), "ratio_per_10_points": float(np.exp(0.1 * f.params["no_facility"])),
            "p": float(f.pvalues["no_facility"]), "people_per_hour_p": float(f.pvalues["log_people_per_hour"])}
    d = k2[k2.detected > 0]
    f = smf.negativebinomial("unmarked ~ no_facility + log_gdp + urban_pct + traffic_mortality", d,
                             exposure=d.detected).fit(disp=0, maxiter=1000)
    robust["country_per_detected_controlled"] = {
        "n": len(d), "ratio_per_10_points": float(np.exp(0.1 * f.params["no_facility"])),
        "p": float(f.pvalues["no_facility"])}

    # Outliers and regions: refit without the countries with the highest rates, without each country in turn,
    # and without each continent.
    continents = pd.read_csv(arguments.mapping, usecols=["country", "continent"])
    continent = continents.groupby("country").continent.agg(lambda x: x.value_counts().index[0])
    k["continent"], c["continent"] = k.country.map(continent), c.country.map(continent)
    controls = "no_facility + log_gdp + urban_pct + traffic_mortality"

    def ratio(table: pd.DataFrame, kind: str) -> dict:
        if kind == "city":
            f = smf.gee("unmarked ~ no_facility", "country", table, family=sm.families.NegativeBinomial(alpha=1.0),
                        cov_struct=sm.cov_struct.Exchangeable(), exposure=table.hours).fit()
        else:
            d = table.dropna(subset=["log_gdp", "urban_pct", "traffic_mortality"]) if kind == "controlled" else table
            f = smf.negativebinomial(f"unmarked ~ {controls if kind == 'controlled' else 'no_facility'}", d,
                                     exposure=d.hours).fit(disp=0, maxiter=1000)
        return {"n": int(f.nobs), "ratio_per_10_points": float(np.exp(0.1 * f.params["no_facility"])),
                "p": float(f.pvalues["no_facility"])}

    top = list(k.sort_values("rate", ascending=False).country[:3])
    levels = (("country", k), ("controlled", k), ("city", c))
    robust["without_top_3"] = {"countries": top, **{kind: ratio(t[~t.country.isin(top)], kind) for kind, t in levels}}
    for kind in ("country", "controlled"):
        each = {name: ratio(k[k.country != name], kind) for name in k.country}
        low = min(each, key=lambda x: each[x]["ratio_per_10_points"])
        high = max(each, key=lambda x: each[x]["ratio_per_10_points"])
        weakest = max(each, key=lambda x: each[x]["p"])
        robust[f"leave_one_country_out_{kind}"] = {
            "lowest": {"without": low, **each[low]}, "highest": {"without": high, **each[high]},
            "largest_p": {"without": weakest, **each[weakest]}}
    robust["leave_one_continent_out"] = {
        name: {"countries_left_out": int((k.continent == name).sum()),
               **{kind: ratio(t[t.continent != name], kind) for kind, t in levels}}
        for name in sorted(k.continent.unique())}
    report["robustness"] = robust
    (arguments.output_dir / "audit_models.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
