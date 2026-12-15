"""Crossing provision around the audited cities from OpenStreetMap, a measure that does not come from the video.

For each city of the street audit with >= --min-windows audited windows (docs/audit_by_city.csv), around the city's
point in the CROWD mapping (mapping.csv lat/lon; a locality is also matched by its locality_aka names):

  fetch    Overpass API, one request at a time, at least --pause seconds apart, exponential backoff on errors and
           busy servers, raw responses cached gzipped (re-running only fetches what is missing). Queries:
             nodes   highway=crossing and highway=traffic_signals within 10 km, with coordinates and tags (the 2 and
                     5 km counts are taken from these by distance); if 10 km fails, 5 km.
             roads   total length of ways highway=trunk|primary|secondary|tertiary|unclassified|residential|
                     living_street within R km (and of the main roads, trunk to tertiary), for R = 5, 2, 10.
                     A way that touches the circle counts with its whole length (Overpass around + length()).
           Requests carry a generic User-Agent and nothing else that identifies the client.
  measures Per city and radius: crossing nodes by type
             signalised  crossing=traffic_signals, crossing:signals=yes, or crossing_ref pelican/toucan/puffin/pegasus
             marked      crossing=marked|zebra|uncontrolled, crossing_ref=zebra, or crossing:markings other than no
             unmarked    crossing=unmarked|no, or crossing:markings=no
             untyped     highway=crossing with none of the above
           facility density = (marked + signalised) crossing nodes per km of road (primary, as in the analysis plan);
           all_crossing density = all highway=crossing nodes except unmarked per km (sensitivity);
           signals density = highway=traffic_signals nodes per km (sensitivity). Completeness proxy: the share of
           crossing nodes with a type (not untyped).

    uv run --with requests --with pandas python scripts/crowd/osm_crossings.py fetch --nodes-km 5 --road-km 5 2 10
    uv run --with pandas python scripts/crowd/osm_crossings.py measures --output-dir work/country_measures
"""

from __future__ import annotations

import argparse
import ast
import gzip
import json
import math
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

# maps.mail.ru answers node queries quickly but returns 504 for every way query (checked 2026-12-07), so roads go to
# the overpass-api.de servers only. Queries ask for at most 180 s (mail.ru refuses longer limits).
ENDPOINTS = {"nodes": ["https://maps.mail.ru/osm/tools/overpass/api/interpreter",
                       "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
                       "https://z.overpass-api.de/api/interpreter"],
             "roads": ["https://z.overpass-api.de/api/interpreter", "https://overpass-api.de/api/interpreter"]}
USER_AGENT = "osm-research-client/1.0"
ROADS = "trunk|primary|secondary|tertiary|unclassified|residential|living_street"
MAIN = "trunk|primary|secondary|tertiary"
RADII_KM = (2, 5, 10)


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def city_points(cities_csv: Path, mapping_csv: Path, min_windows: int) -> list[dict]:
    import csv
    points = {}
    with mapping_csv.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            names = [row["locality"]]
            try:
                names += list(ast.literal_eval(row["locality_aka"].replace("[", "['").replace("]", "']")
                                               .replace(",", "','")) if row["locality_aka"] not in ("", "[]") else [])
            except (ValueError, SyntaxError):
                pass
            for name in names:
                points.setdefault((row["country"], name.strip()), (float(row["lat"]), float(row["lon"])))
    cities = []
    with cities_csv.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if int(row["windows"]) < min_windows:
                continue
            lat, lon = points[(row["country"], row["locality"])]
            cities.append({"country": row["country"], "locality": row["locality"], "lat": lat, "lon": lon,
                           "key": slug(f"{row['country']}_{row['locality']}")})
    return cities


def query(kind: str, radius_m: int, lat: float, lon: float) -> str:
    around = f"around:{radius_m},{lat:.6f},{lon:.6f}"
    if kind == "nodes":
        return (f"[out:json][timeout:180];(node({around})[highway=crossing];node({around})[highway=traffic_signals];);"
                "out body qt;")
    return (f'[out:json][timeout:180];way({around})[highway~"^({ROADS})$"]->.r;make stat len=sum(length());out;'
            f'way.r[highway~"^({MAIN})$"];make stat main=sum(length());out;')


def fetch(arguments: argparse.Namespace) -> None:
    import requests
    raw = arguments.output_dir / "raw" / "osm"
    raw.mkdir(parents=True, exist_ok=True)
    log = (arguments.output_dir / "raw" / "osm_fetch_log.csv").open("a", encoding="utf-8")
    cities = city_points(arguments.cities, arguments.mapping, arguments.min_windows)
    jobs = ([(c, "nodes", arguments.nodes_km) for c in cities]
            + [(c, "roads", r) for r in arguments.road_km for c in cities])
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})
    last = 0.0
    for city, kind, radius in jobs:
        path = raw / f"{city['key']}_{kind}_{radius}km.json.gz"
        if path.exists() or (kind == "nodes" and any((raw / f"{city['key']}_nodes_{r}km.json.gz").exists()
                                                     for r in (5, 10))):
            continue
        radii = [radius, 5] if kind == "nodes" and radius == 10 else [radius]
        done = False
        for r in radii:
            body = query(kind, r * 1000, city["lat"], city["lon"])
            wait = 15.0
            for attempt in range(arguments.attempts):
                endpoint = ENDPOINTS[kind][attempt % len(ENDPOINTS[kind])]
                time.sleep(max(0.0, arguments.pause - (time.time() - last)))
                started = time.time()
                status, note = -1, ""
                try:
                    response = session.post(endpoint, data={"data": body}, timeout=400)
                    status = response.status_code
                    text = response.text
                    ok = status == 200 and text.lstrip().startswith("{") and '"remark"' not in text[-2000:]
                    if status == 200 and not ok:
                        note = re.sub(r"\s+", " ", text[-300:])
                except requests.RequestException as error:
                    ok, note = False, type(error).__name__
                last = time.time()
                log.write(f"{datetime.now(timezone.utc).isoformat(timespec='seconds')},{city['key']},{kind},{r},"
                          f"{endpoint.split('/')[2]},{status},{last - started:.1f},{int(ok)},"
                          f"\"{note.replace(chr(34), chr(39))}\"\n")
                log.flush()
                if ok:
                    out = raw / f"{city['key']}_{kind}_{r}km.json.gz"
                    with gzip.open(out, "wt", encoding="utf-8") as handle:
                        handle.write(text)
                    done = True
                    break
                if "timeout" in note.lower() or "Query timed out" in note:
                    break  # server-side timeout: try the smaller radius instead of hammering
                time.sleep(wait)
                wait = min(wait * 2, 180.0)
            if done:
                break
        print(city["key"], kind, radius, "ok" if done else "FAILED", flush=True)


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = (math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return 2 * 6371.0088 * math.asin(math.sqrt(a))


def crossing_type(tags: dict) -> str:
    crossing = tags.get("crossing", "")
    ref = tags.get("crossing_ref", "")
    markings = tags.get("crossing:markings", "")
    if crossing == "traffic_signals" or tags.get("crossing:signals") == "yes" or ref in (
            "pelican", "toucan", "puffin", "pegasus"):
        return "signalised"
    if crossing in ("unmarked", "no") or markings == "no":
        return "unmarked"
    if crossing in ("marked", "zebra", "uncontrolled") or ref == "zebra" or markings not in ("", "no"):
        return "marked"
    return "untyped"


def measures(arguments: argparse.Namespace) -> None:
    raw = arguments.output_dir / "raw" / "osm"
    rows = []
    for city in city_points(arguments.cities, arguments.mapping, arguments.min_windows):
        nodes_radius = 10 if (raw / f"{city['key']}_nodes_10km.json.gz").exists() else (
            5 if (raw / f"{city['key']}_nodes_5km.json.gz").exists() else None)
        elements = []
        if nodes_radius:
            with gzip.open(raw / f"{city['key']}_nodes_{nodes_radius}km.json.gz", "rt", encoding="utf-8") as handle:
                elements = json.load(handle)["elements"]
            for e in elements:
                e["distance"] = haversine_km(city["lat"], city["lon"], e["lat"], e["lon"])
        for radius in RADII_KM:
            row = {k: city[k] for k in ("country", "locality", "lat", "lon")}
            row["radius_km"] = radius
            road_path = raw / f"{city['key']}_roads_{radius}km.json.gz"
            if road_path.exists():
                with gzip.open(road_path, "rt", encoding="utf-8") as handle:
                    stats = [e["tags"] for e in json.load(handle)["elements"]]
                row["road_km"] = float(stats[0]["len"]) / 1000
                row["main_road_km"] = float(stats[1]["main"]) / 1000
            if nodes_radius and radius <= nodes_radius:
                inside = [e for e in elements if e["distance"] <= radius]
                kinds = [crossing_type(e.get("tags", {})) for e in inside if e.get("tags", {}).get("highway")
                         == "crossing"]
                for kind in ("signalised", "marked", "unmarked", "untyped"):
                    row[f"n_{kind}"] = kinds.count(kind)
                row["n_crossing"] = len(kinds)
                row["n_traffic_signals"] = sum(e.get("tags", {}).get("highway") == "traffic_signals" for e in inside)
                row["typed_share"] = (1 - row["n_untyped"] / len(kinds)) if kinds else float("nan")
            rows.append(row)
    table = pd.DataFrame(rows)
    for column in ("road_km", "main_road_km", "n_marked", "n_signalised", "n_unmarked", "n_untyped", "n_crossing",
                   "n_traffic_signals", "typed_share"):
        if column not in table:
            table[column] = np.nan
    km = table.road_km.where(table.road_km > 0)
    table["facility_per_km"] = (table.n_marked + table.n_signalised) / km
    table["crossing_per_km"] = (table.n_crossing - table.n_unmarked) / km
    table["signals_per_km"] = table.n_traffic_signals / km
    table.to_csv(arguments.output_dir / "osm_city_measures.csv", index=False, float_format="%.5g")
    print(table.groupby("radius_km")[["road_km", "facility_per_km", "crossing_per_km"]].describe().T)


def bootstrap_spearman(table: pd.DataFrame, x: str, y: str, draws: int, seed: int) -> dict:
    """Spearman rho with a 95% percentile interval from resampling countries (cities of a country together)."""
    from scipy import stats
    rho, p = stats.spearmanr(table[x], table[y])
    groups = {c: g for c, g in table.groupby("country")}
    names = list(groups)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(draws):
        sample = pd.concat([groups[c] for c in rng.choice(names, len(names), replace=True)])
        if sample[x].nunique() > 1 and sample[y].nunique() > 1:
            values.append(stats.spearmanr(sample[x], sample[y])[0])
    low, high = np.percentile(values, [2.5, 97.5])
    return {"n_cities": len(table), "n_countries": len(names), "rho": float(rho), "ci95": [float(low), float(high)],
            "p": float(p)}


def within_country_spearman(table: pd.DataFrame, x: str, y: str) -> dict:
    """Pearson r of ranks within country centred on their mean (cities of countries with >= 2 cities)."""
    from scipy import stats
    t = table[table.groupby("country").country.transform("size") > 1].copy()
    for c in (x, y):
        t[c + "_r"] = t.groupby("country")[c].rank() - t.groupby("country")[c].transform(lambda v: (len(v) + 1) / 2)
    rho, p = stats.pearsonr(t[x + "_r"], t[y + "_r"])
    return {"n_cities": len(t), "n_countries": int(t.country.nunique()), "r": float(rho), "p": float(p)}


def validate(arguments: argparse.Namespace) -> None:
    """D2-D4: completeness, agreement of the OSM measure with the audited share with a facility, city models."""
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    from institutions import gemma_country_and_city
    osm = pd.read_csv(arguments.output_dir / "osm_city_measures.csv")
    income = {c["id"]: c["incomeLevel"]["value"] for c in json.loads(
        (arguments.output_dir / "raw" / "worldbank" / "wb_countries.json").read_text(encoding="utf-8"))[1]}
    iso = pd.read_csv(arguments.mapping, usecols=["country", "iso3"]).drop_duplicates("country")
    qwen = pd.read_csv(arguments.cities)
    _, gemma = gemma_country_and_city(Path("results/audit_windows.csv"), arguments.gemma_answers,
                                      arguments.qwen_answers)
    gemma = qwen.drop(columns=["windows", "no_facility", "needs_crossing"]).merge(
        gemma, on=["country", "locality"], how="inner")
    report = {"definitions": {
        "primary": "facility_per_km at 5 km: (marked + signalised) highway=crossing nodes per km of road",
        "agreement": "Spearman of the OSM measure with the audited share of windows WITH a facility",
        "interval": f"bootstrap over countries, {arguments.draws} draws, seed {arguments.seed}",
        "well_mapped": "World Bank high-income countries (pre-specified in the analysis plan)",
        "acceptance": "rho >= 0.4 with the 95% interval above 0 in the well-mapped subset"}}
    for audit, cities in (("qwen", qwen), ("gemma", gemma)):
        cities = cities[cities.windows >= arguments.min_windows].copy()
        cities["with_facility"] = 1 - cities.no_facility
        part = {}
        for radius in RADII_KM:
            t = cities.merge(osm[osm.radius_km == radius], on=["country", "locality"], how="inner")
            t = t.merge(iso, on="country", how="left")
            t["income"] = t.iso3.map(income)
            t = t.replace([np.inf, -np.inf], np.nan)
            for measure in ("facility_per_km", "crossing_per_km", "signals_per_km"):
                d = t.dropna(subset=[measure])
                if len(d) < 10:
                    continue
                entry = {"all": bootstrap_spearman(d, measure, "with_facility", arguments.draws, arguments.seed)}
                hi = d[d.income == "High income"]
                entry["high_income"] = bootstrap_spearman(hi, measure, "with_facility", arguments.draws,
                                                          arguments.seed)
                typed = d.dropna(subset=["typed_share"])
                good = typed[typed.typed_share >= typed.typed_share.median()]
                entry["typed_share_top_half"] = bootstrap_spearman(good, measure, "with_facility", arguments.draws,
                                                                   arguments.seed)
                entry["within_country"] = within_country_spearman(d, measure, "with_facility")
                entry["accepted"] = bool(entry["high_income"]["rho"] >= 0.4 and entry["high_income"]["ci95"][0] > 0)
                part[f"{measure}_{radius}km"] = entry
            if radius == 5:
                d = t.dropna(subset=["facility_per_km"]).copy()
                d["z_osm"] = np.log(d.facility_per_km + 0.01)
                d["z_osm"] = (d.z_osm - d.z_osm.mean()) / d.z_osm.std()
                models = {}
                for name, formula in (("osm_only", "unmarked ~ z_osm"), ("audit_only", "unmarked ~ no_facility"),
                                      ("osm_and_audit", "unmarked ~ z_osm + no_facility")):
                    f = smf.gee(formula, "country", d, family=sm.families.NegativeBinomial(alpha=1.0),
                                cov_struct=sm.cov_struct.Exchangeable(), exposure=d.hours).fit()
                    m = {"n_cities": len(d), "n_countries": int(d.country.nunique())}
                    if "z_osm" in f.params:
                        low, high = f.conf_int().loc["z_osm"]
                        m["osm_ratio_per_sd"] = float(np.exp(f.params["z_osm"]))
                        m["osm_ci95"] = [float(np.exp(low)), float(np.exp(high))]
                        m["osm_p"] = float(f.pvalues["z_osm"])
                    if "no_facility" in f.params:
                        m["audit_ratio_per_10_points"] = float(np.exp(0.1 * f.params["no_facility"]))
                        m["audit_p"] = float(f.pvalues["no_facility"])
                    models[name] = m
                hi = d[d.income == "High income"]
                f = smf.gee("unmarked ~ z_osm", "country", hi, family=sm.families.NegativeBinomial(alpha=1.0),
                            cov_struct=sm.cov_struct.Exchangeable(), exposure=hi.hours).fit()
                low, high = f.conf_int().loc["z_osm"]
                models["osm_only_high_income"] = {"n_cities": len(hi), "osm_ratio_per_sd": float(
                    np.exp(f.params["z_osm"])), "osm_ci95": [float(np.exp(low)), float(np.exp(high))],
                    "osm_p": float(f.pvalues["z_osm"])}
                part["city_models_5km"] = models
                part["completeness_5km"] = {
                    "typed_share_median_by_income": d.groupby("income").typed_share.median().to_dict(),
                    "facility_per_km_median_by_income": d.groupby("income").facility_per_km.median().to_dict(),
                    "cities_by_income": d.income.value_counts().to_dict(),
                    "cities_with_zero_facility_nodes": int((d.n_marked + d.n_signalised == 0).sum())}
        report[audit] = part
    (arguments.output_dir / "osm_validation.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("fetch", "measures", "validate"))
    parser.add_argument("--cities", type=Path, default=Path("docs/audit_by_city.csv"))
    parser.add_argument("--mapping", type=Path, default=Path("mapping.csv"))
    parser.add_argument("--min-windows", type=int, default=9)
    parser.add_argument("--output-dir", type=Path, default=Path("work/country_measures"))
    parser.add_argument("--pause", type=float, default=3.0, help="seconds between requests (at least 2)")
    parser.add_argument("--attempts", type=int, default=8)
    parser.add_argument("--nodes-km", type=int, default=10, help="radius of the node query (10 or 5)")
    parser.add_argument("--road-km", type=int, nargs="+", default=[5, 2, 10], help="road-length radii, in order")
    parser.add_argument("--draws", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gemma-answers", type=Path,
                        default=Path.home() / "crowd-jaywalking-results/audit/gemma/gemma4-31b")
    parser.add_argument("--qwen-answers", type=Path,
                        default=Path.home() / "crowd-jaywalking-results/audit/qwen/answers/qwen3.8-27b")
    arguments = parser.parse_args()
    arguments.pause = max(arguments.pause, 2.0)
    {"fetch": fetch, "measures": measures, "validate": validate}[arguments.step](arguments)


if __name__ == "__main__":
    main()
