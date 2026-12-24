"""Can unmarked crossing be linked to pedestrian crashes at city level? Feasibility count only (no crash data read).

Lists the cities of the city table (>= 9 audit windows and >= 10 judged crossings, as the city models use) that lie
in places with open, geocoded pedestrian-crash records, and measures how much real within-country variation the
three exposures carry in those cities: the share of judged crossings without a marking (u), the audit's share of
windows without a crossing facility (s), and the OpenStreetMap crossing density in the 5 km circle. Reliability of a
measure = 1 - (mean binomial sampling variance) / (within-country variance), over countries with two or more cities.

    uv run --with pandas python scripts/crowd/crash_link_feasibility.py --output-dir DIR
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

# Cities with an open crash source found on 2026-12-21. status: "fields seen" = the portal or its data dictionary
# shows point coordinates and a pedestrian field; "portal seen" = the open geocoded dataset exists, the pedestrian
# field or the coordinates were not confirmed; "known" = a well-known open source not opened on that day.
SOURCES = {
    "United States": ("New York, Chicago, Los Angeles", "city open data portals (Socrata collision datasets)",
                      "public domain or open", "known"),
    "United Kingdom": ("London", "STATS19 road safety data, data.gov.uk", "Open Government Licence", "known"),
    "France": ("Paris", "BAAC injury-accident files, data.gouv.fr", "Licence Ouverte", "known"),
    "Germany": ("Berlin, München", "Unfallatlas open data, unfallatlas.statistikportal.de (coordinates, IstFuss)",
                "Datenlizenz Deutschland Namensnennung 2.0 (seen on a mirror)", "fields seen"),
    "Netherlands": ("Amsterdam, Den Haag, Eindhoven, Rotterdam", "BRON, Rijkswaterstaat (data.overheid.nl)",
                    "public domain", "portal seen"),
    "Switzerland": ("Basel, Bern, Geneva, Zürich", "Road traffic accidents with injury, FEDRO (opendata.swiss)",
                    "opendata.swiss BY", "portal seen"),
    "Australia": ("Brisbane, Melbourne, Perth, Sydney",
                  "Victoria road crash data; Queensland road crash locations; Main Roads WA crash information; "
                  "NSW crash data", "CC BY 4.0 (Victoria, WA); CC BY (QLD, NSW)",
                  "fields seen (Victoria, Queensland); portal seen (WA, NSW)"),
    "New Zealand": ("Auckland, Christchurch, Queenstown, Wellington", "Crash Analysis System open data, NZTA",
                    "CC BY 4.0", "portal seen"),
    "Taiwan": ("Kaohsiung, Taichung, Tainan, Taipei", "A1/A2 casualty crash records, data.gov.tw",
               "Open Government Data License", "portal seen"),
    "Japan": ("Tokyo", "National Police Agency traffic accident open data (coordinates)", "open (terms not read)",
              "portal seen"),
    "Canada": ("Toronto, Montreal", "Toronto Police KSI collisions; Montreal collisions routieres",
               "open (terms not read)", "portal seen (Toronto KSI only, serious and fatal)"),
    "Spain": ("Madrid, Barcelona", "Madrid traffic accidents; Barcelona Guardia Urbana accidents",
              "open (terms not read)", "portal seen"),
    "Norway": ("Oslo, Bergen", "Trafikkulykker, Statens vegvesen (Geonorge)", "NLOD (not confirmed)",
               "portal seen"),
}


def candidates(cities: pd.DataFrame, osm: pd.DataFrame) -> pd.DataFrame:
    keep = cities[(cities.windows >= 9) & (cities.judged >= 10)]
    rows = [r for r in keep.itertuples() if r.country in SOURCES
            and r.locality in [x.strip() for x in SOURCES[r.country][0].split(",")]]
    t = pd.DataFrame(rows)
    return t.merge(osm[osm.radius_km == 5][["country", "locality", "crossing_per_km", "road_km"]], how="left")


def reliability(t: pd.DataFrame) -> dict:
    multi = t.groupby("country").filter(lambda g: len(g) >= 2)
    df = len(multi) - multi.country.nunique()
    out = {"cities_in_countries_with_two_or_more": len(multi),
           "countries_with_two_or_more": int(multi.country.nunique()), "within_country_df": int(df)}
    for v, n in (("u", "judged"), ("s", "windows")):
        within = float(((multi[v] - multi.groupby("country")[v].transform("mean")) ** 2).sum() / df)
        sampling = float((multi[v] * (1 - multi[v]) / multi[n]).mean())
        out[v] = {"range": [float(t[v].min()), float(t[v].max())], "within_country_variance": within,
                  "mean_sampling_variance": sampling, "reliability": max(0.0, 1 - sampling / within)}
    x = np.log(multi.crossing_per_km)
    centred = x - x.groupby(multi.country).transform("mean")
    out["log_osm_crossing_per_km_within_sd"] = float(np.sqrt((centred ** 2).sum() / df))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cities", required=True,
                        help="per-locality table of the analysis run; {audit} is replaced by the audit model")
    parser.add_argument("--osm", default="work/map/D_osm_locality_measures.csv")
    parser.add_argument("--output-dir", type=Path, required=True)
    a = parser.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    osm = pd.read_csv(a.osm)
    summary = {"sources": {k: dict(zip(("cities", "source", "licence", "status"), v)) for k, v in SOURCES.items()}}
    for audit in ("qwen", "gemma"):
        t = candidates(pd.read_csv(a.cities.format(audit=audit)), osm)
        t[["country", "locality", "windows", "judged", "u", "s", "crossing_per_km", "road_km"]].to_csv(
            a.output_dir / f"crash_link_candidates_{audit}.csv", index=False)
        r = reliability(t)
        r.update({"cities": len(t), "countries": int(t.country.nunique()),
                  "cities_per_country": t.groupby("country").size().to_dict()})
        summary[audit] = r
        print(f"{audit}: candidate cities {len(t)} in {t.country.nunique()} countries; "
              f"{r['cities_in_countries_with_two_or_more']} in {r['countries_with_two_or_more']} countries with two "
              f"or more (within-country df {r['within_country_df']}); reliability of u {r['u']['reliability']:.2f}, "
              f"of s {r['s']['reliability']:.2f}; within-country SD of log OSM crossings per km "
              f"{r['log_osm_crossing_per_km_within_sd']:.3f}")
    (a.output_dir / "crash_link_feasibility.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
