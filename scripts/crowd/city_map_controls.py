"""The within-country map result with controls for urbanity and mapping completeness, a main-road measure and large
localities only.

Added after review (planned before its results were seen). Same data, outcome and estimator as the within-country map
slope (osm_provision_models.py): per locality the unmarked share u of judged crossings, x = log((marked + signalised
crossing nodes + 0.5) / km of road) in the 5 km circle, quasi-binomial (weights U + M, Pearson scale), country fixed
effects, errors clustered by country, countries with at least two localities. Odds ratio per within-country SD of x
(of the localities analysed in the primary specification). Specifications:

  primary                 x alone
  log population          + log population of the locality (column population_locality of mapping.csv, matched by
                          name and alternative names as in osm_provision_models.mapping_population)
  road density            + log road km per km^2 of the circle (an urbanity proxy from the same OpenStreetMap
                          request: all road classes, each way with its whole length)
  main-road share         + share of the road length on trunk to tertiary roads
  typed share             + share of crossing nodes with a crossing type (a mapping-completeness proxy)
  all controls            all four together
  main-road denominator   x with main-road km as denominator (log((nodes + 0.5) / main-road km)); the nodes are not
                          limited to main roads (the stored counts do not say on which road a node lies)
  large localities        x alone and with all controls among localities with population >= 500,000 and >= 1,000,000

Missing values of a control drop the locality from that specification only; every row reports its n. The road
density, main-road share and typed share come from work/map/D_osm_locality_measures.csv (the same request as x);
no new data are fetched. Association only.

    uv run --no-project -p 3.12 --with 'pandas>=3' --with statsmodels --with scipy \
        python scripts/crowd/city_map_controls.py --localities <J_localities_primary_qwen.csv> --output-dir DIR
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from country_effects import fe_sample, left_out_text  # noqa: E402
from osm_provision_models import (Z95, keep_multi, locality_table, mapping_population, qb,  # noqa: E402
                                  with_x, within_sd)

CIRCLE_KM2 = math.pi * 5 ** 2
CONTROLS = {"log population": "log_population", "road density": "log_road_density",
            "main-road share": "main_share", "typed share": "typed_share"}
THRESHOLDS = (500_000, 1_000_000)


def prepare(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["log_road_density"] = np.log(d.road_km / CIRCLE_KM2)
    d["main_share"] = d.main_road_km / d.road_km
    d["x_main"] = np.log((d["count"] + 0.5) / d.main_road_km.where(d.main_road_km > 0))
    d["population"] = np.exp(d.log_population)
    return d


def fit(d: pd.DataFrame, term: str, controls: list[str], sd: float, spec: str) -> dict:
    d = keep_multi(d.dropna(subset=[term, *controls]))
    analysed = len(d)
    d, left = fe_sample(d)
    formula = f"u ~ {term}" + "".join(f" + {c}" for c in controls) + " + C(country)"
    f = qb(d, formula, "judged", "country")
    b, se = float(f.params[term]) * sd, float(f.bse[term]) * sd
    return {"key": spec, "specification": spec, "term": term, "controls": " + ".join(controls), "n": analysed,
            "n_fitted": len(d), "countries": int(d.country.nunique()), "left_out": left_out_text(left),
            "odds_ratio_per_sd": math.exp(b), "low": math.exp(b - Z95 * se), "high": math.exp(b + Z95 * se),
            "p": float(f.pvalues[term]), "sd": sd}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--osm", type=Path, required=True)
    p.add_argument("--localities", type=Path, required=True)
    p.add_argument("--mapping", type=Path, default=Path("mapping.csv"))
    p.add_argument("--output-dir", type=Path, required=True)
    a = p.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=True)

    d = prepare(keep_multi(with_x(locality_table(pd.read_csv(a.osm), a.localities, mapping_population(a.mapping),
                                                 5))))
    sd = within_sd(d, "xo")
    sd_main = within_sd(d.dropna(subset=["x_main"]), "x_main")
    allc = list(CONTROLS.values())
    rows = [fit(d, "xo", [], sd, "primary")]
    rows += [fit(d, "xo", [c], sd, name) for name, c in CONTROLS.items()]
    rows.append(fit(d, "xo", allc, sd, "all controls"))
    rows.append(fit(d, "x_main", [], sd_main, "main-road denominator"))
    rows.append(fit(d, "x_main", allc, sd_main, "main-road denominator, all controls"))
    for t in THRESHOLDS:
        big = d[d.population >= t]
        rows.append(fit(big, "xo", [], sd, f"population >= {t:,}"))
        rows.append(fit(big, "xo", [c for c in allc if c != "log_population"], sd,
                        f"population >= {t:,}, all controls"))
    out = pd.DataFrame(rows)
    out.to_csv(a.output_dir / "city_map_controls.csv", index=False)
    info = {"planned": "added after review, before its results were seen", "localities": len(d),
            "localities_with_population": int(d.log_population.notna().sum()),
            "population_source": "population_locality in mapping.csv (CROWD mapping)",
            "within_sd_x": sd, "within_sd_x_main": sd_main,
            "correlation_x_log_road_density": float(d[["xo", "log_road_density"]].corr().iloc[0, 1]),
            "correlation_x_log_population": float(d[["xo", "log_population"]].corr().iloc[0, 1])}
    (a.output_dir / "city_map_controls.json").write_text(json.dumps(info, indent=1))
    for _, r in out.iterrows():
        print(f"{r.specification}: OR {r.odds_ratio_per_sd:.2f} ({r.low:.2f}-{r.high:.2f}) P {r.p:.3g}, "
              f"n {r.n}, {r.countries} countries")
    print(json.dumps(info))


if __name__ == "__main__":
    main()
