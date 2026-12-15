"""Unmarked crossing, missing crossings and pedestrian deaths between countries.

Pedestrian deaths per 100,000 people = WHO's estimated road traffic death rate (GHO RS_198) times the share of road
deaths that were pedestrians (GHO RS_246, Global status report on road safety 2018), both for 2016, the last year
with the road-user split; docs/who_pedestrian_deaths.csv holds the values for the study countries (52 of 67 have
the split). Country models (OLS on log pedestrian deaths, with and without log GDP per capita and the urban share):
  - log unmarked crossings per hour ((count + 0.5) / hours)
  - the audited share of windows without a crossing facility
  - both together (does unmarked crossing carry the street's relation?)
and Spearman's rho. The share of road deaths that are pedestrians is related to the share of judged crossings that
were unmarked in the same way.

    uv run --with pandas --with statsmodels --with scipy python scripts/crowd/pedestrian_deaths.py \
        --summaries paper_data/stats/summary_*.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))

from audit_analysis import segments_table  # noqa: E402
from full_precision import keep, keep_sig, write_json  # noqa: E402


def fit(data: pd.DataFrame, outcome: str, terms: str) -> dict:
    model = smf.ols(f"{outcome} ~ {terms}", data).fit(cov_type="HC1")
    out = {"n": int(model.nobs), "r2": keep(model.rsquared, 3)}
    for term in model.params.index.drop("Intercept"):
        low, high = model.conf_int().loc[term]
        out[term] = {"coef": keep(model.params[term], 3), "ci95": [keep(low, 3), keep(high, 3)],
                     "p": keep_sig(model.pvalues[term], 3)}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--countries", type=Path, default=Path("docs/audit_by_country.csv"))
    parser.add_argument("--who", type=Path, default=Path("docs/who_pedestrian_deaths.csv"))
    parser.add_argument("--summaries", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("docs/pedestrian_deaths.json"))
    parser.add_argument("--full-precision-dir", type=Path,
                        help="also write the tables the manuscript reads, unrounded, into this "
                             "folder (the results root's full_precision/, not copied into docs/)")
    arguments = parser.parse_args()

    data = pd.read_csv(arguments.countries).merge(pd.read_csv(arguments.who), on="country")
    counts = segments_table(arguments.summaries).groupby("country")["compliant"].sum().rename("at_marking")
    data = data.merge(counts, left_on="country", right_index=True)
    data["log_ped_deaths"] = np.log(data.pedestrian_death_rate)
    data["log_unmarked_rate"] = np.log((data.unmarked + 0.5) / data.hours)
    data["unmarked_share"] = data.unmarked / (data.unmarked + data.at_marking)
    data["log_gdp"] = np.log(data.gdp_pc_ppp)
    data["no_facility_10"] = data.no_facility * 10  # per 10 percentage points
    controls = "log_gdp + urban_pct"
    report = {"countries": len(data), "source": "WHO GHO RS_198 x RS_246, 2016"}
    for name, x in (("unmarked_rate", "log_unmarked_rate"), ("no_facility", "no_facility")):
        rho, p = stats.spearmanr(data[x], data.pedestrian_death_rate)
        report[f"spearman_ped_deaths_vs_{name}"] = {"rho": keep(rho, 3), "p": keep_sig(p, 3)}
    rho, p = stats.spearmanr(data.unmarked_share, data.pedestrian_share_pct)
    report["spearman_ped_share_vs_unmarked_share"] = {"rho": keep(rho, 3), "p": keep_sig(p, 3)}
    report["models"] = {
        "unmarked": fit(data, "log_ped_deaths", "log_unmarked_rate"),
        "unmarked_controls": fit(data, "log_ped_deaths", f"log_unmarked_rate + {controls}"),
        "streets": fit(data, "log_ped_deaths", "no_facility_10"),
        "streets_controls": fit(data, "log_ped_deaths", f"no_facility_10 + {controls}"),
        "both_controls": fit(data, "log_ped_deaths", f"no_facility_10 + log_unmarked_rate + {controls}"),
        "share_controls": fit(data, "pedestrian_share_pct", f"unmarked_share + {controls}"),
    }
    arguments.output.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    write_json(arguments.full_precision_dir, arguments.output.name, report, indent=1)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
