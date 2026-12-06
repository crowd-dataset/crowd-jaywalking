"""Streets or culture: how much of the difference between countries the street audit explains, and whether the law
adds.

Part 1, variance split. Outcome: log unmarked crossings per hour ((unmarked + 0.5) / hours, so Taiwan's zero stays
in). Shapley (LMG) decomposition of the R^2 of an OLS model over five predictors: the audited share of windows without
a crossing facility (streets), log GDP per capita (income), urban share, road deaths per 100,000 and the share
who say most people can be trusted (trust, World Values Survey; a common proxy for rule following). Each predictor's
share is its average gain in R^2 over all orders of entry. The same split is made with the negative binomial model
(exposure hours) as the reduction of its overdispersion alpha (between-country variation beyond chance).
Countries far above or below what their streets predict (negative binomial on the audit alone) are listed.

Part 2, law. For the countries with a rule set in the Global Jaywalking Laws compilation
(configs/jaywalking_rules.json):
  illegal      legal_status ILLEGAL (a statutory offence) against REGULATED or NOT ILLEGAL
  enforced     the compilation's enforcement rating Strict or Moderate against Lenient or none
Each is added to the negative binomial model of the rate (audit + country controls) and to a binomial model of the
share of judged crossings that were unmarked; reported as rate (odds) ratios with 95% intervals.

    uv run --with pandas --with statsmodels python scripts/crowd/streets_or_culture.py \
        --countries docs/audit_by_country.csv --trust docs/trust_by_country.csv \
        --rules configs/jaywalking_rules.json --mapping mapping.csv --summaries paper_data/stats/summary_*.json \\
        --output docs/streets_or_culture.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

sys.path.insert(0, str(Path(__file__).resolve().parent))

from audit_analysis import segments_table  # noqa: E402

PREDICTORS = {"streets": "no_facility", "income": "log_gdp", "urbanisation": "urban_pct",
              "road_deaths": "traffic_mortality", "trust": "trust_pct"}
CONTROLS = "log_gdp + urban_pct + traffic_mortality"


def r2(data: pd.DataFrame, columns: list[str]) -> float:
    if not columns:
        return 0.0
    return smf.ols("log_rate ~ " + " + ".join(columns), data).fit().rsquared


def nb_alpha(data: pd.DataFrame, columns: list[str]) -> float:
    formula = "unmarked ~ " + (" + ".join(columns) if columns else "1")
    fit = smf.negativebinomial(formula, data, exposure=data.hours).fit(disp=0, maxiter=2000)
    return float(fit.params["alpha"])


def shapley(data: pd.DataFrame, value) -> dict:
    """{name: share of the value}: each predictor's average gain over all orders of entry."""
    names = list(PREDICTORS)
    gain = dict.fromkeys(names, 0.0)
    orders = list(itertools.permutations(names))
    cache = {}

    def v(subset):
        key = frozenset(subset)
        if key not in cache:
            cache[key] = value(data, [PREDICTORS[n] for n in sorted(key)])
        return cache[key]

    for order in orders:
        for k, name in enumerate(order):
            gain[name] += (v(order[:k + 1]) - v(order[:k])) / len(orders)
    return gain


def ratio(fit, term: str, scale: float = 1.0) -> dict:
    low, high = fit.conf_int().loc[term]
    return {"ratio": round(math.exp(fit.params[term] * scale), 3),
            "ci95": [round(math.exp(low * scale), 3), round(math.exp(high * scale), 3)],
            "p": float(f"{fit.pvalues[term]:.4g}")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--countries", type=Path, default=Path("docs/audit_by_country.csv"))
    parser.add_argument("--trust", type=Path, default=Path("docs/trust_by_country.csv"))
    parser.add_argument("--rules", type=Path, default=Path("configs/jaywalking_rules.json"))
    parser.add_argument("--mapping", type=Path, default=Path("mapping.csv"))
    parser.add_argument("--summaries", nargs="+", type=Path, required=True, help="paper_data/stats/summary_*.json")
    parser.add_argument("--output", type=Path, default=Path("docs/streets_or_culture.json"))
    parser.add_argument("--residuals", type=Path, default=Path("docs/streets_or_culture_countries.csv"))
    arguments = parser.parse_args()

    data = pd.read_csv(arguments.countries)
    data = data.merge(pd.read_csv(arguments.trust)[["country", "trust_pct"]], on="country", how="left")
    iso = pd.read_csv(arguments.mapping, usecols=["country", "iso3"]).drop_duplicates("country")
    data = data.merge(iso, on="country", how="left")
    rules = json.loads(arguments.rules.read_text(encoding="utf-8"))["countries"]
    data["rule_set"] = data.iso3.map(lambda c: c in rules)
    data["illegal"] = data.iso3.map(lambda c: float(rules[c]["legal_status"] == "ILLEGAL") if c in rules else np.nan)
    data["enforced"] = data.iso3.map(
        lambda c: float(rules[c]["enforcement"] in ("Strict", "Moderate")) if c in rules else np.nan)
    counts = segments_table(arguments.summaries).groupby("country")[["jaywalking", "compliant"]].sum()
    data = data.merge(counts.rename(columns={"compliant": "at_marking"})["at_marking"], left_on="country",
                      right_index=True, how="left")
    data["log_gdp"] = np.log(data.gdp_pc_ppp)
    data["log_rate"] = np.log((data.unmarked + 0.5) / data.hours)
    report = {}

    # Part 1
    full = data.dropna(subset=list(PREDICTORS.values()))
    total = r2(full, list(PREDICTORS.values()))
    gains = shapley(full, r2)
    alone = {n: round(r2(full, [c]), 3) for n, c in PREDICTORS.items()}
    null_alpha = nb_alpha(full, [])
    alpha_gain = shapley(full, lambda d, cols: null_alpha - nb_alpha(d, cols))
    report["variance_split"] = {
        "countries": len(full), "dropped": sorted(set(data.country) - set(full.country)),
        "ols_r2_all_five": round(total, 3),
        "ols_r2_alone": alone,
        "ols_shapley_share_of_variance": {n: round(g, 3) for n, g in gains.items()},
        "ols_shapley_share_of_explained": {n: round(g / total, 3) for n, g in gains.items()},
        "nb_alpha_null": round(null_alpha, 3),
        "nb_alpha_all_five": round(nb_alpha(full, list(PREDICTORS.values())), 3),
        "nb_shapley_share_of_alpha": {n: round(g / null_alpha, 3) for n, g in alpha_gain.items()},
    }
    # trust after streets: does it explain what the audit leaves?
    fit = smf.negativebinomial(f"unmarked ~ no_facility + {CONTROLS} + trust_pct", full,
                               exposure=full.hours).fit(disp=0, maxiter=2000)
    report["trust_after_streets"] = {"per_10_points_trust": ratio(fit, "trust_pct", 10),
                                     "streets_per_10_points": ratio(fit, "no_facility", 0.1)}

    streets = smf.negativebinomial("unmarked ~ no_facility", data, exposure=data.hours).fit(disp=0, maxiter=2000)
    data["expected"] = streets.predict(data, exposure=data.hours)
    data["observed_over_expected"] = (data.unmarked / data.expected).round(3)
    table = data[["country", "hours", "unmarked", "rate", "no_facility", "expected", "observed_over_expected",
                  "trust_pct", "illegal", "enforced"]].sort_values("observed_over_expected")
    table.to_csv(arguments.residuals, index=False, float_format="%.4g")
    report["below_streets"] = table.head(8)[["country", "observed_over_expected"]].values.tolist()
    report["above_streets"] = table.tail(8)[["country", "observed_over_expected"]].values.tolist()[::-1]
    report["residual_vs_trust_spearman"] = round(
        float(table.dropna(subset=["trust_pct"])[["observed_over_expected", "trust_pct"]].corr("spearman").iloc[0, 1]),
        3)

    # Part 2
    law = data[data.rule_set].dropna(subset=["log_gdp", "urban_pct", "traffic_mortality"]).copy()
    law["share"] = law.unmarked / (law.unmarked + law.at_marking)
    part = {"countries": len(law), "n_illegal": int(law.illegal.sum()), "n_enforced": int(law.enforced.sum()),
            "facility_share_illegal_vs_not": [round(law[law.illegal == 1].no_facility.mean(), 3),
                                              round(law[law.illegal == 0].no_facility.mean(), 3)]}
    for term in ("illegal", "enforced"):
        entry = {}
        for name, formula in (("raw", f"unmarked ~ {term}"),
                              ("with_streets", f"unmarked ~ no_facility + {term}"),
                              ("with_streets_and_controls", f"unmarked ~ no_facility + {CONTROLS} + {term}")):
            fit = smf.negativebinomial(formula, law, exposure=law.hours).fit(disp=0, maxiter=2000)
            entry[f"rate_{name}"] = ratio(fit, term)
        # quasi-binomial: share with the crossings as weights, Pearson scale for the overdispersion between countries
        fit = smf.glm(f"share ~ no_facility + {CONTROLS} + {term}", law, family=sm.families.Binomial(),
                      var_weights=law.unmarked + law.at_marking).fit(scale="X2")
        entry["share_with_streets_and_controls"] = ratio(fit, term)
        part[term] = entry
    fit = smf.negativebinomial(f"unmarked ~ no_facility + {CONTROLS} + illegal + enforced", law,
                               exposure=law.hours).fit(disp=0, maxiter=2000)
    part["both_with_streets_and_controls"] = {"illegal": ratio(fit, "illegal"), "enforced": ratio(fit, "enforced"),
                                              "streets_per_10_points": ratio(fit, "no_facility", 0.1)}
    report["law"] = part

    arguments.output.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
