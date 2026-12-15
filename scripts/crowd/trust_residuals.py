"""Which countries lie above and below the lines of the infrastructure and trust figure.

Reads the same tables as plot_infrastructure_trust.py and prepares them the same way (countries with a trust value;
share of scenes without crossing infrastructure; unmarked crossings per hour). For each figure (all countries, and
without --exclude) it gives, per country: the residual from the straight line of its trust half (what the figure
draws: rate minus the line), and the Pearson and response residuals of the negative-binomial model with
infrastructure, trust and their interaction (exposure hours). It prints the three countries furthest above and below
on each measure and writes everything to --output (json).

    uv run --with pandas --with statsmodels python scripts/crowd/trust_residuals.py \
        docs/infrastructure_by_country.csv docs/trust_by_country.csv --exclude Gambia Syria Bangladesh \
        --output residuals.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf


def prepare(table: Path, trust: Path) -> pd.DataFrame:
    data = pd.read_csv(table)
    data["trust"] = data.country.map(pd.read_csv(trust).set_index("country").trust_pct)
    data["unmarked"] = data.crossings_without_zebra_or_light
    data["share"] = 100 * data.scenes_without_infrastructure / data.scenes_judged
    data["rate"] = data.unmarked / data.hours
    return data[data.trust.notna()].reset_index(drop=True)


def residuals(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    cut = d.trust.median()
    d["half"] = np.where(d.trust < cut, "lower", "higher")
    for half, g in d.groupby("half"):
        slope, intercept = np.polyfit(g.share, g.rate, 1)
        d.loc[g.index, "line_residual"] = g.rate - (slope * g.share + intercept)
    d = d.assign(share_c=d.share - d.share.mean(), trust_c=d.trust - d.trust.mean())
    fit = smf.negativebinomial("unmarked ~ share_c * trust_c", d, exposure=d.hours).fit(disp=0, maxiter=500)
    mu = fit.predict(d, exposure=d.hours)
    alpha = fit.params["alpha"]
    d["nb_pearson"] = (d.unmarked - mu) / np.sqrt(mu + alpha * mu ** 2)
    d["nb_response_per_hour"] = (d.unmarked - mu) / d.hours
    return d


def ends(d: pd.DataFrame, column: str, k: int = 3) -> dict:
    s = d.sort_values(column)
    return {"above": [[c, round(float(v), 3)] for c, v in zip(s.country[::-1][:k], s[column][::-1][:k])],
            "below": [[c, round(float(v), 3)] for c, v in zip(s.country[:k], s[column][:k])]}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("table", type=Path)
    p.add_argument("trust", type=Path)
    p.add_argument("--exclude", nargs="*", default=[])
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    data = prepare(a.table, a.trust)
    out = {}
    for name, d in (("all", data), ("without_excluded", data[~data.country.isin(a.exclude)].reset_index(drop=True))):
        r = residuals(d)
        measures = ("line_residual", "nb_pearson", "nb_response_per_hour")
        out[name] = {"n": len(r), "ends": {c: ends(r, c) for c in measures},
                     "countries": r[["country", "half", "share", "rate", "hours", "unmarked", "line_residual",
                                     "nb_pearson", "nb_response_per_hour"]].round(4).to_dict("records")}
        for c, e in out[name]["ends"].items():
            print(name, c, "above:", ", ".join(x for x, _ in e["above"]), "| below:",
                  ", ".join(x for x, _ in e["below"]))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
