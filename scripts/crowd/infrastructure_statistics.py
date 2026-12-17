"""The statistics behind the infrastructure and trust figures, unrounded, as one file (infrastructure_statistics.json).

  with_without   Pearson and Spearman correlations between the unmarked crossings of a country and its scenes without
                 and with crossing infrastructure: all countries, without --exclude, the first sixteen countries, and
                 those without Bangladesh
  trust          the negative-binomial tests and the slopes per trust half of plot_infrastructure_trust.py, with the
                 countries that have a trust value, the median and how many values are from 2020 or later

    uv run --with plotly --with pandas --with statsmodels --with matplotlib python \\
        scripts/crowd/infrastructure_statistics.py docs/infrastructure_by_country.csv docs/trust_by_country.csv \\
        --exclude Gambia Syria Bangladesh --planned run_counts/planned_by_country.csv --output OUT.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.crowd.plot_infrastructure_trust import negative_binomial  # noqa: E402


def prepare(table: Path, trust: Path) -> pd.DataFrame:
    d = pd.read_csv(table)
    known = pd.read_csv(trust).set_index("country")
    d["trust"] = d.country.map(known.trust_pct)
    d["trust_year"] = d.country.map(known.year)
    d["unmarked"] = d.crossings_without_zebra_or_light
    d["without"] = d.scenes_without_infrastructure
    d["with_"] = d.scenes_judged - d.scenes_without_infrastructure
    d["share"] = 100 * d.without / d.scenes_judged
    d["rate"] = d.unmarked / d.hours
    return d


def correlations(d: pd.DataFrame) -> dict:
    out: dict = {"countries": len(d)}
    for name, column in (("without_infrastructure", "without"), ("with_infrastructure", "with_")):
        r, p = stats.pearsonr(d.unmarked, d[column])
        rho, p_rho = stats.spearmanr(d.unmarked, d[column])
        out[name] = {"pearson": float(r), "p_pearson": float(p), "spearman": float(rho), "p_spearman": float(p_rho)}
    return out


def trust_test(data: pd.DataFrame) -> dict:
    d = data[data.trust.notna()].reset_index(drop=True)
    cut = d.trust.median()
    out = {"countries": len(d), "median": float(cut), "from_2020": int((d.trust_year >= 2020).sum()),
           "negative_binomial": {k: float(v) for k, v in negative_binomial(d).items()}}
    for name, g in (("lower", d[d.trust < cut]), ("higher", d[d.trust >= cut])):
        out[f"slope_per_10_points_{name}"] = float(10 * np.polyfit(g.share, g.rate, 1)[0])
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("table", type=Path)
    p.add_argument("trust", type=Path)
    p.add_argument("--exclude", nargs="*", default=[])
    p.add_argument("--planned", type=Path, required=True, help="planned_by_country.csv of run_counts.py")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    d = prepare(a.table, a.trust)
    planned = pd.read_csv(a.planned)
    first = set(planned[planned.group == "first_sixteen"].country)
    sets = {"all": d, "without_excluded": d[~d.country.isin(a.exclude)], "first_sixteen": d[d.country.isin(first)],
            "first_sixteen_without_bangladesh": d[d.country.isin(first - {"Bangladesh"})]}
    report = {"excluded": a.exclude, "with_without": {k: correlations(v) for k, v in sets.items()},
              "trust": {k: trust_test(sets[k]) for k in ("all", "without_excluded")}}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
