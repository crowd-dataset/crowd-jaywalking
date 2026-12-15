"""Countries that carry no information in a maximum-likelihood logit with country effects.

In a logit (or quasi-binomial) model of the unmarked share u with one effect per country, a country whose localities
all have u = 0 (no unmarked crossing) or all u = 1 (none at a marking) is predicted perfectly by its own effect: the
effect has no finite estimate and the country adds nothing to the other coefficients. Such a country is left out of
each such fit, so that n, the number of clusters and averages over the fitted localities refer to the localities that
contribute; the output names the countries left out. The rule is applied per fit, on the rows that fit uses. It is
not for linear fits (there the country's localities do carry information) nor for models with priors on the country
effects.
"""

from __future__ import annotations

from typing import Any


def constant_countries(d: Any, outcome: str = "u", country: str = "country") -> list[str]:
    """Countries whose rows all have outcome 0 or all outcome 1."""
    g = d.groupby(country)[outcome]
    lo, hi = g.max(), g.min()
    return sorted(set(lo[lo <= 0].index) | set(hi[hi >= 1].index))


def fe_sample(d: Any, outcome: str = "u", country: str = "country") -> tuple[Any, list[dict]]:
    """(the rows of the countries that carry information, [{country, localities, judged, unmarked}] left out)."""
    gone = constant_countries(d, outcome, country)
    left = []
    for c in gone:
        g = d[d[country] == c]
        item = {"country": str(c), "localities": int(len(g))}
        if "judged" in g:
            item["judged"] = int(round(float(g["judged"].sum())))
        if "unmarked" in g:
            item["unmarked"] = int(round(float(g["unmarked"].sum())))
        left.append(item)
    return d[~d[country].isin(gone)], left


def left_out_text(left: list[dict]) -> str:
    """'Taiwan (6 localities, 313 judged, 0 unmarked)'; empty when none."""
    parts = []
    for r in left:
        extra = "".join(f", {r[k]} {k}" for k in ("judged", "unmarked") if k in r)
        parts.append(f"{r['country']} ({r['localities']} localities{extra})")
    return "; ".join(parts)


def ends(d: Any, outcome: str = "u", country: str = "country") -> tuple[list[str], list[str]]:
    """(countries with no unmarked crossing: all u = 0, countries with none at a marking: all u = 1)."""
    g = d.groupby(country)[outcome]
    hi, lo = g.max(), g.min()
    return sorted(hi[hi <= 0].index), sorted(lo[lo >= 1].index)


def lower_median_name(levels: Any, low: list[str], high: list[str]) -> str:
    """The country at the lower median of all country effects: the fitted ones (a pandas Series by country), the
    countries without unmarked crossings ranked lowest and those without crossings at a marking highest."""
    order = list(low) + list(levels.sort_values().index) + list(high)
    return str(order[(len(order) - 1) // 2])


def median_value(values: Any, n_low: int, n_high: int) -> float:
    """Median of the fitted effects together with n_low effects of minus infinity and n_high of plus infinity."""
    import numpy as np
    v = np.concatenate([np.full(n_low, -np.inf), np.asarray(values, dtype=float), np.full(n_high, np.inf)])
    return float(np.median(v))
