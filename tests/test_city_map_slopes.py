"""The rule of scripts/crowd/city_map_slopes.py for countries whose localities have a constant unmarked share."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("statsmodels")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "crowd"))

from city_map_slopes import fast_slope, informative  # noqa: E402
from osm_provision_models import qb  # noqa: E402


def toy(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for c, base in (("A", -1.0), ("B", 0.0), ("C", -2.0)):
        for _ in range(12):
            xo = rng.normal()
            judged = int(rng.integers(20, 80))
            p = 1 / (1 + np.exp(-(base - 0.4 * xo)))
            rows.append({"country": c, "xo": xo, "judged": judged, "unmarked": int(rng.binomial(judged, p))})
    d = pd.DataFrame(rows)
    return d.assign(u=d.unmarked / d.judged)


def test_country_without_unmarked_crossings_is_left_out_and_listed():
    d = toy()
    z = pd.DataFrame({"country": "Z", "xo": [0.3, -0.5, 1.2], "judged": [10, 40, 5], "unmarked": 0})
    both = pd.concat([d, z.assign(u=0.0)], ignore_index=True)
    kept, left_out = informative(both)
    assert left_out == [{"country": "Z", "localities": 3, "judged": 55, "unmarked": 0}]
    assert set(kept.country) == {"A", "B", "C"} and len(kept) == len(d)
    slope = qb(d, "u ~ xo + C(country)", "judged", "country").params["xo"]
    assert qb(kept, "u ~ xo + C(country)", "judged", "country").params["xo"] == pytest.approx(slope, abs=1e-12)
    assert fast_slope(kept.assign(cid=kept.country)) == pytest.approx(slope, abs=1e-8)
    # with the country in the fit the slope is the same up to the fit's convergence: it carries no information
    assert qb(both, "u ~ xo + C(country)", "judged", "country").params["xo"] == pytest.approx(slope, abs=1e-4)


def test_country_with_only_unmarked_crossings_is_left_out():
    d = toy(1)
    all_unmarked = pd.DataFrame({"country": "W", "xo": [0.1, 0.2], "judged": [7, 9], "unmarked": [7, 9], "u": 1.0})
    kept, left_out = informative(pd.concat([d, all_unmarked], ignore_index=True))
    assert [r["country"] for r in left_out] == ["W"] and "W" not in set(kept.country)
    assert informative(d)[1] == []
