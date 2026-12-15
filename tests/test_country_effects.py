"""Countries without information in a logit with country effects (scripts/crowd/country_effects.py)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "crowd"))

pd = pytest.importorskip("pandas")
np = pytest.importorskip("numpy")
pytest.importorskip("statsmodels")

from country_effects import constant_countries, fe_sample, left_out_text  # noqa: E402


def table(seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for c in range(8):
        for _ in range(12):
            x = rng.normal()
            judged = int(rng.integers(5, 40))
            p = 1 / (1 + np.exp(-(-1 + 0.4 * c / 8 + 0.7 * x)))
            rows.append({"country": f"C{c}", "xo": x, "judged": judged, "unmarked": int(rng.binomial(judged, p))})
    for _ in range(5):  # a country with no unmarked crossing, and one with none at a marking
        rows.append({"country": "Zero", "xo": rng.normal(), "judged": 20, "unmarked": 0})
        rows.append({"country": "One", "xo": rng.normal(), "judged": 7, "unmarked": 7})
    d = pd.DataFrame(rows)
    return d.assign(u=d.unmarked / d.judged)


def test_constant_countries_and_text():
    d = table()
    assert constant_countries(d) == ["One", "Zero"]
    kept, left = fe_sample(d)
    assert set(kept.country) == {f"C{c}" for c in range(8)} and len(kept) == 96
    assert left_out_text(left) == ("One (5 localities, 35 judged, 35 unmarked); "
                                   "Zero (5 localities, 100 judged, 0 unmarked)")
    assert fe_sample(kept)[1] == [] and left_out_text([]) == ""


def test_slope_unchanged_to_eight_digits():
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    d = table(1)
    kept, _ = fe_sample(d)

    def slope(t):
        f = smf.glm("u ~ xo + C(country)", data=t, family=sm.families.Binomial(), var_weights=t.judged)
        return float(f.fit(scale="X2", maxiter=200, tol=1e-12).params["xo"])

    assert slope(d) == pytest.approx(slope(kept), rel=1e-8)
