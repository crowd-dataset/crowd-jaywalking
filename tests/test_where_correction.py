"""Tests for the exploratory correction of the country results for crossings not on a road
(scripts/crowd/where_correction.py), on a made-up country table."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "crowd"))

pytest.importorskip("statsmodels")
wc = pytest.importorskip("where_correction")


def table(n=30, seed=3):
    rng = np.random.Generator(np.random.PCG64(seed))
    windows = np.full(n, 100)
    none = rng.integers(5, 95, n)
    s = none / windows
    marked = rng.integers(50, 500, n)
    unmarked = np.round(marked * s / (1 - s) * 0.1 + rng.integers(0, 20, n)).astype(float)
    psi = ((marked + 0.5) / (unmarked + 0.5)) / ((windows - none + 0.5) / (none + 0.5))
    t = pd.DataFrame({"country": [f"C{i}" for i in range(n)], "windows": windows, "none": none, "marked": marked,
                      "unmarked": unmarked, "judged": unmarked + marked, "psi": psi, "log_psi_var": 0.05,
                      "log_gdp": rng.normal(10, 1, n), "urban_pct": rng.uniform(40, 90, n),
                      "traffic_mortality": rng.uniform(3, 30, n), "continent": "X"})
    t["u"] = t.unmarked / t.judged
    t["x"] = wc.logit_h(t.none, t.windows)
    t["s"] = t.none / t.windows
    return t


def test_no_correction_keeps_the_table():
    t = table()
    c = wc.corrected(t, {})
    assert np.allclose(c.psi, t.psi) and np.allclose(c.u, t.u) and np.allclose(c.marked, t.marked)


def test_correction_scales_only_unmarked_of_coded_countries():
    t = table()
    c = wc.corrected(t, {"C0": 0.5, "C1": 1.0})
    assert c.unmarked[0] == pytest.approx(t.unmarked[0] / 2) and c.unmarked[1] == 0
    assert (c.unmarked[2:] == t.unmarked[2:]).all() and (c.marked == t.marked).all()
    assert c.psi[0] > t.psi[0]


def test_estimates_and_bootstrap():
    t = table()
    est = wc.estimates(t)
    assert set(est) == {f"{k}: {s}" for k in ("beta", "points per 10 points") for s in wc.SPECS} | {
        "pooled psi (log scale)"}
    assert est["beta: logit s only (all countries)"][0] > 0
    constant = {c: np.zeros(10) for c in t.country}  # no crossing off the road anywhere: no sampling error
    boot = wc.bootstrap(t, constant, 5, 1)
    assert all(np.allclose(v, v[0]) for v in boot.values())
    low, high, sd = wc.combine(1.0, 0.8, 1.2, np.array([1.0, 1.0]))
    assert (low, high, sd) == pytest.approx((0.8, 1.2, 0.0))
    low, high, _ = wc.combine(1.0, 0.8, 1.2, np.array([0.9, 1.1]))
    assert low < 0.8 and high > 1.2


def test_run_rows_are_labelled():
    t = table()
    rows = pd.DataFrame({"country": ["C0"] * 4 + ["C1"] * 4, "y": [1, 0, 0, 0, 1, 1, 0, 0]})
    out = wc.run({"qwen": t}, {"qwen3.8-27b": rows}, 5, 2)
    assert len(out) == 5 and all(r["label"] == wc.LABEL for r in out)
    assert all(r["countries_corrected"] == 2 for r in out)
