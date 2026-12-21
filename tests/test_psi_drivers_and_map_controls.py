"""Pure helpers of the psi analysis and of the within-country map slope with controls."""

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "crowd"))

import city_map_controls as cmc  # noqa: E402
import psi_drivers as pd_  # noqa: E402


def test_log_psi_matches_the_definition():
    # U unmarked, M at a marking, N windows, K windows without a facility
    got = float(pd_.log_psi(10, 90, 150, 30)[()])
    want = math.log((90.5 / 10.5) / (120.5 / 30.5))
    assert got == pytest.approx(want)
    want_var = 1 / 10.5 + 1 / 90.5 + 1 / 120.5 + 1 / 30.5
    assert float(pd_.log_psi_variance(10, 90, 150, 30)[()]) == pytest.approx(want_var)


def test_meta_regression_without_heterogeneity_is_weighted_least_squares():
    x = np.array([0.0, 1.0, 2.0, 3.0])
    y = 1 + 2 * x
    v = np.array([1.0, 2.0, 1.0, 2.0])
    m = pd_.meta_regression(y, v, np.column_stack([np.ones(4), x]))
    assert m["tau2"] == pytest.approx(0.0)
    assert m["b"] == pytest.approx([1.0, 2.0])


def test_meta_regression_finds_heterogeneity():
    rng = np.random.default_rng(0)
    y = rng.normal(0, 1, 40)
    m = pd_.meta_regression(y, np.full(40, 0.01), np.ones((40, 1)))
    assert m["tau2"] > 0.5


def test_ratio_row_is_symmetric_on_the_log_scale():
    r = pd_.ratio_row(math.log(2), 0.1)
    assert r["ratio_per_sd"] == pytest.approx(2)
    assert r["low"] * r["high"] == pytest.approx(4)


def test_prepare_builds_the_controls():
    d = pd.DataFrame({"road_km": [100 * math.pi * 25], "main_road_km": [25.0], "count": [9.5],
                      "log_population": [math.log(1000)]})
    p = cmc.prepare(d)
    assert p.log_road_density.iloc[0] == pytest.approx(math.log(100))
    assert p.main_share.iloc[0] == pytest.approx(25 / (100 * math.pi * 25))
    assert p.x_main.iloc[0] == pytest.approx(math.log(10 / 25))
    assert p.population.iloc[0] == pytest.approx(1000)
