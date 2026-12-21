"""Tests of the recall correction and of the spacing-threshold helpers."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "crowd"))

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
pytest.importorskip("statsmodels")
recall_correction = pytest.importorskip("recall_correction")
spacing_threshold = pytest.importorskip("spacing_threshold")


def table():
    return pd.DataFrame({"unmarked": [10.0, 30.0, 0.0], "marked": [90.0, 20.0, 50.0], "judged": [100.0, 50.0, 50.0],
                         "s": [0.2, 0.5, 0.9]})


def test_correction_is_the_recall_formula_and_keeps_the_total():
    d, ru, rm = table(), 0.2, 0.4
    out = recall_correction.correct(d, ru / rm)
    expected = (d.unmarked / ru) / (d.unmarked / ru + d.marked / rm)
    assert np.allclose(out.u, expected)
    assert np.allclose(out.unmarked + out.marked, d.judged)


def test_a_constant_ratio_shifts_the_logit_by_minus_log_ratio():
    d = table().iloc[:2]
    out = recall_correction.correct(d, 0.5)
    logit = np.log(d.unmarked / d.marked)
    assert np.allclose(np.log(out.u / (1 - out.u)), logit - np.log(0.5))


def test_ratio_one_changes_nothing_and_gradient_runs_end_to_end():
    d = table()
    assert np.allclose(recall_correction.correct(d, 1.0).u, d.unmarked / d.judged)
    g = recall_correction.gradient_ratio(d.s.to_numpy(), 0.5, 1.0)
    assert g[0] == pytest.approx(0.5) and g[-1] == pytest.approx(1.0)


def test_wilson_matches_the_reported_jaad_interval():
    p, low, high = recall_correction.wilson(25, 111)
    assert round(p, 2) == 0.23 and round(low, 2) == 0.16 and round(high, 2) == 0.31


def test_mixture_interval_and_p():
    rng = np.random.default_rng(0)
    m = recall_correction.mixture(np.full(4000, 1.0), np.full(4000, 0.1), rng)
    assert m["low"] == pytest.approx(1 - 1.96 * 0.1, abs=0.02) and m["p"] == pytest.approx(1 / 4000)


def test_rise_per_doubling_and_steepest():
    x = np.linspace(-3, 1, 401)  # log nodes per km; spacing falls as x rises
    share = 1 / (1 + np.exp(2 * (x + 1)))  # steepest at x = -1
    rate = spacing_threshold.rise_per_doubling(x, share)
    metres, edge = spacing_threshold.steepest(x, rate)
    assert metres == pytest.approx(1000 * np.e, rel=0.02) and not edge
    assert rate.max() == pytest.approx(2 * 0.25 * np.log(2), rel=0.01)
