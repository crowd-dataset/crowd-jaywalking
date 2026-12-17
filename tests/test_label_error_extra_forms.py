"""Forms E and F of label error (scripts/crowd/label_error_extra_forms.py) and the audit check's scoring of the form's
export, on made-up data only."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "crowd"))

from label_error_extra_forms import apply_form_e, apply_form_f, e_points, f_points, tercile_rates  # noqa: E402
from primary_analysis import logit_h  # noqa: E402


def countries(n: int = 12, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    windows = rng.integers(100, 151, n)
    none = (windows * rng.uniform(0.1, 0.95, n)).round()
    marked = rng.integers(50, 400, n).astype(float)
    unmarked = (marked * rng.uniform(0.02, 0.5, n)).round()
    d = pd.DataFrame({"country": [f"c{i}" for i in range(n)], "windows": windows, "none": none,
                      "unmarked": unmarked, "marked": marked, "judged": unmarked + marked,
                      "log_gdp": rng.normal(9, 1, n), "urban_pct": rng.uniform(30, 90, n),
                      "traffic_mortality": rng.uniform(3, 30, n), "log_psi_var": rng.uniform(0.01, 0.1, n)})
    d["s"] = d.none / d.windows
    d["u"] = d.unmarked / d.judged
    d["x"] = logit_h(d.none, d.windows)
    return d


def test_form_e_hand_computed():
    d = pd.DataFrame({"unmarked": [100.0, 20.0], "marked": [400.0, 80.0], "s": [0.8, 0.2]})
    out, clipped = apply_form_e(d, "E_constant", 0.2, 0.1)
    assert out.unmarked.tolist() == pytest.approx([70.0, 14.0])
    assert out.marked.tolist() == pytest.approx([410.0, 82.0])
    assert out.judged.tolist() == pytest.approx([480.0, 96.0])
    assert out.u.tolist() == pytest.approx([70 / 480, 14 / 96])
    assert clipped == 0
    out, _ = apply_form_e(d, "E_where_missing", 0.1)  # g = 0.1 s / mean(s) = 0.16 and 0.04, all of it g_n
    assert out.unmarked.tolist() == pytest.approx([84.0, 19.2])
    assert out.marked.tolist() == pytest.approx([400.0, 80.0])
    out, _ = apply_form_e(d, "E_where_common", 0.1)  # 0.1 (1 - s) / mean(1 - s) = 0.04 and 0.16
    assert out.unmarked.tolist() == pytest.approx([96.0, 16.8])


def test_form_e_clips_at_095():
    d = pd.DataFrame({"unmarked": [10.0, 10.0], "marked": [10.0, 10.0], "s": [0.99, 0.01]})
    out, clipped = apply_form_e(d, "E_where_missing", 1.0)  # g = 1.98 and 0.02
    assert clipped == 1
    assert out.unmarked.tolist() == pytest.approx([10 * 0.05, 10 * 0.98])
    out, clipped = apply_form_e(d, "E_constant", 0.9, 0.1)  # g_n + g_m = 1.0 > 0.95: g_m cut to 0.05
    assert clipped == 2
    assert out.unmarked.tolist() == pytest.approx([0.5, 0.5])
    assert out.marked.tolist() == pytest.approx([10.5, 10.5])


def test_form_f_hand_computed_and_clipped():
    d = pd.DataFrame({"windows": [100.0, 100.0, 100.0], "none": [50.0, 95.0, 5.0], "s": [0.5, 0.95, 0.05]})
    out, clipped = apply_form_f(d, 0.9, 0.9)  # (s - 0.1) / 0.8
    assert out.s.tolist() == pytest.approx([0.5, 1.0, 0.0])
    assert out.none.tolist() == pytest.approx([50.0, 100.0, 0.0])
    assert clipped == 2
    assert out.x.tolist() == pytest.approx(logit_h(np.array([50.0, 100.0, 0.0]), 100.0).tolist())
    out, _ = apply_form_f(d.iloc[:1], 0.8, 1.0)  # s / 0.8
    assert out.s.iloc[0] == pytest.approx(0.625)
    with pytest.raises(ValueError):
        apply_form_f(d, 0.5, 0.5)


def test_form_f_rates_per_unit_and_terciles():
    d = pd.DataFrame({"windows": [100.0] * 6, "k": [90.0, 80.0, 50.0, 40.0, 20.0, 10.0]})
    d["s"] = d.k / d.windows
    se, sp = tercile_rates(d, {"low": (1.0, 1.0), "middle": (0.9, 1.0), "high": (0.8, 0.9)})
    # facility share 1 - s: 0.1 0.2 (low) 0.5 0.6 (middle) 0.8 0.9 (high)
    assert se.tolist() == [1.0, 1.0, 0.9, 0.9, 0.8, 0.8]
    assert sp.tolist() == [1.0, 1.0, 1.0, 1.0, 0.9, 0.9]
    out, _ = apply_form_f(d, se, sp, "k")
    assert out.s.tolist() == pytest.approx([0.9, 0.8, 0.5 / 0.9, 0.4 / 0.9, 0.1 / 0.7, 0.0])


def test_no_error_gives_the_uncorrected_estimates_exactly():
    from primary_followup import estimates, pooled_psi
    d = countries()
    base = {**estimates(d, "country_plain"), **pooled_psi(d)}
    for out in (apply_form_e(d, "E_constant", 0.0, 0.0)[0], apply_form_e(d, "E_where_missing", 0.0)[0],
                apply_form_e(d, "E_where_common", 0.0)[0], apply_form_f(d, 1.0, 1.0)[0]):
        assert {**estimates(out, "country_plain"), **pooled_psi(out)} == base
    assert apply_form_f(d, 1.0, 1.0)[0][["none", "s", "x"]].equals(d[["none", "s", "x"]])


def test_grids():
    e = list(e_points())
    assert len(e) == 6 * 6 + 2 * 7
    assert ("E_constant", 0.25, 0.1) in e
    f = list(f_points())
    assert len(f) == 25 and ("F", 1.0, 1.0) in f and ("F", 0.8, 0.8) in f


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig"])
def test_audit_score_reads_the_export_with_and_without_mark(tmp_path, capsys, encoding):
    from make_audit_check import score
    sample = tmp_path / "sample.csv"
    sample.write_text("window_id,vlm_facility,vlm_demand\nw1,none,yes\nw2,marked,yes\n", encoding="utf-8")
    export = tmp_path / "audit.csv"
    export.write_text("window_id,rater,crossing_facility,crossing_demand,comment\n"
                      "w1,rater_a,none,yes,\nw2,rater_a,none,no,\n", encoding=encoding)
    score(argparse.Namespace(sample=sample, ratings=[export]))
    report = json.loads(capsys.readouterr().out)
    assert report["rater_a vs VLM"]["n"] == 2
    assert report["rater_a vs VLM"]["no_facility_agreement"] == 0.5


@pytest.mark.parametrize("kind", ["country_plain", "country_controls"])
def test_form_f_points_unclipped_are_the_slope_times_se_plus_sp_minus_1(kind):
    from label_error_extra_forms import apply_form_f_linear
    from primary_followup import estimates
    d = countries(30, seed=3)
    base = estimates(d, kind)
    for se, sp in ((0.95, 1.0), (0.9, 0.9), (0.8, 0.85)):
        out = apply_form_f_linear(d, se, sp)
        assert np.allclose(out.s, (d.s - (1 - sp)) / (se + sp - 1), rtol=0, atol=1e-15)  # not clipped
        e = estimates(out, kind)
        k = se + sp - 1
        assert e["pp"] == pytest.approx(base["pp"] * k, rel=1e-9)
        assert e["pp_low"] == pytest.approx(base["pp_low"] * k, rel=1e-9)
        assert e["pp_p"] == pytest.approx(base["pp_p"], rel=1e-7)
        assert e["beta"] == base["beta"]  # x is not touched by the linear correction


def test_multilevel_audit_part_unchanged_without_misclassification():
    pytest.importorskip("numpyro")
    import jax.numpy as jnp
    from numpyro.infer.util import log_density
    from scipy import stats
    from locality_multilevel import misclassified, model
    d = {"n_countries": 2, "n_localities": 3, "n_segments": 4, "loc_country": jnp.array([0, 0, 1]),
         "seg_loc": jnp.array([0, 1, 2, 2]), "seg_n": jnp.array([3.0, 3.0, 6.0, 3.0]),
         "seg_k": jnp.array([1.0, 3.0, 2.0, 0.0]), "y": jnp.array([2.0, 5.0, 1.0]), "n": jnp.array([10.0, 20.0, 4.0])}
    params = {"alpha": -1.5, "su": 0.4, "sv": 0.3, "zu": jnp.array([0.2, -0.1]), "zv": jnp.array([0.1, 0.0, -0.3]),
              "m0": 0.5, "sa": 0.6, "se": 0.2, "sg": 0.7, "za": jnp.array([0.3, -0.4]),
              "ze": jnp.array([0.0, 0.5, -0.2]), "zg": jnp.array([0.1, -0.2, 0.3, 0.0]),
              "b_between": 2.0, "b_within": 1.0}
    _, plain = log_density(model, (d,), {}, params)
    _, ones = log_density(model, (d,), {"rates": {"se": 1.0, "sp": 1.0}}, params)
    assert not misclassified(None) and not misclassified({"se": 1.0, "sp": np.ones(4)})
    assert misclassified({"se": 1.0, "sp": np.array([1.0, 0.9])})
    assert float(plain["audit"]["fn"].log_prob(plain["audit"]["value"]).sum()) == \
        float(ones["audit"]["fn"].log_prob(ones["audit"]["value"]).sum())
    _, mis = log_density(model, (d,), {"rates": {"se": 0.9, "sp": 0.8}}, params)
    level = 0.5 + 0.6 * np.array([0.3, -0.4])[[0, 0, 1]] + 0.2 * np.array([0.0, 0.5, -0.2])
    true = 1 / (1 + np.exp(-(level[[0, 1, 2, 2]] + 0.7 * np.array([0.1, -0.2, 0.3, 0.0]))))
    seen = 0.9 * true + 0.2 * (1 - true)
    expected = stats.binom.logpmf([1, 3, 2, 0], [3, 3, 6, 3], seen).sum()
    assert float(mis["audit"]["fn"].log_prob(mis["audit"]["value"]).sum()) == pytest.approx(expected, rel=1e-10)
