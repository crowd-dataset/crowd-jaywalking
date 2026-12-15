"""Tests for the analysis of where unmarked crossings happen (scripts/crowd/where_analysis.py), on made-up answers.

Nothing here reads a real answer: the data are simulated with known effects.
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "crowd"))

pytest.importorskip("scipy")
pytest.importorskip("statsmodels")
import where_analysis as wa  # noqa: E402


def _simulate(rng, groups=60, per=30, b0=-0.5, b1=0.8, sigma=0.7):
    x_g = rng.normal(size=groups)
    u = rng.normal(scale=sigma, size=groups)
    g = np.repeat(np.arange(groups), per)
    p = 1 / (1 + np.exp(-(b0 + b1 * x_g[g] + u[g])))
    return (rng.random(len(g)) < p).astype(float), x_g[g], g


def test_fit_mixed_recovers_parameters():
    rng = np.random.Generator(np.random.PCG64(1))
    estimates = [wa.fit_mixed(*_simulate(rng)) for _ in range(5)]
    assert abs(np.mean([e["b1"] for e in estimates]) - 0.8) < 0.15
    assert abs(np.mean([e["sigma"] for e in estimates]) - 0.7) < 0.2
    assert all(e["p"] < 0.01 and e["converged"] for e in estimates)


def test_fit_mixed_without_country_variance_is_logistic():
    import statsmodels.api as sm

    rng = np.random.Generator(np.random.PCG64(2))
    y, x, g = _simulate(rng, sigma=0.0)
    mixed = wa.fit_mixed(y, x, g)
    plain = sm.Logit(y, sm.add_constant(x)).fit(disp=0)
    assert mixed["sigma"] < 0.2
    assert abs(mixed["b1"] - plain.params[1]) < 0.02


def test_holm():
    assert wa.holm([0.01, 0.04]) == [0.02, 0.04]
    assert wa.holm([0.03, 0.02]) == [0.04, 0.04]


def test_cluster_draws_keep_videos_and_separate_repeated_countries():
    frame = pd.DataFrame({"country": ["A"] * 4 + ["B"] * 2, "video_key": ["a1", "a1", "a2", "a3", "b1", "b1"]})
    for rows, ids in wa.cluster_draws(frame, 50, 3):
        assert len(np.unique(ids)) == 2  # two countries drawn, each with its own id
        for k in np.unique(ids):
            assert frame.loc[rows[ids == k], "country"].nunique() == 1
        for k in np.unique(ids):
            part = frame.loc[rows[ids == k]]
            if part["country"].iloc[0] == "B":
                assert len(part) == 2  # its one video, whole


def test_outcome_definitions():
    codes = pd.DataFrame({"crossed": ["car_road", "side_road", "not_a_road", "cannot_tell", "car_road", "car_road"],
                          "junction": ["at_junction", "between_junctions", "not_applicable", "cannot_tell",
                                       "cannot_tell", "at_junction"]})
    out = wa.outcomes(codes)
    assert out["at_junction"]["y"].tolist() == [1, 0, 1]
    assert out["not_a_road"]["y"].tolist() == [0, 0, 1, 0, 0]


INCOMES = ["Low income", "Lower middle income", "Upper middle income", "High income"]


def make_fake(tmp: Path, countries=16, per=25, seed=5):
    """Made-up answers with a strong negative effect of provision on at_junction and a positive one on
    not_a_road; files in the formats of the real inputs."""
    rng = np.random.Generator(np.random.PCG64(seed))
    names = [f"C{k:02d}" for k in range(countries)]
    prov = np.linspace(0.05, 0.9, countries)
    pd.DataFrame({"country": names, "windows": 100, "none": np.round(100 * (1 - prov)).astype(int)}).to_csv(
        tmp / "a1_qwen.csv", index=False)
    pd.DataFrame({"country": names, "windows": 100, "none": np.round(100 * (1 - prov) + 2).astype(int)}).to_csv(
        tmp / "a1_gemma.csv", index=False)
    sample, items, answers = [], [], []
    k = 0
    for c, (name, p) in enumerate(zip(names, prov)):
        for i in range(per):
            k += 1
            cid, item = f"run/{name}/v{i % 6}/{i}", f"s{k:04d}"
            sample.append({"crossing_id": cid, "country": name, "wb_income_group": INCOMES[min(3, int(4 * p))],
                           "video_key": f"{name}_v{i % 6}", "weight": 2.0 + c % 3, "N_c": per * 3, "n_c": per})
            items.append({"item_id": item, "crossing_id": cid})
            off_road = rng.random() < 0.05 + 0.3 * p
            at = rng.random() < 0.8 - 0.6 * p
            for model in (wa.PRIMARY, wa.SECOND):
                flip = model == wa.SECOND and rng.random() < 0.1
                answers.append({"item_id": item, "model": model, "wording": "plain", "error": "",
                                "road_type": "urban_street" if at else "residential",
                                "zebra_crossing_visible": "False", "traffic_signal_visible": "False",
                                "number_of_lanes": "2", "median": "none", "pedestrian_fencing": "none",
                                "crossed": "not_a_road" if off_road != flip else "car_road",
                                "junction": "not_applicable" if off_road else ("at_junction" if at else
                                                                               "between_junctions"),
                                "lanes_crossed": "2", "evidence": "made up"})
            if k % 5 == 0:
                answers.append({"item_id": item, "model": wa.PRIMARY, "wording": "audit", "error": "",
                                "road_type": "urban_street", "number_of_lanes": "2"})
    jaad = []
    for j in range(40):
        item = f"jaad_{j:04d}_01"
        inter, lanes, road = ("yes" if j % 4 else "no"), str(1 + j % 5), ("street" if j % 8 else "parking_lot")
        jaad.append({"item_id": item, "half": "test", "road_type": road, "intersection": inter, "num_lanes": lanes,
                     "designated": "D" if j % 2 else "ND"})
        for model in (wa.PRIMARY, wa.SECOND):
            answers.append({"item_id": item, "model": model, "wording": "plain", "error": "",
                            "crossed": "car_road" if road == "street" else "not_a_road",
                            "junction": "at_junction" if inter == "yes" else "between_junctions",
                            "lanes_crossed": lanes if int(lanes) < 4 else "4_or_more",
                            "zebra_crossing_visible": "True" if j % 2 else "False", "road_type": "urban_street"})
    for name, rows in (("sample.csv", sample), ("items.csv", items), ("answers.csv", answers),
                       ("jaad.csv", jaad)):
        pd.DataFrame(rows).fillna("").to_csv(tmp / name, index=False)


def test_end_to_end_on_made_up_answers(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    pytest.importorskip("plotly")
    make_fake(tmp_path)
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["where_analysis.py", "--answers", str(tmp_path / "answers.csv"),
                                      "--items", str(tmp_path / "items.csv"), "--sample", str(tmp_path / "sample.csv"),
                                      "--countries", str(tmp_path / "a1_qwen.csv"),
                                      "--countries-second", str(tmp_path / "a1_gemma.csv"),
                                      "--jaad", str(tmp_path / "jaad.csv"), "--output-dir", str(out),
                                      "--draws", "40"])
    wa.main()
    tests = {(r["outcome"], r["x"]): r for r in csv.DictReader((out / "tests.csv").open())}
    assert float(tests[("at_junction", "provision_z")]["odds_ratio"]) < 0.7
    assert float(tests[("at_junction", "provision_z")]["or_high"]) < 1
    assert float(tests[("not_a_road", "provision_z")]["odds_ratio"]) > 1.3
    assert int(tests[("at_junction", "provision_z")]["countries"]) == 16
    for r in tests.values():
        assert float(r["p_holm"]) >= float(r["p_wald"])
    for f in out.glob("*.csv"):
        assert all(c.startswith(wa.NOTE) for c in pd.read_csv(f)["coding"]), f.name
    jaad = pd.read_csv(out / "jaad_test.csv")
    assert (jaad["kappa_junction"] == 1).all() and (jaad["kappa_lanes"] == 1).all()
    assert (jaad["sens_not_a_road"] == 1).all() and (jaad["kappa_zebra_designated"] == 1).all()
    agreement = pd.read_csv(out / "agreement.csv").set_index("item")
    assert agreement.loc["junction", "kappa"] == 1 and agreement.loc["crossed", "kappa"] < 1
    result = json.loads((out / "where_analysis.json").read_text())
    assert result["coding"] == wa.NOTE and result["between_prompts"][0]["item"] == "road_type"
    assert (jaad["junction_specificity"] == 1).all()
    assert (pd.read_csv(out / "lanes_distribution_not_measured.csv")["coding"].str.contains("not measured")).all()
    shares = pd.read_csv(out / "shares_by_income.csv")
    assert set(shares["income_group"]) == set(INCOMES) | {"all"}
    assert (out / "where_country_shares.png").stat().st_size > 10000
    assert "plotly" in (out / "where_country_shares.html").read_text()[:200000].lower()
